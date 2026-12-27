"""
analyzer/call_graph.py — static call graph + reachability for Python repos.

Pipeline
--------
  repo/**/*.py ──tree-sitter──▶ ASTs
        │
        ├─ pass 1 (index):  module names, def/class qualnames, import bindings
        └─ pass 2 (edges):  every call site resolved to a graph node
                              │
                              ▼
                      networkx.DiGraph
     nodes: "<module>:<qualname>"   local function / method
            "<module>:<module>"     top-level code of a module
            "ext:<dotted.symbol>"   stdlib / third-party callee (e.g. ext:yaml.load)
     edges: caller ──kind──▶ callee, with call-site file:line

Reachability = "does a path exist from any entry point to ext:<symbol>?"
answered with one reverse Dijkstra per sink, heuristic edges weighted higher so
the reported trace prefers statically certain hops.

Soundness stance
----------------
For triage a false "unreachable" (missed exploit path) costs far more than a
false "reachable" (an extra ticket), so resolution over-approximates where it
must guess: unknown-receiver method calls link to every local method with that
name (NAME_MATCH), functions passed as values count as calls (REFERENCE), and
nested defs count as reachable from their parent (NESTED). Every such edge is
tagged, so paths that depend on a guess come back with confidence="heuristic".

Known blind spots (documented, not silent): getattr/eval/importlib dynamic
dispatch, inheritance-based method resolution, values flowing through
containers or return values, and monkey-patching.
"""

from __future__ import annotations

import argparse
import builtins
import json
import logging
import sys
from collections import ChainMap, defaultdict
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable, Iterator, Literal

import networkx as nx
import tree_sitter_python as tspython
from tree_sitter import Language, Node, Parser

log = logging.getLogger(__name__)

PY_LANGUAGE = Language(tspython.language())

STDLIB_MODULES: frozenset[str] = frozenset(sys.stdlib_module_names) | {"__future__"}
BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))

DEFAULT_EXCLUDED_DIRS = frozenset({
    ".git", ".hg", ".svn", ".venv", "venv", "env", ".env", "__pycache__",
    "node_modules", "site-packages", "build", "dist", ".tox", ".nox",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".eggs",
})
MAX_FILE_BYTES = 2 * 1024 * 1024  # skip generated/minified monsters

# Decorator attributes that register a function with a framework, which means
# the framework (not our code) calls it: FastAPI/Flask/Starlette routes,
# Typer/Click commands, Celery tasks, event hooks.
ENTRY_DECORATOR_ATTRS = frozenset({
    "route", "get", "post", "put", "patch", "delete", "head", "options",
    "websocket", "api_route", "add_api_route", "on_event", "middleware",
    "exception_handler", "command", "callback", "task", "shared_task",
    "before_request", "after_request", "errorhandler", "listener",
})
ENTRY_DECORATOR_NAMES = frozenset({"shared_task", "task", "command", "group"})

MODULE_QUAL = "<module>"
EXT_PREFIX = "ext:"


class EdgeKind(str, Enum):
    CALL = "call"                # statically resolved callee
    CONSTRUCTOR = "constructor"  # Cls() -> Cls.__init__
    SELF = "self_method"         # self.m() / cls.m() inside the defining class
    IMPORT = "import"            # importing a local module runs its top level
    NESTED = "nested_def"        # outer function defines inner (heuristic)
    REFERENCE = "reference"      # function passed as a value / callback (heuristic)
    NAME_MATCH = "name_match"    # obj.m() with unknown receiver type (heuristic)


HEURISTIC_KINDS = frozenset({EdgeKind.NESTED, EdgeKind.REFERENCE, EdgeKind.NAME_MATCH})
_KIND_STRENGTH = {k: (0 if k in HEURISTIC_KINDS else 1) for k in EdgeKind}
HEURISTIC_WEIGHT = 10  # Dijkstra prefers 9 certain hops over 1 guessed hop


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Binding:
    """What a name refers to.

    external: module="yaml.load"                 (stdlib / third-party dotted path)
    local:    module="app.utils", name=None       (a local module)
              module="app.utils", name="Parser"   (symbol inside a local module,
                                                   resolved lazily after indexing)
    """
    kind: Literal["external", "local"]
    module: str
    name: str | None = None

    def extend(self, rest: list[str]) -> "Binding":
        if not rest:
            return self
        if self.kind == "external":
            return Binding("external", ".".join([self.module, *rest]))
        return Binding("local", self.module, ".".join(p for p in [self.name, *rest] if p))


@dataclass(frozen=True)
class ThirdPartyImport:
    module: str          # dotted import path, e.g. "yaml" or "jinja2.sandbox"
    top_level: str       # import name used to map to a PyPI distribution later
    alias: str           # name bound in the importing file
    file: str
    line: int


@dataclass
class ModuleInfo:
    name: str
    rel_path: str
    is_package: bool
    source: bytes
    root: Node
    has_syntax_error: bool
    bindings: dict[str, Binding] = field(default_factory=dict)
    star_imports: list[str] = field(default_factory=list)     # external modules only
    local_imports: set[str] = field(default_factory=set)
    functions: dict[str, int] = field(default_factory=dict)   # qualname -> line
    methods: set[str] = field(default_factory=set)
    classes: set[str] = field(default_factory=set)


@dataclass
class Scope:
    owner: str                       # node id that receives call edges
    prefix: str | None               # qualname prefix for defs created here
    class_qual: str | None           # enclosing class, for self./cls. calls
    func_qual: str | None            # enclosing function, for nested-def lookup
    locals: ChainMap                 # name -> Binding (flow-insensitive aliases)


@dataclass
class Hop:
    caller: str
    callee: str
    kind: str
    file: str | None
    line: int | None


@dataclass
class CallPath:
    entry: str
    sink: str
    hops: list[Hop]
    confidence: Literal["high", "heuristic"]

    def render(self) -> str:
        parts = [_pretty(self.entry)]
        for h in self.hops:
            loc = f"{h.file}:{h.line}" if h.file else "?"
            tag = "" if h.kind in (EdgeKind.CALL.value, EdgeKind.SELF.value) else f" [{h.kind}]"
            parts.append(f"  └─({loc}{tag})─▶ {_pretty(h.callee)}")
        return "\n".join(parts)


@dataclass
class CallSite:
    caller: str
    file: str
    line: int


@dataclass
class ReachabilityResult:
    symbol: str
    present: bool                 # symbol is called somewhere in the repo
    reachable: bool               # ... and a path from an entry point exists
    matched_sinks: list[str]
    paths: list[CallPath]
    call_sites: list[CallSite]
    entries_used: int
    entry_fallback: bool          # True when no entry points were found / given

    def to_dict(self) -> dict:
        return asdict(self)


def _pretty(node_id: str) -> str:
    return node_id[len(EXT_PREFIX):] if node_id.startswith(EXT_PREFIX) else node_id


def func_id(module: str, qual: str) -> str:
    return f"{module}:{qual}"


def module_id(module: str) -> str:
    return f"{module}:{MODULE_QUAL}"


def ext_id(symbol: str) -> str:
    return f"{EXT_PREFIX}{symbol}"


# --------------------------------------------------------------------------- #
# Tree-sitter helpers
# --------------------------------------------------------------------------- #

def _text(node: Node | None) -> str:
    return node.text.decode("utf-8", "replace") if node is not None and node.text else ""


def _line(node: Node) -> int:
    return node.start_point[0] + 1


def dotted_parts(node: Node | None) -> list[str] | None:
    """`a.b.c` -> ["a","b","c"]. A call in receiver position is collapsed so that
    `requests.Session().get` -> ["requests","Session","get"], which is the symbol
    advisories name. Returns None for receivers we can't name (literals, subscripts)."""
    parts: list[str] = []
    while node is not None:
        t = node.type
        if t == "identifier":
            parts.append(_text(node))
            return parts[::-1]
        if t == "attribute":
            parts.append(_text(node.child_by_field_name("attribute")))
            node = node.child_by_field_name("object")
        elif t == "call":
            node = node.child_by_field_name("function")
        elif t == "parenthesized_expression" and node.named_child_count == 1:
            node = node.named_children[0]
        else:
            return None
    return None


def _is_main_guard(cond: Node | None) -> bool:
    if cond is None or cond.type != "comparison_operator":
        return False
    norm = _text(cond).replace(" ", "").replace("'", "").replace('"', "")
    return norm in ("__name__==__main__", "__main__==__name__")


def _walk(root: Node) -> Iterator[Node]:
    """Iterative pre-order walk: generated code with 5k-deep binary expressions
    would blow Python's recursion limit."""
    stack = [root]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(reversed(n.children))


# --------------------------------------------------------------------------- #
# Builder
# --------------------------------------------------------------------------- #

class CallGraphBuilder:
    def __init__(
        self,
        repo: str | Path,
        *,
        excluded_dirs: Iterable[str] = DEFAULT_EXCLUDED_DIRS,
        name_match: bool = True,
        max_name_matches: int = 5,
        include_tests: bool = False,
    ) -> None:
        self.repo = Path(repo).resolve()
        if not self.repo.is_dir():
            raise NotADirectoryError(self.repo)
        self.excluded_dirs = frozenset(excluded_dirs)
        self.name_match = name_match
        self.max_name_matches = max_name_matches
        self.include_tests = include_tests

        self.parser = Parser(PY_LANGUAGE)
        self.modules: dict[str, ModuleInfo] = {}
        self.module_aliases: dict[str, str] = {}
        self.local_tops: set[str] = set()
        self.methods_by_name: dict[str, list[str]] = defaultdict(list)
        self.third_party_imports: list[ThirdPartyImport] = []
        self.graph = nx.DiGraph()
        self.entries: set[str] = set()
        self.stats: dict[str, int] = defaultdict(int)

    # ---- public ---------------------------------------------------------- #

    def build(self) -> "CallGraph":
        files = list(self._iter_py_files())
        for path in files:
            self._register_module(path)
        for info in self.modules.values():
            self._index_module(info)
        for info in self.modules.values():
            for q in info.methods:
                self.methods_by_name[q.rsplit(".", 1)[-1]].append(func_id(info.name, q))
        for info in self.modules.values():
            self._add_module_edges(info)

        self.stats["files_parsed"] = len(self.modules)
        self.stats["functions"] = sum(len(m.functions) for m in self.modules.values())
        self.stats["third_party_imports"] = len(self.third_party_imports)
        return CallGraph(self.graph, self.entries, self.third_party_imports,
                         self.repo, dict(self.stats))

    # ---- file discovery & module naming ---------------------------------- #

    def _iter_py_files(self) -> Iterator[Path]:
        for path in sorted(self.repo.rglob("*.py")):
            rel = path.relative_to(self.repo)
            dirs = rel.parts[:-1]
            if any(d in self.excluded_dirs or d.startswith(".") for d in dirs):
                continue
            if not self.include_tests and (
                any(d in ("tests", "test") for d in dirs) or rel.name.startswith("test_")
            ):
                continue
            if path.stat().st_size > MAX_FILE_BYTES:
                log.warning("skipping oversized file %s", rel)
                continue
            yield path

    def _module_name(self, rel: Path) -> tuple[str, bool]:
        parts = list(rel.with_suffix("").parts)
        if len(parts) > 1 and parts[0] == "src":
            parts = parts[1:]
        is_pkg = parts[-1] == "__init__"
        if is_pkg:
            parts = parts[:-1]
        return ".".join(parts) or rel.parent.name or "__root__", is_pkg

    def _package_root_alias(self, path: Path, name: str, is_pkg: bool) -> str | None:
        """Monorepos often hold `backend/app/...` while code imports `app....`.
        Python sees the module relative to the first ancestor that is NOT a
        package (that's what ends up on sys.path), so register that name too."""
        d = path.parent
        parts = [] if is_pkg else [path.stem]
        if is_pkg:
            parts.insert(0, d.name)
            d = d.parent
        while d != self.repo and (d / "__init__.py").exists():
            parts.insert(0, d.name)
            d = d.parent
        alias = ".".join(parts)
        return alias if alias and alias != name and d != self.repo else None

    def _register_module(self, path: Path) -> None:
        rel = path.relative_to(self.repo)
        name, is_pkg = self._module_name(rel)
        src = path.read_bytes()
        tree = self.parser.parse(src)
        info = ModuleInfo(name, rel.as_posix(), is_pkg, src, tree.root_node,
                          tree.root_node.has_error)
        if info.has_syntax_error:
            self.stats["files_with_syntax_errors"] += 1
        self.modules[name] = info
        self.local_tops.add(name.split(".")[0])
        alias = self._package_root_alias(path, name, is_pkg)
        if alias and alias not in self.modules:
            self.module_aliases[alias] = name
            self.local_tops.add(alias.split(".")[0])

    def _canon(self, dotted: str) -> str | None:
        if dotted in self.modules:
            return dotted
        return self.module_aliases.get(dotted)

    def _is_local(self, dotted: str) -> bool:
        return dotted.split(".")[0] in self.local_tops

    # ---- pass 1: definitions + imports ------------------------------------ #

    def _index_module(self, info: ModuleInfo) -> None:
        stack: list[tuple[Node, str | None, bool]] = [(info.root, None, False)]
        while stack:
            node, prefix, in_class = stack.pop()
            t = node.type
            if t in ("function_definition", "class_definition"):
                name = _text(node.child_by_field_name("name"))
                qual = f"{prefix}.{name}" if prefix else name
                if t == "function_definition":
                    info.functions.setdefault(qual, _line(node))
                    if in_class:
                        info.methods.add(qual)
                else:
                    info.classes.add(qual)
                body = node.child_by_field_name("body")
                if body is not None:
                    stack.extend((c, qual, t == "class_definition") for c in reversed(body.children))
                continue
            if t == "import_statement":
                self._index_import(info, node)
                continue
            if t == "import_from_statement":
                self._index_from_import(info, node)
                continue
            stack.extend((c, prefix, in_class) for c in reversed(node.children))

    def _note_third_party(self, info: ModuleInfo, module: str, alias: str, node: Node) -> None:
        top = module.split(".")[0]
        if top not in STDLIB_MODULES:
            self.third_party_imports.append(
                ThirdPartyImport(module, top, alias, info.rel_path, _line(node)))

    def _mark_local_import(self, info: ModuleInfo, dotted: str) -> None:
        parts = dotted.split(".")
        for i in range(1, len(parts) + 1):  # `import a.b.c` runs a, a.b, a.b.c
            canon = self._canon(".".join(parts[:i]))
            if canon:
                info.local_imports.add(canon)

    def _index_import(self, info: ModuleInfo, node: Node) -> None:
        for child in node.named_children:
            if child.type == "aliased_import":
                dotted = _text(child.child_by_field_name("name"))
                bound = _text(child.child_by_field_name("alias"))
                target = dotted                      # `import a.b as x` binds a.b
            elif child.type == "dotted_name":
                dotted = _text(child)
                bound = target = dotted.split(".")[0]  # `import a.b` binds a
            else:
                continue
            if self._is_local(dotted):
                info.bindings[bound] = Binding("local", target)
                self._mark_local_import(info, dotted)
            else:
                info.bindings[bound] = Binding("external", target)
                self._note_third_party(info, dotted, bound, node)

    def _resolve_relative(self, info: ModuleInfo, rel_node: Node) -> str:
        prefix = next((c for c in rel_node.children if c.type == "import_prefix"), None)
        dots = len(_text(prefix)) if prefix is not None else 1
        tail = next((c for c in rel_node.children if c.type == "dotted_name"), None)
        package = info.name if info.is_package else info.name.rpartition(".")[0]
        parts = package.split(".") if package else []
        if dots > 1:
            parts = parts[: max(0, len(parts) - (dots - 1))]
        if tail is not None:
            parts += _text(tail).split(".")
        return ".".join(parts)

    def _index_from_import(self, info: ModuleInfo, node: Node) -> None:
        mod_node = node.child_by_field_name("module_name")
        if mod_node is None:
            return
        if mod_node.type == "relative_import":
            module, local = self._resolve_relative(info, mod_node), True
        else:
            module = _text(mod_node)
            local = self._is_local(module)

        if any(c.type == "wildcard_import" for c in node.children):
            if local:
                self._mark_local_import(info, module)
            else:
                info.star_imports.append(module)
                self._note_third_party(info, module, "*", node)
            return

        for child in node.children_by_field_name("name"):
            if child.type == "aliased_import":
                name = _text(child.child_by_field_name("name"))
                bound = _text(child.child_by_field_name("alias"))
            else:
                name = bound = _text(child)
            if local:
                info.bindings[bound] = Binding("local", self._canon(module) or module, name)
                self._mark_local_import(info, module)
                self._mark_local_import(info, f"{module}.{name}")
            else:
                info.bindings[bound] = Binding("external", f"{module}.{name}")
                self._note_third_party(info, f"{module}.{name}", bound, node)

    # ---- name resolution --------------------------------------------------- #

    def _resolve_in_module(self, module: str, parts: list[str], depth: int = 0
                           ) -> list[tuple[str, EdgeKind]]:
        """Resolve `parts` as an attribute path inside local `module`. Follows
        submodules and re-exports (`from .compat import yaml_load` in
        __init__.py), which is how vulnerable sinks often hide."""
        if depth > 10 or not parts:
            return []
        for i in range(len(parts), 0, -1):
            sub = self._canon(f"{module}.{'.'.join(parts[:i])}")
            if sub:
                return self._resolve_in_module(sub, parts[i:], depth + 1)
        info = self.modules.get(self._canon(module) or module)
        if info is None:
            return []
        qual = ".".join(parts)
        if qual in info.functions:
            return [(func_id(info.name, qual), EdgeKind.CALL)]
        if qual in info.classes:
            init = f"{qual}.__init__"
            return [(func_id(info.name, init), EdgeKind.CONSTRUCTOR)] if init in info.functions else []
        binding = info.bindings.get(parts[0])
        if binding is not None:
            return self._resolve_binding(binding, parts[1:], depth + 1)
        return []

    def _resolve_binding(self, b: Binding, rest: list[str], depth: int = 0
                         ) -> list[tuple[str, EdgeKind]]:
        if b.kind == "external":
            return [(ext_id(".".join([b.module, *rest])), EdgeKind.CALL)]
        head = b.name.split(".") if b.name else []
        return self._resolve_in_module(b.module, [*head, *rest], depth)

    def _lookup_binding(self, info: ModuleInfo, scope: Scope, parts: list[str]) -> Binding | None:
        """Turn an expression chain into a Binding (for alias tracking)."""
        head, rest = parts[0], parts[1:]
        b = scope.locals.get(head)
        if b is None and (head in info.classes or head in info.functions):
            b = Binding("local", info.name, head)
        if b is None:
            b = info.bindings.get(head)
        return b.extend(rest) if b is not None else None

    def _resolve_chain(self, info: ModuleInfo, scope: Scope, parts: list[str],
                       allow_name_match: bool = True) -> list[tuple[str, EdgeKind]]:
        head, rest = parts[0], parts[1:]

        if head in ("self", "cls") and scope.class_qual and rest:
            if len(rest) == 1:
                q = f"{scope.class_qual}.{rest[0]}"
                if q in info.functions:
                    return [(func_id(info.name, q), EdgeKind.SELF)]
            # inherited method, or self.attr.method(): receiver type unknown
            return self._name_matches(rest[-1]) if allow_name_match else []

        local = scope.locals.get(head)
        if local is not None:
            return self._resolve_binding(local, rest)

        if not rest and scope.func_qual:
            q = f"{scope.func_qual}.{head}"
            if q in info.functions:
                return [(func_id(info.name, q), EdgeKind.CALL)]

        targets = self._resolve_in_module(info.name, parts)
        if targets:
            return targets

        if not rest and head not in BUILTIN_NAMES and info.star_imports:
            return [(ext_id(f"{m}.{head}"), EdgeKind.CALL) for m in info.star_imports]

        if rest and allow_name_match:
            return self._name_matches(rest[-1])
        return []

    def _name_matches(self, method: str) -> list[tuple[str, EdgeKind]]:
        if not self.name_match or method.startswith("__"):
            return []
        cands = self.methods_by_name.get(method, [])
        if not cands or len(cands) > self.max_name_matches:
            return []
        return [(c, EdgeKind.NAME_MATCH) for c in cands]

    # ---- pass 2: edges ------------------------------------------------------ #

    def _ensure_node(self, nid: str) -> None:
        if nid in self.graph:
            return
        if nid.startswith(EXT_PREFIX):
            sym = nid[len(EXT_PREFIX):]
            top = sym.split(".")[0]
            self.graph.add_node(nid, type="external", symbol=sym, package=top,
                                origin="stdlib" if top in STDLIB_MODULES else "third_party")
            return
        module, _, qual = nid.partition(":")
        info = self.modules.get(module)
        self.graph.add_node(
            nid, type="module" if qual == MODULE_QUAL else "function",
            module=module, qualname=qual,
            file=info.rel_path if info else None,
            line=(info.functions.get(qual, 1) if info else None))

    def _add_edge(self, src: str, dst: str, kind: EdgeKind, file: str, line: int) -> None:
        if src == dst and kind != EdgeKind.CALL:
            return
        self._ensure_node(src)
        self._ensure_node(dst)
        if self.graph.has_edge(src, dst):
            data = self.graph.edges[src, dst]
            if len(data["sites"]) < 10:
                data["sites"].append((file, line))
            if _KIND_STRENGTH[kind] > _KIND_STRENGTH[EdgeKind(data["kind"])]:
                data["kind"] = kind.value
        else:
            self.graph.add_edge(src, dst, kind=kind.value, sites=[(file, line)])

    def _new_scope(self, info: ModuleInfo) -> Scope:
        return Scope(owner=module_id(info.name), prefix=None, class_qual=None,
                     func_qual=None, locals=ChainMap({}))

    def _add_module_edges(self, info: ModuleInfo) -> None:
        mid = module_id(info.name)
        self._ensure_node(mid)
        for target in sorted(info.local_imports):
            if target != info.name:
                self._add_edge(mid, module_id(target), EdgeKind.IMPORT, info.rel_path, 1)

        scope = self._new_scope(info)
        # Pre-scan module-level assignments so `client = requests.Session()`
        # at the bottom of a file is visible inside functions defined above it.
        for stmt in info.root.named_children:
            if stmt.type == "expression_statement":
                for a in stmt.named_children:
                    if a.type == "assignment":
                        self._record_alias(info, scope, a)

        entry_defs: set[int] = set()
        stack: list[tuple[Node, Scope]] = [(info.root, scope)]
        while stack:
            node, sc = stack.pop()
            t = node.type

            if t == "decorated_definition":
                defn = node.child_by_field_name("definition")
                if defn is not None and any(self._is_entry_decorator(d)
                                            for d in node.children if d.type == "decorator"):
                    entry_defs.add(defn.start_byte)
                stack.extend((c, sc) for c in reversed(node.children))
                continue

            if t == "function_definition":
                name = _text(node.child_by_field_name("name"))
                qual = f"{sc.prefix}.{name}" if sc.prefix else name
                fid = func_id(info.name, qual)
                self._ensure_node(fid)
                if sc.func_qual is not None:
                    self._add_edge(sc.owner, fid, EdgeKind.NESTED, info.rel_path, _line(node))
                if node.start_byte in entry_defs:
                    self.entries.add(fid)
                    self.entries.add(mid)   # the framework imported this module
                inner = Scope(owner=fid, prefix=qual, class_qual=sc.class_qual,
                              func_qual=qual, locals=sc.locals.new_child())
                body = node.child_by_field_name("body")
                params = node.child_by_field_name("parameters")
                if body is not None:
                    stack.append((body, inner))
                if params is not None:          # defaults evaluate in outer scope
                    stack.append((params, sc))
                continue

            if t == "class_definition":
                name = _text(node.child_by_field_name("name"))
                qual = f"{sc.prefix}.{name}" if sc.prefix else name
                inner = Scope(owner=sc.owner, prefix=qual, class_qual=qual,
                              func_qual=sc.func_qual, locals=sc.locals.new_child())
                body = node.child_by_field_name("body")
                if body is not None:
                    stack.append((body, inner))
                supers = node.child_by_field_name("superclasses")
                if supers is not None:
                    stack.append((supers, sc))
                continue

            if t == "if_statement" and sc.func_qual is None and sc.class_qual is None \
                    and _is_main_guard(node.child_by_field_name("condition")):
                self.entries.add(mid)

            if t == "assignment" and sc.func_qual is not None:
                self._record_alias(info, sc, node)

            if t == "call":
                self._handle_call(info, sc, node)

            stack.extend((c, sc) for c in reversed(node.children))

    def _record_alias(self, info: ModuleInfo, scope: Scope, node: Node) -> None:
        left, right = node.child_by_field_name("left"), node.child_by_field_name("right")
        if left is None or right is None or left.type != "identifier":
            return
        if right.type not in ("call", "attribute", "identifier"):
            return
        parts = dotted_parts(right)
        if not parts:
            return
        b = self._lookup_binding(info, scope, parts)
        if b is not None:
            scope.locals.maps[0][_text(left)] = b

    def _handle_call(self, info: ModuleInfo, sc: Scope, node: Node) -> None:
        self.stats["calls_total"] += 1
        fn = node.child_by_field_name("function")
        parts = dotted_parts(fn)
        line = _line(node)
        if not parts:
            self.stats["calls_unresolved"] += 1
        else:
            targets = self._resolve_chain(info, sc, parts)
            if not targets:
                key = "calls_builtin" if len(parts) == 1 and parts[0] in BUILTIN_NAMES \
                    else "calls_unresolved"
                self.stats[key] += 1
            for dst, kind in targets:
                self._add_edge(sc.owner, dst, kind, info.rel_path, line)
                self.stats["calls_external" if dst.startswith(EXT_PREFIX)
                           else "calls_name_matched" if kind == EdgeKind.NAME_MATCH
                           else "calls_resolved_local"] += 1

        # Callbacks: executor.submit(pickle.loads, b), Thread(target=worker)
        args = node.child_by_field_name("arguments")
        if args is None or args.type != "argument_list":
            return
        for arg in args.named_children:
            if arg.type == "keyword_argument":
                arg = arg.child_by_field_name("value")
            if arg is None or arg.type not in ("identifier", "attribute"):
                continue
            aparts = dotted_parts(arg)
            if not aparts or aparts[0] in sc.locals:   # skip data variables
                continue
            for dst, _ in self._resolve_chain(info, sc, aparts, allow_name_match=False):
                self._add_edge(sc.owner, dst, EdgeKind.REFERENCE, info.rel_path, _line(arg))

    def _is_entry_decorator(self, deco: Node) -> bool:
        expr = deco.named_children[0] if deco.named_child_count else None
        parts = dotted_parts(expr)
        if not parts:
            return False
        if len(parts) == 1:
            return parts[0] in ENTRY_DECORATOR_NAMES
        return parts[-1] in ENTRY_DECORATOR_ATTRS


# --------------------------------------------------------------------------- #
# Query API
# --------------------------------------------------------------------------- #

class CallGraph:
    def __init__(self, graph: nx.DiGraph, entries: set[str],
                 third_party_imports: list[ThirdPartyImport], repo: Path,
                 stats: dict[str, int]) -> None:
        self.graph = graph
        self.detected_entries = set(entries)
        self.third_party_imports = third_party_imports
        self.repo = repo
        self.stats = stats

    @classmethod
    def build(cls, repo: str | Path, **kwargs) -> "CallGraph":
        return CallGraphBuilder(repo, **kwargs).build()

    # ---- inventory --------------------------------------------------------- #

    def external_symbols(self, origin: str | None = "third_party") -> set[str]:
        return {d["symbol"] for _, d in self.graph.nodes(data=True)
                if d.get("type") == "external" and (origin is None or d["origin"] == origin)}

    def third_party_packages(self) -> set[str]:
        return {i.top_level for i in self.third_party_imports}

    # ---- entries ----------------------------------------------------------- #

    def resolve_entries(self, specs: Iterable[str]) -> set[str]:
        """Accepts exact ids ("app.main:create_app"), "module:<module>", or a bare
        qualname suffix ("create_app", "Worker.run")."""
        out: set[str] = set()
        for spec in specs:
            if spec in self.graph:
                out.add(spec)
                continue
            hits = {n for n, d in self.graph.nodes(data=True)
                    if d.get("type") == "function"
                    and (d["qualname"] == spec or d["qualname"].endswith("." + spec))}
            if not hits:
                raise ValueError(f"entry point {spec!r} not found in call graph")
            out |= hits
        return out

    def _entries(self, entries: Iterable[str] | None) -> tuple[set[str], bool]:
        if entries:
            return self.resolve_entries(entries), False
        if self.detected_entries:
            return set(self.detected_entries), False
        log.warning("no entry points detected; treating every module's top level as an entry")
        return {n for n, d in self.graph.nodes(data=True) if d.get("type") == "module"}, True

    # ---- reachability ------------------------------------------------------- #

    def sinks_for(self, symbol: str) -> list[str]:
        """Exact match, or prefix match on a dotted boundary: "yaml" matches
        ext:yaml.load, "yaml.load" does NOT match ext:yaml.load_all."""
        out = []
        for n, d in self.graph.nodes(data=True):
            if d.get("type") != "external":
                continue
            s = d["symbol"]
            if s == symbol or s.startswith(symbol + "."):
                out.append(n)
        return sorted(out)

    def reachability(self, symbol: str, entries: Iterable[str] | None = None,
                     max_paths: int = 3) -> ReachabilityResult:
        entry_set, fallback = self._entries(entries)
        sinks = self.sinks_for(symbol)
        sites = [CallSite(u, f, ln) for s in sinks for u in self.graph.predecessors(s)
                 for f, ln in self.graph.edges[u, s]["sites"]]

        def weight(u: str, v: str, d: dict) -> int:
            return HEURISTIC_WEIGHT if EdgeKind(d["kind"]) in HEURISTIC_KINDS else 1

        rev = self.graph.reverse(copy=False)
        candidates: list[tuple[int, list[str]]] = []
        for sink in sinks:
            dist, paths = nx.single_source_dijkstra(rev, sink, weight=weight)
            for e in entry_set & dist.keys():
                candidates.append((dist[e], paths[e][::-1]))

        candidates.sort(key=lambda c: (c[0], len(c[1])))
        out: list[CallPath] = []
        seen: set[tuple[str, ...]] = set()
        for _, nodes in candidates:
            if tuple(nodes) in seen:
                continue
            seen.add(tuple(nodes))
            out.append(self._to_path(nodes))
            if len(out) >= max_paths:
                break

        return ReachabilityResult(
            symbol=symbol, present=bool(sinks), reachable=bool(out),
            matched_sinks=[_pretty(s) for s in sinks], paths=out, call_sites=sites,
            entries_used=len(entry_set), entry_fallback=fallback)

    def _to_path(self, nodes: list[str]) -> CallPath:
        hops = []
        for u, v in zip(nodes, nodes[1:]):
            d = self.graph.edges[u, v]
            f, ln = d["sites"][0]
            hops.append(Hop(u, v, d["kind"], f, ln))
        heuristic = any(EdgeKind(h.kind) in HEURISTIC_KINDS for h in hops)
        return CallPath(nodes[0], nodes[-1], hops, "heuristic" if heuristic else "high")

    # ---- export -------------------------------------------------------------- #

    def summary(self) -> dict:
        return {
            "repo": str(self.repo),
            "stats": self.stats,
            "entries": sorted(self.detected_entries),
            "third_party_packages": sorted(self.third_party_packages()),
            "third_party_imports": [asdict(i) for i in self.third_party_imports],
            "third_party_calls": sorted(self.external_symbols("third_party")),
            "stdlib_calls": sorted(self.external_symbols("stdlib")),
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
        }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build a call graph and check sink reachability.")
    ap.add_argument("repo", help="path to a Python repository")
    ap.add_argument("-s", "--symbol", action="append", default=[],
                    help="sink to check, e.g. yaml.load (repeatable)")
    ap.add_argument("-e", "--entry", action="append", default=[],
                    help="entry point override, e.g. app.main:create_app (repeatable)")
    ap.add_argument("--include-tests", action="store_true")
    ap.add_argument("--no-name-match", action="store_true",
                    help="disable unknown-receiver method linking (fewer FPs, more FNs)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    cg = CallGraph.build(args.repo, include_tests=args.include_tests,
                         name_match=not args.no_name_match)
    results = [cg.reachability(s, args.entry or None) for s in args.symbol]

    if args.json:
        print(json.dumps({"summary": cg.summary(),
                          "reachability": [r.to_dict() for r in results]}, indent=2))
        return 0

    s = cg.summary()
    print(f"Repo: {s['repo']}")
    print(f"  files={s['stats'].get('files_parsed', 0)} functions={s['stats'].get('functions', 0)} "
          f"nodes={s['nodes']} edges={s['edges']}")
    print(f"  entry points: {len(s['entries'])}")
    for e in s["entries"]:
        print(f"    • {e}")
    print(f"  third-party packages: {', '.join(s['third_party_packages']) or '-'}")
    print(f"  third-party calls:    {', '.join(s['third_party_calls']) or '-'}")
    for r in results:
        verdict = "REACHABLE" if r.reachable else ("present, unreachable" if r.present else "not called")
        print(f"\n[{verdict}] {r.symbol}")
        for p in r.paths:
            print(f"  confidence={p.confidence}")
            print("    " + p.render().replace("\n", "\n    "))
        if r.present and not r.reachable:
            for cs in r.call_sites:
                print(f"    dead call site: {cs.file}:{cs.line} in {cs.caller}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

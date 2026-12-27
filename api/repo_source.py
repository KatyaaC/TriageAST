"""
api/repo_source.py — turn a request's `repo` into a directory, safely.

The endpoint accepts attacker-controllable input, so:
  local paths  must resolve (symlinks included) inside an allowed root
  git URLs     https only, allow-listed hosts, no embedded credentials,
               ref validated (no option injection), shallow single-branch clone,
               every non-https transport disabled, hooks disabled, no prompts,
               hard timeout
Cloned code is only ever PARSED (tree-sitter / TOML), never imported or run.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_GIT_HOSTS = ("github.com", "gitlab.com", "bitbucket.org", "codeberg.org")
_REF = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,99}$")
_URL_PATH = re.compile(r"^/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+?(\.git)?/?$")


class RepoSourceError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status, self.detail = status, detail


def is_git_url(value: str) -> bool:
    """Anything that looks like a Git remote, incl. transport syntax (ext::, fd::),
    is routed to URL validation, where everything but https is refused."""
    return "://" in value or value.startswith("git@") or bool(re.match(r"^[A-Za-z][\w+.-]*::", value))


def resolve_local(value: str, allowed_roots: list[Path]) -> Path:
    p = Path(value)
    if not p.is_absolute():
        p = Path.cwd() / p
    p = p.resolve()                                   # collapses .. and follows symlinks
    if not any(p == r or p.is_relative_to(r) for r in (x.resolve() for x in allowed_roots)):
        raise RepoSourceError(403, "path is outside the allowed repository roots")
    if not p.is_dir():
        raise RepoSourceError(404, "repository path does not exist or is not a directory")
    return p


def validate_git_url(url: str, hosts: tuple[str, ...] = DEFAULT_GIT_HOSTS) -> str:
    u = urlparse(url)
    if u.scheme != "https":
        raise RepoSourceError(400, "only https:// Git URLs are accepted")
    if u.username or u.password:
        raise RepoSourceError(400, "credentials in the URL are not accepted")
    if (u.hostname or "").lower() not in hosts:
        raise RepoSourceError(400, f"host not allowed; allowed: {', '.join(hosts)}")
    if u.query or u.fragment or u.port not in (None, 443) or not _URL_PATH.match(u.path):
        raise RepoSourceError(400, "URL must look like https://<host>/<owner>/<repo>[.git]")
    return url


def validate_ref(ref: str | None) -> str | None:
    if ref is None:
        return None
    if not _REF.match(ref) or ".." in ref:
        raise RepoSourceError(400, "invalid ref")
    return ref


def clone(url: str, ref: str | None, dest: Path, hosts: tuple[str, ...] = DEFAULT_GIT_HOSTS,
          timeout: int = 180, runner=subprocess.run) -> tuple[Path, str | None]:
    validate_git_url(url, hosts)
    ref = validate_ref(ref)
    cmd = ["git", "-c", "protocol.allow=never", "-c", "protocol.https.allow=always",
           "-c", "core.hooksPath=/dev/null", "-c", "credential.helper=",
           "clone", "--depth", "1", "--single-branch", "--no-tags", "--filter=blob:limit=2m"]
    if ref:
        cmd += ["--branch", ref]
    cmd += ["--", url, str(dest)]
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1",
           "GIT_ASKPASS": "/bin/true"}
    try:
        res = runner(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        raise RepoSourceError(504, "git clone timed out")
    if res.returncode != 0:
        raise RepoSourceError(422, "git clone failed: " + (res.stderr or "").strip()[-300:])
    commit = None
    try:
        rev = runner(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True,
                     text=True, timeout=30, env=env)
        commit = rev.stdout.strip() or None
    except Exception:
        pass
    return dest, commit

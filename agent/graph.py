"""
agent/graph.py — the LangGraph wiring.

    START → rewrite → retrieve → verify ─┬─(findings)→ patch → END
                                          └─(none)─────────────→ END

State is a TypedDict; `trace` uses an add-reducer so every node appends one
line of provenance that ends up in the API response.
"""

from __future__ import annotations

import operator
from functools import partial
from typing import Annotated

from langgraph.graph import END, START, StateGraph

from agent.models import (Candidate, DependencyAlert, Finding, PatchProposal, RewrittenQuery,
                          TriageState)
from agent.nodes import (TriageContext, has_affected_findings, patch_node, retrieve_node,
                         rewrite_node, verify_node)


class GraphState(TriageState, total=False):
    alert: DependencyAlert
    queries: list[RewrittenQuery]
    candidates: list[Candidate]
    findings: list[Finding]
    patch: PatchProposal | None
    trace: Annotated[list[str], operator.add]


def build_graph(ctx: TriageContext):
    g = StateGraph(GraphState)
    g.add_node("rewrite", partial(rewrite_node, ctx=ctx))
    g.add_node("retrieve", partial(retrieve_node, ctx=ctx))
    g.add_node("verify", partial(verify_node, ctx=ctx))
    g.add_node("patch", partial(patch_node, ctx=ctx))
    g.add_edge(START, "rewrite")
    g.add_edge("rewrite", "retrieve")
    g.add_edge("retrieve", "verify")
    g.add_conditional_edges("verify", has_affected_findings, {"patch": "patch", "end": END})
    g.add_edge("patch", END)
    return g.compile()

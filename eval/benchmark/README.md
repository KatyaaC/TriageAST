# CVE-PatchRAG labeled benchmark

Ten small repositories pinned to real vulnerable versions of PyYAML, requests,
Jinja2 and FastAPI. Advisories come from the bundled snapshot of the PyPA
advisory database in `tests/fixtures/agent_osv` (CC-BY 4.0), so results are
reproducible and do not drift as OSV publishes new records.

## Labeling policy

Each `labels.json` lists **every** advisory a plain version scanner reports for
that repo (the evaluator fails if one is missing). An advisory is labeled
`exploitable: true` iff the trigger condition documented in the advisory text is
exercised on a code path reachable from an entry point (HTTP route, CLI `__main__`).
The `why` field cites the condition. Scope decisions:

- Deployment configuration (proxy environment variables, TMPDIR permissions) is
  out of scope; only what the code does counts.
- Advisories triggered from inside templates (Jinja filters) are exploitable only
  when an attacker controls the template or the filter is used on attacker data.

Labels are hand-written by the author of this repo. Treat results as a
regression benchmark for this tool, not as a general claim about all Python code.

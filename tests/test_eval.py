"""Evaluation: metric math (hand-computed), label integrity, and the end-to-end
run that produces the README/resume numbers."""

from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path

import pytest

from agent.llm import MockLLM
from agent.reranker import LexicalReranker
from eval.metrics import Confusion, alert_reduction, confusion, fp_reduction, mean, ndcg_at_k
from eval.run_eval import (BENCHMARK, LabelError, baseline_alerts, benchmark_repos,
                           build_snapshot_index, run_evaluation)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def test_confusion_and_derived():
    c = confusion([(True, True), (True, False), (False, True), (False, False), (True, True)])
    assert (c.tp, c.fp, c.fn, c.tn, c.flagged) == (2, 1, 1, 1, 3)
    assert c.precision == pytest.approx(2 / 3) and c.recall == pytest.approx(2 / 3)
    assert c.f1 == pytest.approx(2 / 3)
    base = Confusion(tp=9, fp=17)
    assert fp_reduction(base, Confusion(tp=9, fp=13)) == pytest.approx(100 * 4 / 17)
    assert alert_reduction(base, Confusion(tp=9, fp=13)) == pytest.approx(100 * 4 / 26)
    assert Confusion().precision == 0.0 and fp_reduction(Confusion(), Confusion()) == 0.0


def test_ndcg_hand_computed():
    assert ndcg_at_k([1, 0, 0]) == 1.0
    # relevant item at rank 2 of 3: (1/log2 3) / 1
    assert ndcg_at_k([0, 1, 0]) == pytest.approx(1 / math.log2(3))
    # two relevant at ranks 1 and 3 vs ideal ranks 1 and 2
    assert ndcg_at_k([1, 0, 1]) == pytest.approx((1 + 1 / 2) / (1 + 1 / math.log2(3)))
    assert ndcg_at_k([0, 0, 0]) is None
    assert ndcg_at_k([0, 0, 0, 0, 0, 1]) == 0.0           # beyond the cut-off
    assert mean([None, 1.0, 0.5]) == 0.75 and mean([None]) is None


# --------------------------------------------------------------------------- #
# Benchmark integrity
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def index():
    return build_snapshot_index()


def test_every_alert_is_labeled(index):
    repos = benchmark_repos()
    alerts = [a for r in repos for a in baseline_alerts(r, index)]
    assert len(repos) == 10 and len(alerts) == 26 and sum(a.label for a in alerts) == 9
    for r in repos:
        labels = json.loads((r / "labels.json").read_text())
        assert all(v["why"].strip() for v in labels.values())


def test_missing_and_stale_labels_fail_loudly(tmp_path, index):
    repo = tmp_path / "r"
    shutil.copytree(BENCHMARK / "b04_webhook_client", repo)
    labels = json.loads((repo / "labels.json").read_text())
    labels.pop("CVE-2018-18074")
    labels["CVE-2000-0001"] = {"exploitable": False, "why": "stale"}
    (repo / "labels.json").write_text(json.dumps(labels))
    with pytest.raises(LabelError) as e:
        baseline_alerts(repo, index)
    assert "unlabeled alert" in str(e.value) and "CVE-2000-0001" in str(e.value)


# --------------------------------------------------------------------------- #
# End-to-end (deterministic, offline)
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def results(tmp_path_factory, index):
    out = tmp_path_factory.mktemp("eval")
    s = run_evaluation(out, llm=MockLLM(), reranker=LexicalReranker(), index=index)
    return s, Path(s["output_dir"])


def test_headline_numbers(results):
    rows = {r["system"]: r for r in results[0]["rows"]}
    base, sys_ = rows["baseline"], rows["cve-patchrag"]
    assert (base["alerts_flagged"], base["fp"], base["recall_pct"]) == (26, 17, 100.0)
    assert (sys_["fp"], sys_["fn"], sys_["recall_pct"]) == (13, 0, 100.0)
    assert sys_["fp_reduction_pct"] == pytest.approx(23.5)
    assert sys_["precision_pct"] > base["precision_pct"]
    assert sys_["ndcg_at_5"] > base["ndcg_at_5"]
    assert sys_["citation_faithfulness_pct"] == 100.0 and sys_["version_faithfulness_pct"] == 100.0
    assert base["citation_faithfulness_pct"] is None
    ro = rows["cve-patchrag-reachable-only"]
    assert ro["precision_pct"] == 100.0 and ro["recall_pct"] < 100.0
    assert rows["cve-patchrag-aggressive"]["fp"] <= sys_["fp"]


def test_guardrail_stress(results):
    g = results[0]["guardrail_stress"]
    assert g["citation_faithfulness_pre_pct"] < 100 and g["version_faithfulness_pre_pct"] == 0.0
    assert g["citation_faithfulness_post_pct"] == 100.0 and g["version_faithfulness_post_pct"] == 100.0
    assert g["violations_caught"] >= g["patches"] > 0


def test_output_files(results):
    s, run_dir = results
    for name in ("summary.json", "summary.csv", "per_alert.csv", "summary.md"):
        assert (run_dir / name).is_file() and (run_dir.parent / "latest" / name).is_file()
    rows = list(csv.DictReader((run_dir / "summary.csv").open()))
    assert [r["system"] for r in rows][:2] == ["baseline", "cve-patchrag"]
    per = list(csv.DictReader((run_dir / "per_alert.csv").open()))
    assert {r["outcome"] for r in per} <= {"TP", "FP", "TN", "FN"}
    assert len([r for r in per if r["system"] == "baseline"]) == 26
    md = (run_dir / "summary.md").read_text()
    assert "| cve-patchrag |" in md and s["meta"]["benchmark_hash"] in md
    assert s["meta"]["llm"] == "mock" and len(s["meta"]["benchmark_hash"]) == 16


def test_results_are_deterministic(results, tmp_path, index):
    again = run_evaluation(tmp_path, llm=MockLLM(), reranker=LexicalReranker(), index=index,
                           stress=False, write=False)
    assert again["rows"] == results[0]["rows"]

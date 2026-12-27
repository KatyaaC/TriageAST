"""Loader + alias dedupe, on real PyPA/GHSA records (tests/fixtures/osv)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from ingestion.dedupe import dedupe, merge_group
from ingestion.osv_loader import LoadStats, iter_raw_records, load_advisories, parse_osv, zip_bytes

OSV = Path(__file__).parent / "fixtures" / "osv"


@pytest.fixture(scope="module")
def raw():
    return list(load_advisories([OSV]))


@pytest.fixture(scope="module")
def merged(raw):
    advs, stats = dedupe(copy.deepcopy(raw))
    return {a.id: a for a in advs}, stats


# --------------------------------------------------------------------------- #
# Loader
# --------------------------------------------------------------------------- #

def test_loads_yaml_and_json(raw):
    ids = {a.id for a in raw}
    assert {"PYSEC-2020-96", "GHSA-6757-jp84-gxfx", "PYSEC-2026-4403",
            "GHSA-8w9h-qcf8-jg86", "PYSEC-2023-121", "GHSA-npm0-only-test"} <= ids


def test_parse_ghsa_fields(raw):
    g = next(a for a in raw if a.id == "GHSA-6757-jp84-gxfx")
    assert g.cwe_ids == {"CWE-20"} and g.severity == "CRITICAL" and g.github_reviewed
    assert any(v.startswith("CVSS:3.1/") for v in g.cvss_vectors)
    assert g.affected[0].name == "pyyaml" and g.affected[0].ecosystem == "PyPI"
    assert len(g.fix_commits()) == 3          # 2 commit URLs + 1 PR, typed WEB not FIX


def test_parse_ecosystem_specific_imports(raw):
    o = next(a for a in raw if a.id == "PYSEC-2026-4403")
    assert o.affected[0].imports == [{"attribute": "loads", "modules": ["orjson"]}]
    assert o.affected[0].ranges[0].type == "GIT"   # GIT range is parsed, ignored by versions.py


def test_withdrawn_is_parsed(raw):
    assert next(a for a in raw if a.id == "PYSEC-2023-121").withdrawn


def test_zip_source_and_bad_files(tmp_path):
    rec = json.loads((OSV / "ghsa" / "GHSA-6757-jp84-gxfx.json").read_text())
    z = tmp_path / "all.zip"
    z.write_bytes(zip_bytes({"GHSA-6757-jp84-gxfx.json": rec, "README.txt": {}}))
    d = tmp_path / "dir"
    d.mkdir()
    (d / "broken.json").write_text("{not json")
    (d / "noid.json").write_text("{}")
    stats = LoadStats()
    got = [o for o, _ in iter_raw_records(z, stats)] + [o for o, _ in iter_raw_records(d, stats)]
    assert len(got) == 1 and stats.records == 1
    assert len(stats.errors) == 1 and "broken.json" in stats.errors[0]


def test_missing_source():
    with pytest.raises(FileNotFoundError):
        list(iter_raw_records("/nope/nothing"))


# --------------------------------------------------------------------------- #
# Dedupe
# --------------------------------------------------------------------------- #

def test_stats(merged):
    _, s = merged
    assert (s.input_records, s.withdrawn, s.groups, s.merged_groups, s.dropped_other_ecosystems) \
        == (8, 1, 4, 2, 1)


def test_twins_collapse_under_cve_display_id(merged):
    m, _ = merged
    y = m["CVE-2020-1747"]
    assert y.all_ids == {"CVE-2020-1747", "GHSA-6757-jp84-gxfx", "PYSEC-2020-96"}
    assert y.sources == {"GHSA-6757-jp84-gxfx", "PYSEC-2020-96"}


def test_ghsa_case_preserved(merged):
    m, _ = merged
    assert "GHSA-8w9h-qcf8-jg86" in m["CVE-2026-111182"].all_ids


def test_conflicting_ranges_are_both_kept(merged):
    y, _ = merged[0]["CVE-2020-1747"], None
    intro = sorted(r.events[0]["introduced"] for r in y.affected[0].ranges)
    assert intro == ["5.1", "5.1b7"]
    assert "5.2b1" in y.affected[0].versions      # PYSEC's version list survives the merge


def test_curated_text_and_metadata_win(merged):
    y = merged[0]["CVE-2020-1747"]
    assert y.summary == "Improper Input Validation in PyYAML"   # reviewed GHSA summary
    assert y.severity == "CRITICAL" and y.cwe_ids == {"CWE-20"}


def test_empty_affected_twin_gets_packages(merged):
    o = merged[0]["CVE-2026-111182"]     # GHSA twin had "affected": []
    assert o.packages == ["orjson"] and o.cwe_ids == {"CWE-328"}
    assert o.affected[0].imports


def test_withdrawn_and_other_ecosystems_dropped(merged):
    m, _ = merged
    assert not any("PYSEC-2023-121" in a.all_ids for a in m.values())
    assert not any("GHSA-npm0-only-test" in a.all_ids for a in m.values())


def test_transitive_alias_chain():
    a = parse_osv({"id": "PYSEC-1", "aliases": ["GHSA-aaaa-bbbb-cccc"],
                   "affected": [{"package": {"name": "x", "ecosystem": "PyPI"}}]})
    b = parse_osv({"id": "GHSA-aaaa-bbbb-cccc", "aliases": ["CVE-2024-0001"]})
    c = parse_osv({"id": "OSV-3", "aliases": ["cve-2024-0001"],       # case differs
                   "affected": [{"package": {"name": "X", "ecosystem": "PyPI"}}]})
    out, stats = dedupe([a, b, c])
    assert len(out) == 1 and stats.merged_groups == 1
    assert out[0].id == "CVE-2024-0001"
    assert out[0].packages == ["x"] and len(out[0].affected) == 1


def test_unrelated_records_stay_separate():
    a = parse_osv({"id": "PYSEC-1", "affected": [{"package": {"name": "a", "ecosystem": "PyPI"}}]})
    b = parse_osv({"id": "PYSEC-2", "affected": [{"package": {"name": "b", "ecosystem": "PyPI"}}]})
    assert len(dedupe([a, b])[0]) == 2


def test_severity_takes_max_and_dates_span():
    a = parse_osv({"id": "GHSA-aaaa-bbbb-cccc", "aliases": ["PYSEC-9"], "published": "2021-01-01",
                   "modified": "2021-02-01", "database_specific": {"severity": "moderate"}})
    b = parse_osv({"id": "PYSEC-9", "published": "2020-01-01", "modified": "2023-01-01",
                   "database_specific": {"severity": "HIGH"}})
    m = merge_group([a, b])
    assert m.severity == "HIGH" and m.published == "2020-01-01" and m.modified == "2023-01-01"
    assert m.id == "GHSA-aaaa-bbbb-cccc"           # no CVE: GHSA preferred over PYSEC


def test_ecosystem_filter_can_be_disabled(raw):
    out, _ = dedupe(copy.deepcopy(raw), ecosystem=None, drop_withdrawn=False)
    ids = {i for a in out for i in a.all_ids}
    assert "GHSA-npm0-only-test" in ids and "PYSEC-2023-121" in ids

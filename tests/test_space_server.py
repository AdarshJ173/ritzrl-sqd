"""Tests for the stdlib JSON API in space/server.py, run against the real result files."""
import importlib
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def srv():
    os.environ["SITE_DIR"] = str(ROOT / "docs")
    os.environ["RESULTS_DIR"] = str(ROOT / "results")
    sys.path.insert(0, str(ROOT / "space"))
    mod = importlib.import_module("server")
    importlib.reload(mod)
    mod.load.cache_clear()
    return mod


def test_bare_list_files_are_wrapped_with_default_molecule(srv):
    raw = json.loads((ROOT / "results" / "eval_v0_all.json").read_text())
    assert isinstance(raw, list)
    d = srv.load("eval_v0_all")
    assert len(d["records"]) == len(raw)
    assert all(r["mol"] == "N2" for r in d["records"])


def _independent_means(file, p):
    d = json.loads((ROOT / "results" / f"{file}.json").read_text())
    acc = {}
    for r in d["records"]:
        if r.get("p") == p:
            acc.setdefault((r["method"], r["r"]), []).append(r["traj"][-1][2])
    return {k: sum(v) / len(v) for k, v in acc.items()}


def test_summary_matches_an_independent_recomputation(srv):
    want = _independent_means("a3_n2_80", 0.05)
    got = srv.summary("a3_n2_80", {"p": "0.05"})["rows"]
    assert got, "no rows"
    for row in got:
        assert row["n"] == 5
        assert row["mean_mha"] == pytest.approx(want[(row["method"], row["r"])], abs=1e-3)


def test_summary_reproduces_the_published_80_string_means(srv):
    rows = srv.summary("a3_n2_80", {"p": "0.05"})["rows"]
    by = {}
    for row in rows:
        by.setdefault(row["method"], []).append(row["mean_mha"])
    # Means over the five held-out bonds, as printed in the README and model card.
    assert round(sum(by["hb"]) / len(by["hb"]), 2) == 13.87
    assert round(sum(by["rl3"]) / len(by["rl3"]), 2) == 14.93
    assert round(sum(by["pt2"]) / len(by["pt2"]), 2) == 12.60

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

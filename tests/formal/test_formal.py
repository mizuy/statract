"""Prototype in ``formal/``: Lean checks the analysis, statract runs it.

The executor tests use the checked-in plan and need no Lean. The Lean tests are
skipped when ``lake`` is not installed.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

FORMAL = Path(__file__).resolve().parents[2] / "formal"
PLAN = FORMAL / "plans" / "bleeding.json"


def _load(name: str):
    path = FORMAL / "executor" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"formal_executor_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def executor():
    return _load("run")


@pytest.fixture(scope="module")
def data():
    return _load("demo_data").simulate()


def test_executor_runs_the_plan(executor, data):
    results, report = executor.run(PLAN.read_text(encoding="utf-8"), data)
    primary = results[0]
    assert primary["role"] == "primary"
    assert primary["estimand"]["effect"] == "ATE"
    # Learn chapter 6: ATE weights give -5.6 points on these data.
    assert primary["estimate"] == pytest.approx(-0.0557, abs=5e-4)
    status = {c["text"]: c["status"] for c in primary["checks"]}
    assert list(status.values()) == ["ok", "warning", "warning"]
    assert "証明済み" in report and "データで確認" in report and "人が判断" in report


def test_executor_stops_on_duplicate_units(executor, data):
    import polars as pl

    doubled = pl.concat([data, data.head(5)])
    results, report = executor.run(PLAN.read_text(encoding="utf-8"), doubled)
    assert results[0]["estimate"] is None
    assert "結果は出しません" in report


def test_executor_refuses_unknown_calls(executor, data):
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    plan["analyses"][0]["steps"][0]["call"] = "os.system"
    with pytest.raises(ValueError, match="no executor"):
        executor.run(json.dumps(plan), data)


lean = pytest.mark.skipif(shutil.which("lake") is None, reason="Lean (lake) is not installed")

WRONG = {
    "01_att_for_ate": "Type mismatch",
    "02_post_treatment": "治療前（baseline）とした変数だけ",
    "03_missing_confounder": "バックドア基準を満たしません",
    "04_collider": "バックドア基準を満たしません",
    "05_classical_variance": "通常の分散は使えません",
    "06_wrong_scale": "Type mismatch",
    "07_unknown_variable": "Unknown identifier",
    "08_bad_declaration": "宣言につじつまの合わない点",
}


@pytest.fixture(scope="module")
def built():
    subprocess.run(["lake", "build"], cwd=FORMAL, check=True, capture_output=True)


@lean
def test_checked_in_plan_is_what_lean_exports(built):
    out = subprocess.run(["lake", "exe", "export"], cwd=FORMAL, check=True, capture_output=True, text=True)
    assert json.loads(out.stdout) == json.loads(PLAN.read_text(encoding="utf-8"))


@lean
@pytest.mark.parametrize("name", sorted(WRONG))
def test_wrong_analysis_does_not_type_check(built, name):
    out = subprocess.run(
        ["lake", "env", "lean", f"wrong/{name}.lean"], cwd=FORMAL, capture_output=True, text=True
    )
    assert out.returncode != 0
    assert WRONG[name] in out.stdout + out.stderr


@lean
def test_every_wrong_file_is_listed():
    assert sorted(p.stem for p in (FORMAL / "wrong").glob("*.lean")) == sorted(WRONG)

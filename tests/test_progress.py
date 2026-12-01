"""statract.progress: the progress file of long runs."""

from __future__ import annotations

import json

import pytest

from statract.progress import ProgressFile


def test_writer_throttles_and_finishes(tmp_path) -> None:
    p = tmp_path / "a" / "x.progress.json"
    pf = ProgressFile(p, total=10, every=3600.0, info={"seed": 1})
    d = json.loads(p.read_text())
    # The format kage progress reads: job, done, total, started, updated (Unix seconds), note.
    assert d["job"] == "x" and d["done"] == 0 and d["total"] == 10
    assert isinstance(d["started"], float) and isinstance(d["updated"], float)
    pf.update(1, phase="warmup")  # phase change: written
    d = json.loads(p.read_text())
    assert d["done"] == 1 and d["note"] == "warmup"
    pf.update(2)  # within `every`: not written
    assert json.loads(p.read_text())["done"] == 1
    pf.update(10)  # last unit: written
    d = json.loads(p.read_text())
    assert d["done"] == 10 and d["info"] == {"seed": 1}
    pf.finish(loss=1.5)
    d = json.loads(p.read_text())
    assert d["status"] == "done" and d["eta_s"] is None and d["extra"]["loss"] == 1.5
    assert not list(p.parent.glob(".*tmp"))


def test_context_marks_failure(tmp_path) -> None:
    p = tmp_path / "f.progress.json"
    with pytest.raises(ValueError), ProgressFile(p, total=5) as pf:
        pf.update(2)
        raise ValueError("boom")
    d = json.loads(p.read_text())
    assert d["status"] == "failed" and d["extra"]["error"] == "ValueError" and "failed" in d["note"]

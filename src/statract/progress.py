"""Progress files for long runs (NUTS chains, MLE fits, simulations).

A long job writes one small JSON file and rewrites it every ``every``
seconds, so anyone can see how far it is without opening its log. tqdm bars
are for a terminal; in a log they pile up as ``\r`` lines.

The file follows the format that ``kage progress`` (studyloop kagegate)
reads: ``job``, ``done``, ``total``, ``started``, ``updated`` (Unix
seconds) and ``note``. Name it ``<something>.progress.json``. It also keeps
``phase``, ``eta_s`` (time left, from the rate within the current phase),
``status`` (running / done / failed) and extra fields. The modification time
is the heartbeat: a reader that sees no write for a while can call the run
stalled.

::

    from statract.progress import ProgressFile

    with ProgressFile("out/nuts_F_chain1.progress.json", total=1000, job="NUTS F chain 1") as pf:
        for i in range(1000):
            ...
            pf.update(i + 1, phase="warmup" if i < 500 else "sampling", divergences=div)

The file is replaced atomically. Leaving the ``with`` block normally marks
the run ``done``; an exception marks it ``failed`` with the exception type.

Standard library only.
"""

from __future__ import annotations

import json
import math
import os
import socket
import time
from pathlib import Path
from typing import Any

__all__ = ["SUFFIX", "ProgressFile"]

SUFFIX = ".progress.json"


class ProgressFile:
    """A JSON progress file rewritten at most every ``every`` seconds.

    Args:
        path: File to write. Folders are created. Name it
            ``<something>.progress.json`` so ``kage progress`` finds it.
        total: Total units of work (iterations, draws, people), or ``None``
            when the end is not known in advance (an optimizer); the file
            then has a count and no fraction or time left.
        job: Short name shown by the reader. Default: the file name.
        every: Seconds between writes. The first update, a phase change and
            the last unit are always written.
        info: Fixed fields to keep in the file (settings, seed, sex).
    """

    def __init__(
        self,
        path: str | os.PathLike,
        *,
        total: int | None,
        job: str = "",
        every: float = 30.0,
        info: dict[str, Any] | None = None,
    ) -> None:
        self.path = Path(path)
        self.total = None if total is None else int(total)
        self.job = job or self.path.name.removesuffix(SUFFIX)
        self.every = float(every)
        self.info = dict(info or {})
        self.started = time.time()
        self.done = 0
        self.phase = ""
        self.extra: dict[str, Any] = {}
        self._last_write = -math.inf
        self._phase_start = (self.started, 0)
        self._write("running")

    def update(self, done: int, *, phase: str | None = None, force: bool = False, **extra: Any) -> None:
        """Record ``done`` units. Extra keyword fields are kept until replaced."""
        self.done = int(done)
        self.extra.update(extra)
        new_phase = phase is not None and phase != self.phase
        if new_phase:
            self.phase = phase
            self._phase_start = (time.time(), self.done)
        last = self.total is not None and self.done >= self.total
        if force or new_phase or last or time.time() - self._last_write >= self.every:
            self._write("running")

    def finish(self, status: str = "done", **extra: Any) -> None:
        """Mark the run ``done`` (or ``failed``) and write the file."""
        self.extra.update(extra)
        self._write(status)

    def __enter__(self) -> ProgressFile:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.finish("done")
        else:
            self.finish("failed", error=exc_type.__name__)

    # ------------------------------------------------------------------

    def _eta(self, now: float) -> float | None:
        if self.total is None or self.done <= 0:
            return None
        # Rate within the current phase when it has some units (NUTS warm-up is slower than sampling),
        # otherwise the whole run.
        t0, d0 = self._phase_start
        if self.done - d0 >= 5 and now > t0:
            rate = (self.done - d0) / (now - t0)
        else:
            rate = self.done / max(now - self.started, 1e-9)
        return max(self.total - self.done, 0) / rate if rate > 0 else None

    def _write(self, status: str) -> None:
        now = time.time()
        note = " ".join(x for x in (self.phase, "" if status == "running" else status) if x)
        data = {
            "job": self.job,
            "done": self.done,
            "total": self.total,
            "started": self.started,
            "updated": now,
            "note": note,
            "status": status,
            "phase": self.phase,
            "elapsed_s": round(now - self.started, 1),
            "eta_s": None if status != "running" else _round(self._eta(now)),
            "every_s": self.every,
            "pid": os.getpid(),
            "host": socket.gethostname(),
            **({"info": self.info} if self.info else {}),
            **({"extra": _jsonable(self.extra)} if self.extra else {}),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
        os.replace(tmp, self.path)
        self._last_write = now


def _round(x: float | None) -> float | None:
    return None if x is None else round(float(x), 1)


def _jsonable(d: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in d.items():
        try:
            json.dumps(v)
            out[k] = v
        except TypeError:
            try:
                out[k] = float(v)
            except (TypeError, ValueError):
                out[k] = str(v)
    return out

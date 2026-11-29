"""Speed checks for statract.calib: catch slowdowns before they merge.

Each workload times one hot path of a calibration (exp(Q t), propagate, the
forward likelihood and its gradient, the Hessian, a full fit, the simulator).
It reports the compile time (first call) and the steady-state time (median
of repeated calls).

Timings depend on the machine, so a single number means little. ``compare``
runs the same workloads against two source trees (the base branch and this
branch) on the same machine, alternating between them, and fails when this
branch is clearly slower:

    # this branch against origin/main
    git worktree add /tmp/base origin/main
    uv run python bench/perf/calib_perf.py compare --base /tmp/base/src --head src

    # one tree only
    uv run python bench/perf/calib_perf.py run --src src

A workload that fails on the base tree (for example a new function) is
reported as new and not compared.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

# Steady-state time: fail when head / base exceeds this and the difference is
# larger than MIN_DIFF_S (tiny workloads are mostly noise).
STEADY_RATIO = 1.25
MIN_DIFF_S = 0.01
# Compile time varies more between runs.
COMPILE_RATIO = 1.5
MIN_COMPILE_DIFF_S = 0.5


# ---------------------------------------------------------------- workloads
def _workloads() -> dict[str, Callable[[], tuple[Callable[[], object], Callable[[], object]]]]:
    """Each entry returns ``(first, again)``: the first call (compiles) and a repeat call."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from statract.calib import (
        exam_matrices,
        fit_mle,
        forward_loglik,
        generator,
        pad_series,
        propagate,
        simulate_exams,
        split_gaps,
        steps_for,
        transition,
        unique_times,
    )

    edges7 = [(0, 1), (0, 4), (1, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 6)]
    edges3 = [(0, 1), (1, 2)]
    mu = 0.01

    def jit_pair(f, *args):
        g = jax.jit(f)
        return (lambda: jax.block_until_ready(g(*args))), (lambda: jax.block_until_ready(g(*args)))

    def transition_batch():
        rng = np.random.default_rng(0)
        rates = jnp.asarray(rng.uniform(0, 0.4, (20000, 8)))
        t = jnp.asarray(rng.uniform(0.1, 5.0, 20000))
        return jit_pair(lambda r, t: transition(generator(7, edges7, r), t), rates, t)

    def propagate_rows(steps, n):
        def make():
            rng = np.random.default_rng(1)
            rates = jnp.asarray(rng.uniform(0, 0.4, (n, 8)))
            p = jnp.asarray(rng.dirichlet(np.ones(7), n))
            return jit_pair(lambda p, r: propagate(p, 7, edges7, r, 1.0, order=14, steps=steps), p, rates)

        return make

    def example1_data(n=100000):
        rng = np.random.default_rng(2)
        g = rng.integers(1, 6, n).astype(float)
        y = np.stack([rng.binomial(1, 0.1, n), rng.choice(3, n, p=[0.85, 0.1, 0.05])], axis=1)
        return jnp.asarray(y), g

    def example1_nll(y, g):
        gap_values, gap_index = unique_times(np.stack([np.zeros_like(g), g], axis=1))

        def nll(theta):
            lam, d = jnp.exp(theta[0]), jax.nn.sigmoid(theta[1])
            q = generator(3, edges3, jnp.stack([lam, jnp.asarray(mu)]))
            p0 = transition(q, 10.0)[0].at[2].set(0.0)
            trans = transition(q, gap_values)[gap_index]
            em, rs = exam_matrices(3, {1: (d, 1)}, certain={2: 2})
            return -forward_loglik(p0, trans, em, y, reset=rs).sum()

        return nll

    def forward_matrix_grad():
        nll = example1_nll(*example1_data())
        return jit_pair(jax.value_and_grad(nll), jnp.array([np.log(0.03), 0.0]))

    def example2_data(n):
        rng = np.random.default_rng(3)
        first = rng.uniform(55, 70, n)
        steps = np.cumsum(rng.integers(1, 6, (n, 3)), axis=1)
        times = first[:, None] + np.concatenate([np.zeros((n, 1)), steps], axis=1)
        times[rng.random(n) < 0.4, 3] = np.nan

        def rates(age):
            return np.stack([np.exp(np.log(0.02) + 0.04 * (age - 60.0)), np.full_like(age, mu)], axis=1)

        df = simulate_exams(3, edges3, rates, times, start=np.array([1.0, 0, 0]), entry=50.0,
                            detect={1: (0.6, 1)}, certain={2: 2}, stop_codes=(2,), seed=4)
        import polars as pl

        return pad_series(df.with_columns(entry=pl.lit(50.0)), id="id", time="time", obs="y", entry="entry")

    def example2_nll(s):
        sub = split_gaps(s["time"], s["gap"], step=1.0)
        y, mask = jnp.asarray(s["y"]), jnp.asarray(s["mask"])
        xs = (jnp.asarray(sub["mid"]), jnp.asarray(sub["dt"]))

        def nll(theta, steps=1):
            em, rs = exam_matrices(3, {1: (jax.nn.sigmoid(theta[2]), 1)}, certain={2: 2})

            def move(alpha, x):
                mid, dt = x
                lam = jnp.exp(theta[0] + theta[1] * (mid - 60.0))
                r = jnp.stack([lam, jnp.full_like(lam, mu)], axis=-1) * dt[..., None]

                def one(a, r_m):
                    return propagate(a, 3, edges3, r_m, order=14, steps=steps), None

                return jax.lax.scan(one, alpha, jnp.moveaxis(r, 1, 0))[0]

            return -forward_loglik(jnp.array([1.0, 0, 0]), move, em, y, reset=rs, mask=mask, trans_xs=xs).sum()

        def static(theta):
            lam = np.exp(np.clip(theta[0] + theta[1] * (sub["mid"] - 60.0), -50, 50))
            return steps_for(np.stack([lam, np.full_like(lam, mu)], axis=-1), sub["dt"], edges3)

        return nll, static

    theta2 = jnp.array([np.log(0.02), 0.04, 0.4])

    def forward_scan_grad():
        nll, _ = example2_nll(example2_data(3000))
        return jit_pair(jax.value_and_grad(nll), theta2)

    def hessian_column():
        nll, _ = example2_nll(example2_data(3000))

        def hvp(x, v):
            return jax.jvp(jax.grad(nll), (x,), (v,))[1]

        return jit_pair(hvp, theta2, jnp.array([1.0, 0.0, 0.0]))

    def fit_mle_example2():
        s = example2_data(500)

        def run():
            nll, static = example2_nll(s)  # new closures: compiles every time
            return fit_mle(nll, [np.log(0.03), 0.0, 0.0], static=static).x

        return run, run

    def simulate():
        def run():
            return example2_data(5000)

        return run, run

    return {
        "transition_batch": transition_batch,
        "propagate_rows": propagate_rows(1, 1_000_000),
        "propagate_rows_steps4": propagate_rows(4, 200_000),
        "forward_matrix_grad": forward_matrix_grad,
        "forward_scan_grad": forward_scan_grad,
        "hessian_column": hessian_column,
        "fit_mle_example2": fit_mle_example2,
        "simulate_exams": simulate,
    }


def run_all(repeats: int, only: list[str] | None) -> dict[str, dict]:
    """Time every workload in this process."""
    out: dict[str, dict] = {}
    for name, make in _workloads().items():
        if only and name not in only:
            continue
        try:
            first, again = make()
            t0 = time.perf_counter()
            first()
            compile_s = time.perf_counter() - t0
            reps = max(1, repeats // 3) if name in ("fit_mle_example2", "simulate_exams") else repeats
            times = []
            for _ in range(reps):
                t0 = time.perf_counter()
                again()
                times.append(time.perf_counter() - t0)
            out[name] = {"compile_s": compile_s, "steady_s": statistics.median(times), "repeats": reps}
        except Exception as exc:  # noqa: BLE001 - a workload the tree does not support
            out[name] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


# ---------------------------------------------------------------- compare
def _run_tree(src: Path, repeats: int, only: list[str] | None) -> dict[str, dict]:
    env = dict(os.environ, PYTHONPATH=str(src.resolve()))
    cmd = [sys.executable, __file__, "run", "--repeats", str(repeats), "--json", "-"]
    if only:
        cmd += ["--only", *only]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise SystemExit(f"benchmark failed for {src}:\n{proc.stderr}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _merge(rounds: list[dict[str, dict]]) -> dict[str, dict]:
    """Fastest round per workload (noise only ever adds time)."""
    merged: dict[str, dict] = {}
    for r in rounds:
        for name, v in r.items():
            if "error" in v:
                merged.setdefault(name, v)
                continue
            best = merged.get(name)
            if best is None or "error" in best:
                merged[name] = dict(v)
            else:
                best["steady_s"] = min(best["steady_s"], v["steady_s"])
                best["compile_s"] = min(best["compile_s"], v["compile_s"])
    return merged


def compare(base: dict[str, dict], head: dict[str, dict]) -> tuple[list[dict], bool]:
    rows, ok = [], True
    for name, h in head.items():
        b = base.get(name, {"error": "missing"})
        row = {"name": name}
        if "error" in h:
            row["status"] = f"error on head: {h['error']}"
            ok = False
        elif "error" in b:
            row.update(head_steady=h["steady_s"], head_compile=h["compile_s"], status="new")
        else:
            rs = h["steady_s"] / b["steady_s"]
            rc = h["compile_s"] / b["compile_s"]
            slow = rs > STEADY_RATIO and h["steady_s"] - b["steady_s"] > MIN_DIFF_S
            slow_c = rc > COMPILE_RATIO and h["compile_s"] - b["compile_s"] > MIN_COMPILE_DIFF_S
            status = "slower" if slow else ("slower compile" if slow_c else "ok")
            ok = ok and not (slow or slow_c)
            row.update(base_steady=b["steady_s"], head_steady=h["steady_s"], steady_ratio=rs,
                       base_compile=b["compile_s"], head_compile=h["compile_s"], compile_ratio=rc, status=status)
        rows.append(row)
    return rows, ok


def markdown(rows: list[dict], ok: bool) -> str:
    def ms(v):
        return "" if v is None else f"{1000 * v:,.1f}"

    def ratio(v):
        return "" if v is None else f"{v:.2f}"

    lines = [
        "### statract.calib speed (head vs base, same runner)",
        "",
        "| workload | base ms | head ms | ratio | base compile ms | head compile ms | ratio | status |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['name']} | {ms(r.get('base_steady'))} | {ms(r.get('head_steady'))} | {ratio(r.get('steady_ratio'))} "
            f"| {ms(r.get('base_compile'))} | {ms(r.get('head_compile'))} | {ratio(r.get('compile_ratio'))} "
            f"| {r['status']} |"
        )
    lines += [
        "",
        (
            f"Fails when steady time is over {STEADY_RATIO}x base (and {1000 * MIN_DIFF_S:.0f} ms slower), "
            f"or compile time over {COMPILE_RATIO}x base (and {MIN_COMPILE_DIFF_S} s slower). "
            "Fastest of the rounds, alternating base and head."
        ),
        "",
        "**Result: " + ("no slowdown" if ok else "slowdown found") + "**",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="time the workloads with the statract on PYTHONPATH / --src")
    r.add_argument("--src", type=Path)
    r.add_argument("--repeats", type=int, default=9)
    r.add_argument("--only", nargs="*")
    r.add_argument("--json", help="write JSON here ('-' for stdout)")
    c = sub.add_parser("compare", help="compare two source trees on this machine")
    c.add_argument("--base", type=Path, required=True)
    c.add_argument("--head", type=Path, required=True)
    c.add_argument("--rounds", type=int, default=3)
    c.add_argument("--repeats", type=int, default=9)
    c.add_argument("--only", nargs="*")
    c.add_argument("--json", type=Path, help="write the comparison as JSON")
    c.add_argument("--markdown", type=Path, help="append the table here (for example $GITHUB_STEP_SUMMARY)")
    args = ap.parse_args()

    if args.cmd == "run":
        if args.src is not None:
            sys.path.insert(0, str(args.src.resolve()))
        import statract

        res = run_all(args.repeats, args.only)
        res_json = json.dumps(res)
        if args.json == "-":
            print(res_json)
        else:
            print(f"statract from {Path(statract.__file__).parent}", file=sys.stderr)
            for name, v in res.items():
                if "error" in v:
                    print(f"{name:24s} error: {v['error']}")
                else:
                    print(f"{name:24s} steady {1000 * v['steady_s']:9.1f} ms   compile {1000 * v['compile_s']:9.1f} ms")
            if args.json:
                Path(args.json).write_text(res_json)
        return

    base_rounds, head_rounds = [], []
    for i in range(args.rounds):
        # Alternate the order so that warm-up effects do not favour one side.
        pair = [("base", args.base), ("head", args.head)]
        for label, src in pair if i % 2 == 0 else pair[::-1]:
            print(f"round {i + 1}/{args.rounds}: {label}", file=sys.stderr, flush=True)
            (base_rounds if label == "base" else head_rounds).append(_run_tree(src, args.repeats, args.only))
    rows, ok = compare(_merge(base_rounds), _merge(head_rounds))
    md = markdown(rows, ok)
    print(md)
    if args.markdown:
        with args.markdown.open("a") as f:
            f.write(md + "\n")
    if args.json:
        args.json.write_text(json.dumps({"ok": ok, "rows": rows}, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

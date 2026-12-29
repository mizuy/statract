"""Executor: run a checked analysis plan with statract and write the report.

The plan is the JSON that ``lake exe export`` prints. Lean has already checked
it against the declaration. This program does three things and nothing else:

1. maps each step of the plan to one statract call (``_CALLS``),
2. checks the data conditions that the contracts ask for,
3. writes the report: proved by Lean / checked on the data / for people to judge.

It does not choose methods, variables, or options. Those come from the plan.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

import statract
from statract import propensity_weights

FORMAT = "statcheck/0"


@dataclass
class Check:
    text: str
    status: str  # "ok", "warning", "stop"
    detail: str


def _propensity_weights(df: pl.DataFrame, step: dict, env: dict) -> Any:
    formula = f"{step['treatment']} ~ " + " + ".join(step["covariates"])
    return propensity_weights(df, formula, estimand=step["estimand"])


def _weighted_effect(df: pl.DataFrame, step: dict, env: dict) -> Any:
    weights = env[step["weights"]]
    kwargs = {"seed": 0} if step["vcov"] == "bootstrap" else {}
    return weights.effect(step["outcome"], measure=step["measure"], vcov=step["vcov"], **kwargs)


# One contract in Lean = one entry here.
_CALLS = {
    "propensity_weights": _propensity_weights,
    "weighted_effect": _weighted_effect,
}


def _check_condition(cond: dict, df: pl.DataFrame, env: dict, labels: dict[str, str]) -> Check:
    kind = cond["kind"]
    if kind == "unique_unit":
        dup = df.height - df[cond["unit"]].n_unique()
        if dup:
            return Check(cond["text"], "stop", f"重複 {dup} 行")
        return Check(cond["text"], "ok", f"{df.height} 行、重複なし")
    if kind == "balanced":
        bal = env["w"].balance().filter(pl.col("term").is_in(cond["covariates"]))
        worst = bal.sort(pl.col("diff_adjusted").abs(), descending=True).row(0, named=True)
        limit = cond["max_permille"] / 1000
        detail = f"最大は{labels.get(worst['term'], worst['term'])}の {abs(worst['diff_adjusted']):.2f}"
        return Check(cond["text"], "ok" if abs(worst["diff_adjusted"]) < limit else "warning", detail)
    if kind == "weights_bounded":
        top = float(env["w"].summary()["weight_max"].max())
        return Check(cond["text"], "ok" if top <= cond["max"] else "warning", f"最大は {top:.1f}")
    raise ValueError(f"unknown data condition: {kind}")


def _labels(study: dict) -> dict[str, str]:
    labels = {v["name"]: v["label"] for v in study["baseline"] + study["post_treatment"]}
    for key in ("unit", "treatment", "outcome"):
        labels[study[key]["name"]] = study[key]["label"]
    return labels


def run_analysis(analysis: dict, df: pl.DataFrame, labels: dict[str, str]) -> dict:
    env: dict[str, Any] = {}
    for step in analysis["steps"]:
        if step["call"] not in _CALLS:
            raise ValueError(f"no executor for call: {step['call']}")
        env[step["id"]] = _CALLS[step["call"]](df, step, env)
    checks = [_check_condition(c, df, env, labels) for c in analysis["data_conditions"]]
    stopped = [c for c in checks if c.status == "stop"]
    row = env["estimate"].row(0, named=True)
    return {
        "role": analysis["role"],
        "estimand": analysis["estimand"],
        "steps": analysis["steps"],
        "estimate": None if stopped else row["estimate"],
        "conf_low": None if stopped else row["conf_low"],
        "conf_high": None if stopped else row["conf_high"],
        "vcov": row["vcov"],
        "proved": analysis["proved"],
        "checks": [c.__dict__ for c in checks],
        "assumptions": [a["text"] for a in analysis["assumptions"]],
    }


def _names(items: list[dict]) -> str:
    return "、".join(v["label"] for v in items)


def declaration_table(study: dict) -> str:
    """The declaration as a fixed table. One field, one row; no free text is added."""
    labels = _labels(study)
    arrows = "; ".join(f"{labels[a]} → {labels[b]}" for a, b in study["dag"])
    rows = [
        ("研究の問い", study["question"]),
        ("対象集団", study["population"]),
        ("解析の単位", study["unit"]["label"]),
        ("比べる治療", f"{study['treatment']['label']}あり と なし"),
        ("アウトカム", study["outcome"]["label"]),
        ("知りたい効果", study["estimand"]["text"]),
        ("治療の前に決まる変数", _names(study["baseline"])),
        ("治療の後に決まる変数（調整しない）", _names(study["post_treatment"]) or "なし"),
        ("因果の図の矢印", arrows),
        ("主解析", study["primary"]["text"]),
    ]
    lines = ["| 項目 | 内容 |", "| --- | --- |"]
    lines += [f"| {k} | {v} |" for k, v in rows]
    return "\n".join(lines)


_STATUS = {"ok": "成立", "warning": "警告", "stop": "停止"}


def _effect_line(result: dict) -> str:
    if result["estimate"] is None:
        return "データ条件を満たさないため、結果は出しません。"
    scale = result["estimand"]["scale"]
    if scale == "difference":
        f = lambda x: f"{100 * x:.1f}".replace("-", "−")  # noqa: E731
        unit = " ポイント"
    else:
        f = lambda x: f"{x:.2f}".replace("-", "−")  # noqa: E731
        unit = ""
    return f"推定値 {f(result['estimate'])}{unit}（95% 信頼区間 {f(result['conf_low'])}–{f(result['conf_high'])}）"


def analysis_section(result: dict, study_proved: list[str]) -> str:
    title = "主解析" if result["role"] == "primary" else "感度解析"
    lines = [f"## {title}: {result['estimand']['effect']}、{result['vcov']}", "", _effect_line(result), ""]
    lines += ["| 条件 | 区分 | 状況 |", "| --- | --- | --- |"]
    proved = (study_proved if result["role"] == "primary" else []) + result["proved"]
    lines += [f"| {p} | 証明済み | 成立 |" for p in proved]
    lines += [f"| {c['text']} | データで確認 | {_STATUS[c['status']]}。{c['detail']} |" for c in result["checks"]]
    lines += [f"| {a} | 人が判断 | 確かめる方法なし |" for a in result["assumptions"]]
    return "\n".join(lines)


def render_report(plan: dict, results: list[dict], meta: dict) -> str:
    parts = [
        f"# 解析報告: {plan['study']['name']}",
        "",
        "## 宣言",
        "",
        declaration_table(plan["study"]),
        "",
    ]
    for result in results:
        parts += [analysis_section(result, plan["study_proved"]), ""]
    parts += [
        "## 実行の記録",
        "",
        f"- 手順（plan）のハッシュ: `{meta['plan_sha256'][:16]}`",
        f"- データ: {meta['rows']} 行、ハッシュ `{meta['data_sha256'][:16]}`",
        f"- statract {meta['statract']}",
        f"- 実行した解析: {len(results)} 個。すべてこの報告に載せています。",
        "",
    ]
    return "\n".join(parts)


def _data_hash(df: pl.DataFrame) -> str:
    return hashlib.sha256(df.hash_rows(seed=0).to_numpy().tobytes()).hexdigest()


def run(plan_text: str, df: pl.DataFrame) -> tuple[list[dict], str]:
    plan = json.loads(plan_text)
    if plan.get("format") != FORMAT:
        raise ValueError(f"plan format must be {FORMAT}")
    labels = _labels(plan["study"])
    missing = [name for name in labels if name not in df.columns]
    if missing:
        raise ValueError(f"data has no column for: {', '.join(missing)}")
    results = [run_analysis(a, df, labels) for a in plan["analyses"]]
    meta = {
        "plan_sha256": hashlib.sha256(plan_text.encode()).hexdigest(),
        "data_sha256": _data_hash(df),
        "rows": df.height,
        "statract": getattr(statract, "__version__", "0.1.0"),
    }
    return results, render_report(plan, results, meta)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("plan", type=Path, help="plan JSON from `lake exe export`")
    parser.add_argument("--data", type=Path, help="parquet or csv file")
    parser.add_argument("--demo", action="store_true", help="use the made-up bleeding data")
    parser.add_argument("--out", type=Path, default=Path("out"))
    args = parser.parse_args()
    if args.demo:
        from demo_data import simulate

        df = simulate()
    elif args.data is None:
        parser.error("give --data or --demo")
    elif args.data.suffix == ".parquet":
        df = pl.read_parquet(args.data)
    else:
        df = pl.read_csv(args.data)
    results, report = run(args.plan.read_text(encoding="utf-8"), df)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text(report, encoding="utf-8")
    (args.out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

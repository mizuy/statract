"""Forest plots for coefficient / OR / HR tables.

Accepts ``Fit.tidy`` / Cox / mixed-model ``tidy`` frames. Pass ``ratio=True``
for ``tidy(exponentiate=True)`` frames. Pure matplotlib — no R / rpy2.

Default layout joins a text table (term, estimate/CI, p) with the forest panel,
inspired by the column layout of ``forest.R`` / classic forest tables.

``style="color"`` (screen/docs default) uses the same JCO blue as Kaplan–Meier;
``style="bw"`` is a print-journal grayscale mode.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, TypeAlias

from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.font_manager import FontProperties
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator
import numpy as np
import polars as pl

_INTERCEPT_NAMES = frozenset(
    {
        "(Intercept)",
        "Intercept",
        "intercept",
        "(intercept)",
    }
)

ForestLayout = Literal["table", "points"]
ForestPlotStyle: TypeAlias = Literal["color", "bw"]

# Match plot_survival JCO blue so GLM/Cox figures sit next to KM on the same page.
_FOREST_COLOR = "#0073C2"
_FOREST_INK = "#111111"
_FOREST_MUTED = "#555555"
_ROW_MUTED = "#9a9a9a"  # reference intervals (ref_* columns)
REF_COLS = ("ref_estimate", "ref_conf_low", "ref_conf_high")
_REF_OFFSET = 0.2  # reference interval below the main one, in row units
_ROW_BAND_COLOR = "#f4f4f4"
_ROW_BAND_BW = "#efefef"
_FONTSIZE = 8.5
_HEADER_SIZE = 8.5
_AXIS_SIZE = 8.0
_ROW_IN = 0.22
_HEADER_IN = 0.24
_AXIS_IN = 0.36
_TITLE_IN = 0.28
_COL_PAD_IN = 0.05
_FOREST_PANEL_IN = 3.20
_P_COL_IN = 0.50
_EST_COL_IN = 1.22
_FOREST_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def _forest_rc() -> dict[str, Any]:
    """``_FOREST_RC`` plus the fonts already in ``font.family`` as fallbacks.

    Latin text uses the sans-serif list above. A font set before (such as the
    Japanese font from ``japanize-matplotlib``) stays in ``font.family``, so
    matplotlib falls back to it for glyphs DejaVu Sans lacks.
    """
    family = plt.rcParams["font.family"]
    if isinstance(family, str):
        family = [family]
    rest = [f for f in family if f != "sans-serif"]
    return {**_FOREST_RC, "font.family": ["sans-serif", *rest]}


def _pick_columns(
    frame: pl.DataFrame,
    *,
    term: str | None,
    estimate: str | None,
    conf_low: str | None,
    conf_high: str | None,
) -> tuple[str, str, str, str, bool]:
    """Resolve term / estimate / CI columns and whether values are ratios."""
    cols = set(frame.columns)
    term_col = term
    if term_col is None:
        for candidate in ("term", "variable", "name"):
            if candidate in cols:
                term_col = candidate
                break
    if term_col is None or term_col not in cols:
        raise ValueError("tidy frame needs a term column (term / variable / name)")

    if estimate is not None or conf_low is not None or conf_high is not None:
        est = estimate or "estimate"
        lo = conf_low or "conf_low"
        hi = conf_high or "conf_high"
        for name in (est, lo, hi):
            if name not in cols:
                raise ValueError(f"column {name!r} not in tidy frame")
        ratio = est in {"oddsratio", "hr", "or"} or lo == "conf.low" or hi == "conf.high"
        return term_col, est, lo, hi, ratio

    if {"oddsratio", "lo", "hi"} <= cols:
        return term_col, "oddsratio", "lo", "hi", True
    if {"estimate", "conf.low", "conf.high"} <= cols:
        return term_col, "estimate", "conf.low", "conf.high", True
    if {"estimate", "conf_low", "conf_high"} <= cols:
        return term_col, "estimate", "conf_low", "conf_high", False
    raise ValueError(
        "tidy frame needs estimate/CI columns "
        "(estimate/conf_* or oddsratio/lo/hi)"
    )


def _fixed_digits(value: float, digits: int) -> str:
    """``f"{value:.{digits}f}"`` without a negative zero (``-0.001`` → ``0.00``)."""
    text = f"{value:.{digits}f}"
    if text.startswith("-") and float(text) == 0.0:
        return text[1:]
    return text


def _format_estimate(est: float, lo: float, hi: float, *, digits: int = 2) -> str:
    if not np.isfinite(est):
        return "—"
    lo_s = _fixed_digits(lo, digits) if np.isfinite(lo) else "—"
    hi_s = _fixed_digits(hi, digits) if np.isfinite(hi) else "—"
    return f"{_fixed_digits(est, digits)} ({lo_s}–{hi_s})"


def _override_texts(frame: pl.DataFrame, texts: list[str], column: str = "estimate_text") -> list[str]:
    """Replace texts with the optional ``column`` (``estimate_text`` / ``p_text``) where it is set (e.g. "1 (reference)")."""
    if column not in frame.columns:
        return texts
    return [t if o is None else o for t, o in zip(texts, frame[column].to_list())]


def _format_pvalue(p: float | None) -> str:
    if p is None or not np.isfinite(p):
        return "—"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def _estimate_header(xlabel: str, *, is_ratio: bool) -> str:
    lower = xlabel.lower()
    if "hazard" in lower:
        return "HR (95% CI)"
    if "odds" in lower:
        return "OR (95% CI)"
    if is_ratio:
        return "Estimate (95% CI)"
    return "Estimate (95% CI)"


def _prepare_frame(
    tidy: pl.DataFrame,
    *,
    term: str | None,
    estimate: str | None,
    conf_low: str | None,
    conf_high: str | None,
    drop_intercept: bool,
    ratio: bool | None = None,
    extra_cols: Sequence[str] = (),
    panel: str | None = None,
) -> tuple[pl.DataFrame, bool]:
    term_col, est_col, lo_col, hi_col, is_ratio = _pick_columns(
        tidy,
        term=term,
        estimate=estimate,
        conf_low=conf_low,
        conf_high=conf_high,
    )
    if ratio is not None:
        is_ratio = ratio
    exprs = [
        pl.col(term_col).cast(pl.Utf8).alias("term"),
        pl.col(est_col).cast(pl.Float64).alias("estimate"),
        pl.col(lo_col).cast(pl.Float64).alias("conf_low"),
        pl.col(hi_col).cast(pl.Float64).alias("conf_high"),
    ]
    if "p_value" in tidy.columns:
        exprs.append(pl.col("p_value").cast(pl.Float64).alias("p_value"))
    elif "pvalue" in tidy.columns:
        exprs.append(pl.col("pvalue").cast(pl.Utf8).alias("pvalue"))
    for text_col in ("estimate_text", "p_text", "row_style"):
        if text_col in tidy.columns:
            exprs.append(pl.col(text_col).cast(pl.Utf8).alias(text_col))
    for ref_col in REF_COLS:
        if ref_col in tidy.columns:
            exprs.append(pl.col(ref_col).cast(pl.Float64).alias(ref_col))
    if panel is not None:
        if panel not in tidy.columns:
            raise ValueError(f"panel column {panel!r} not in tidy frame")
        if tidy[panel].null_count():
            raise ValueError(f"panel column {panel!r} has null values; give every row a panel name")
        exprs.append(pl.col(panel).cast(pl.Utf8).alias("_panel"))
    seen = {"term", "estimate", "conf_low", "conf_high", "p_value", "pvalue", "_panel", "estimate_text", "p_text", "row_style", *REF_COLS}
    for col in extra_cols:
        if col not in tidy.columns:
            raise ValueError(f"extra column {col!r} not in tidy frame")
        alias = col
        if alias in seen:
            continue
        exprs.append(pl.col(col).cast(pl.Utf8).alias(alias))
        seen.add(alias)
    frame = tidy.select(exprs)
    if drop_intercept:
        frame = frame.filter(~pl.col("term").is_in(list(_INTERCEPT_NAMES)))
    if frame.height == 0:
        raise ValueError("no terms left to plot after dropping intercept")
    return frame, is_ratio


def _looks_exponentiated(tidy: pl.DataFrame, frame: pl.DataFrame) -> bool:
    """True when ``statistic`` is ``log(estimate) / std_error``, not ``estimate / std_error``."""
    if not {"estimate", "std_error", "statistic"} <= set(tidy.columns):
        return False
    rows = tidy
    if "term" in tidy.columns:
        rows = tidy.filter(pl.col("term").cast(pl.Utf8).is_in(frame["term"].to_list()))
    est = np.asarray(rows["estimate"].to_list(), dtype=float)
    se = np.asarray(rows["std_error"].to_list(), dtype=float)
    stat = np.asarray(rows["statistic"].to_list(), dtype=float)
    if np.any(est <= 0):
        return False
    ok = np.isfinite(est) & np.isfinite(se) & (se > 0) & np.isfinite(stat)
    if not ok.any():
        return False
    est, se, stat = est[ok], se[ok], stat[ok]
    log_match = np.isclose(stat, np.log(est) / se, rtol=1e-6, atol=1e-8)
    raw_match = np.isclose(stat, est / se, rtol=1e-6, atol=1e-8)
    return bool(log_match.all() and not raw_match.all())


def _style_spec(style: ForestPlotStyle) -> dict[str, str]:
    if style == "bw":
        return {
            "marker": _FOREST_INK,
            "error": _FOREST_INK,
            "ref": _FOREST_INK,
            "ink": _FOREST_INK,
            "band": _ROW_BAND_BW,
        }
    return {
        "marker": _FOREST_COLOR,
        "error": _FOREST_COLOR,
        "ref": _FOREST_MUTED,
        "ink": _FOREST_INK,
        "band": _ROW_BAND_COLOR,
    }


def _auto_xlim(
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    ref: float,
    use_log: bool,
) -> tuple[float, float]:
    finite_lo = lo[np.isfinite(lo)]
    finite_hi = hi[np.isfinite(hi)]
    x0 = float(np.min(finite_lo)) if finite_lo.size else ref
    x1 = float(np.max(finite_hi)) if finite_hi.size else ref
    x0 = min(x0, ref)
    x1 = max(x1, ref)
    if use_log:
        x0 = max(x0, 1e-8)
        if x1 <= 0:
            x1 = max(ref, 1.0)
        log0, log1 = np.log(x0), np.log(x1)
        pad = max((log1 - log0) * 0.04, 0.05)
        return float(np.exp(log0 - pad)), float(np.exp(log1 + pad))
    span = x1 - x0
    pad = max(span * 0.05, 0.04 * max(abs(x0), abs(x1), 1.0))
    return x0 - pad, x1 + pad


def _ratio_ticks(x0: float, x1: float) -> list[float]:
    candidates: list[float] = []
    for exp in range(-4, 6):
        for mult in (1.0, 2.0, 5.0):
            candidates.append(mult * 10.0**exp)
    candidates.extend([0.25, 4.0, 25.0, 40.0])
    ticks = [t for t in candidates if x0 * 0.98 <= t <= x1 * 1.02]
    if x0 < 1.0 < x1 and 1.0 not in ticks:
        ticks.append(1.0)
    ticks = sorted({float(t) for t in ticks})
    if len(ticks) > 7:
        preferred = {0.01, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 5.0, 10.0, 20.0, 50.0, 100.0}
        ticks = [t for t in ticks if t in preferred or abs(np.log10(t) % 1.0) < 1e-9]
    if len(ticks) > 7:
        # Wide ranges (e.g. 0.03-10000): powers of ten only, so labels do not overlap.
        ticks = [t for t in ticks if abs(np.log10(t) % 1.0) < 1e-9 or abs(np.log10(t) % 1.0 - 1.0) < 1e-9]
    if len(ticks) < 3:
        # Narrow ranges (e.g. per-unit HRs 0.93–1.0): fall back to linear "nice" steps.
        fine = MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(x0, x1)
        ticks = sorted({round(float(t), 6) for t in fine if t > 0 and x0 <= t <= x1} | set(ticks))
    if not ticks:
        ticks = [x0, 1.0, x1] if x0 < 1.0 < x1 else [x0, x1]
    return ticks


def _format_ratio_tick(value: float, _pos: float) -> str:
    if value <= 0:
        return ""
    if abs(value - round(value)) < 1e-9 and abs(value) >= 1:
        return str(int(round(value)))
    text = f"{value:g}"
    return text


def _text_in(text: str, *, fontsize: float, weight: str = "normal") -> float:
    """Text width in inches, measured with the current rc fonts (wide glyphs and CJK included)."""
    return max(_text_width_pt(text, fontsize, weight, tuple(plt.rcParams["font.sans-serif"])) / 72.0, 0.12)


@lru_cache(maxsize=4096)
def _text_width_pt(text: str, fontsize: float, weight: str, _family: tuple[str, ...]) -> float:
    # A 72-dpi Agg renderer reports widths in points; _family keys the cache on the active fonts.
    renderer = RendererAgg(1, 1, 72)
    prop = FontProperties(size=fontsize, weight=weight)
    width, _, _ = renderer.get_text_width_height_descent(text, prop, ismath=False)
    return float(width)


def _table_column_inches(
    labels: list[str],
    est_texts: list[str],
    p_texts: list[str],
    est_header: str,
) -> tuple[float, float, float]:
    term_in = max(
        _text_in("Term", fontsize=_HEADER_SIZE, weight="bold"),
        *(_text_in(s, fontsize=_FONTSIZE) for s in labels),
    )
    est_in = max(
        _EST_COL_IN,
        _text_in(est_header, fontsize=_HEADER_SIZE, weight="bold"),
        *(_text_in(s, fontsize=_FONTSIZE) for s in est_texts),
    )
    p_in = max(
        _P_COL_IN,
        _text_in("P", fontsize=_HEADER_SIZE, weight="bold"),
        *(_text_in(s, fontsize=_FONTSIZE) for s in p_texts),
    )
    return min(2.20, term_in + 0.08), est_in + 0.04, max(0.50, p_in)


def _table_ylim(n: int, header_y: float | None) -> tuple[float, float]:
    if header_y is None:
        return -0.42, n - 0.50
    return -0.42, header_y + 0.18


def _row_bands(
    ax: Any,
    y: np.ndarray,
    *,
    color: str,
    header_y: float | None,
    heights: np.ndarray | None = None,
    bands: np.ndarray | None = None,
) -> None:
    ax.set_ylim(*_table_ylim(len(y), header_y))
    for i, yi in enumerate(y):
        half = 0.5 if heights is None else float(heights[i]) / 2.0
        if (i % 2 == 0) if bands is None else bool(bands[i]):
            ax.axhspan(yi - half, yi + half, color=color, zorder=0, linewidth=0)


def _row_layout(styles: list[str | None]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Row centers, heights, band mask and bold mask from ``row_style`` values.

    ``"heading"`` rows are bold and restart the alternating bands (so every group is banded alike);
    ``"spacer"`` rows are half height, unbanded and empty. Other rows are normal.
    """
    heights = np.array([0.5 if s == "spacer" else 1.0 for s in styles])
    below = np.concatenate([np.cumsum(heights[::-1])[::-1][1:], [0.0]])
    y = below + heights / 2.0 - 0.5
    bands = np.zeros(len(styles), dtype=bool)
    k = 0
    for i, s in enumerate(styles):
        if s == "heading":
            k = 0
        if s != "spacer":
            bands[i] = k % 2 == 0
            k += 1
    bold = np.array([s == "heading" for s in styles])
    return y, heights, bands, bold


def _draw_table(
    ax_tab: Any,
    y: np.ndarray,
    *,
    header_y: float,
    columns: list[tuple[float, str, str, Any]],
    colors: dict[str, str],
    heights: np.ndarray | None = None,
    bands: np.ndarray | None = None,
    bold: np.ndarray | None = None,
) -> None:
    """Text columns (term / extra / estimate / P) with header row and separator line."""
    ax_tab.set_xlim(0.0, 1.0)
    ax_tab.set_facecolor("white")
    ax_tab.axis("off")
    _row_bands(ax_tab, y, color=colors["band"], header_y=header_y, heights=heights, bands=bands)
    sep_y = float(np.max(y) + (0.5 if heights is None else float(heights[int(np.argmax(y))]) / 2.0))
    ax_tab.plot([0.0, 1.0], [sep_y, sep_y], color=colors["ink"], lw=0.7, clip_on=False, zorder=2)
    for hx, ha, header, getter in columns:
        ax_tab.text(
            hx,
            header_y,
            header,
            va="center",
            ha=ha,
            fontsize=_HEADER_SIZE,
            fontweight="bold",
            color=colors["ink"],
            clip_on=False,
        )
        for i in range(len(y)):
            ax_tab.text(
                hx,
                y[i],
                getter(i),
                va="center",
                ha=ha,
                fontsize=_FONTSIZE,
                fontweight="bold" if bold is not None and bold[i] and hx == 0.0 else "normal",
                color=colors["ink"],
                clip_on=False,
            )


def _table_texts(
    frame: pl.DataFrame,
    *,
    estimate_digits: int,
    extra_cols: Sequence[str],
) -> tuple[list[str], list[str], dict[str, list[str]]]:
    est = frame["estimate"].to_list()
    lo = frame["conf_low"].to_list()
    hi = frame["conf_high"].to_list()
    est_texts = _override_texts(frame, [
        _format_estimate(float(est[i]), float(lo[i]), float(hi[i]), digits=estimate_digits)
        for i in range(frame.height)
    ])
    if "p_value" in frame.columns:
        p_texts = [_format_pvalue(None if v is None else float(v)) for v in frame["p_value"].to_list()]
    elif "pvalue" in frame.columns:
        p_texts = ["—" if v is None or str(v).strip() == "" else str(v) for v in frame["pvalue"].to_list()]
    else:
        p_texts = [_format_pvalue(None)] * frame.height
    p_texts = _override_texts(frame, p_texts, "p_text")
    extra = {col: ["" if v is None else str(v) for v in frame[col].to_list()] for col in extra_cols}
    return est_texts, p_texts, extra


def _plot_forest_panels(
    frame: pl.DataFrame,
    *,
    is_ratio: bool,
    use_log: bool,
    ref: float,
    xlim: tuple[float, float] | None,
    xlabel: str,
    title: str | None,
    figsize: tuple[float, float] | None,
    colors: dict[str, str],
    estimate_digits: int,
    extra_cols: Sequence[str],
    estimate_header: str | None = None,
) -> Any:
    """One figure, one table + forest row per panel. Columns are shared; each panel has its own x-axis."""
    panels = list(dict.fromkeys(frame["_panel"].to_list()))
    # Rows of one panel need not be contiguous in the input; group them (stable) so texts and points line up.
    order = {name: i for i, name in enumerate(panels)}
    frame = (
        frame.with_columns(pl.col("_panel").replace_strict(order, return_dtype=pl.Int64).alias("_panel_order"))
        .sort("_panel_order", maintain_order=True)
        .drop("_panel_order")
    )
    est_header = estimate_header or _estimate_header(xlabel, is_ratio=is_ratio)
    est_texts, p_texts, extra = _table_texts(frame, estimate_digits=estimate_digits, extra_cols=extra_cols)
    labels = frame["term"].to_list()
    term_in, est_in, p_in = _table_column_inches(labels + panels, est_texts, p_texts, est_header)
    # Panel names sit in the bold header row of the term column.
    term_in = max(term_in, *(_text_in(p, fontsize=_HEADER_SIZE, weight="bold") + 0.08 for p in panels))
    extra_widths = {
        col: max(
            0.35,
            _text_in(col, fontsize=_HEADER_SIZE, weight="bold"),
            *(_text_in(s, fontsize=_FONTSIZE) for s in texts),
        )
        for col, texts in extra.items()
    }
    extra_in = sum(w + _COL_PAD_IN for w in extra_widths.values())
    table_in = term_in + _COL_PAD_IN + extra_in + est_in + _COL_PAD_IN + p_in
    sizes = [frame.filter(pl.col("_panel") == p).height for p in panels]
    styles_all = frame["row_style"].to_list() if "row_style" in frame.columns else [None] * frame.height
    units: list[float] = []
    start = 0
    for n in sizes:
        units.append(float(_row_layout(styles_all[start : start + n])[1].sum()))
        start += n
    heights = [_ROW_IN * u + _HEADER_IN for u in units]
    gap_in = _AXIS_IN + 0.12  # tick labels and x label of the panel above
    if figsize is None:
        figsize = (
            table_in + _FOREST_PANEL_IN + 0.28,
            sum(heights) + gap_in * len(panels) + (_TITLE_IN if title else 0.02),
        )
    fig = plt.figure(figsize=figsize, facecolor="white")
    fig.patch.set_facecolor("white")
    top = 1.0 - ((_TITLE_IN / float(figsize[1])) if title else 0.01)
    gs = fig.add_gridspec(
        len(panels),
        2,
        width_ratios=[table_in, _FOREST_PANEL_IN],
        height_ratios=heights,
        wspace=0.04,
        hspace=gap_in / (sum(heights) / len(panels)),
        left=0.02,
        right=0.985,
        top=top,
        bottom=gap_in / float(figsize[1]),
    )
    offset = 0
    for k, (name, n) in enumerate(zip(panels, sizes, strict=True)):
        rows = slice(offset, offset + n)
        offset += n
        sub = frame.filter(pl.col("_panel") == name)
        est = np.asarray(sub["estimate"].to_list(), dtype=float)
        lo = np.asarray(sub["conf_low"].to_list(), dtype=float)
        hi = np.asarray(sub["conf_high"].to_list(), dtype=float)
        y, row_h, bands, bold = _row_layout(styles_all[rows])
        ref_rows = (
            tuple(np.asarray(sub[c].to_list(), dtype=float) for c in REF_COLS)
            if all(c in sub.columns for c in REF_COLS)
            else None
        )
        header_y = float(y[0] + row_h[0] / 2.0) + 0.28
        sub_labels, sub_est, sub_p = labels[rows], est_texts[rows], p_texts[rows]
        cursor = term_in + _COL_PAD_IN
        columns: list[tuple[float, str, str, Any]] = [(0.0, "left", name, lambda i, t=sub_labels: t[i])]
        for col, width in extra_widths.items():
            texts = extra[col][rows]
            columns.append((cursor / table_in, "left", col, lambda i, t=texts: t[i]))
            cursor += width + _COL_PAD_IN
        columns.append(((cursor + est_in / 2.0) / table_in, "center", est_header, lambda i, t=sub_est: t[i]))
        columns.append((1.0, "right", "P", lambda i, t=sub_p: t[i]))
        ax_tab = fig.add_subplot(gs[k, 0])
        ax_forest = fig.add_subplot(gs[k, 1], sharey=ax_tab)
        _draw_table(ax_tab, y, header_y=header_y, columns=columns, colors=colors, heights=row_h, bands=bands, bold=bold)
        _draw_forest_panel(
            ax_forest,
            est,
            lo,
            hi,
            y,
            labels=None,
            ref=ref,
            use_log=use_log,
            xlim=xlim if xlim is not None else _auto_xlim(lo, hi, ref=ref, use_log=use_log),
            xlabel=xlabel,
            colors=colors,
            header_y=header_y,
            heights=row_h,
            bands=bands,
            ref_rows=ref_rows,
        )
    if title:
        fig.text(0.5, 0.995, title, ha="center", va="top", fontsize=10, color=colors["ink"])
    return fig


def plot_forest(
    tidy: pl.DataFrame,
    path: Path | str | None = None,
    *,
    term: str | None = None,
    estimate: str | None = None,
    conf_low: str | None = None,
    conf_high: str | None = None,
    ratio: bool | None = None,
    null_value: float | None = None,
    drop_intercept: bool = True,
    log_scale: bool | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    xlim: tuple[float, float] | None = None,
    figsize: tuple[float, float] | None = None,
    layout: ForestLayout = "table",
    style: ForestPlotStyle = "color",
    estimate_digits: int = 2,
    extra_cols: Sequence[str] = (),
    dpi: int = 180,
    also_pdf: bool = False,
    panel: str | None = None,
    estimate_header: str | None = None,
) -> Path | Any:
    """Draw a publication-ready forest plot from a tidy coefficient table.

    This is the canonical statistical forest (GLM OR / Cox HR / OLS). Gallery
    figures use ``layout="table"``; print journals use ``style="bw"``.

    Default ``layout="table"`` joins term / estimate (CI) / p-value text columns
    with the forest panel (table + forest as one figure). Use ``layout="points"``
    for a points-only panel (y-tick labels only). ``style="color"`` is the
    screen/docs default; ``style="bw"`` is grayscale for print journals.

    Args:
        tidy: Coefficient table, typically ``fit.tidy()`` or
            ``fit.tidy(exponentiate=True)`` with ``ratio=True``. Also accepts
            OR summary tables with ``oddsratio`` / ``lo`` / ``hi``, and
            prepared HR tables with ``name`` / ``estimate`` / ``conf.low`` /
            ``conf.high``.
        path: If set, save a PNG and return that path; otherwise return the
            matplotlib ``Figure``.
        term: Label column. Auto-detects ``term``, ``variable``, or ``name``.
        estimate: Point-estimate column. Auto-detects ``oddsratio`` or
            ``estimate`` when omitted.
        conf_low: Lower CI column. Auto-detects ``lo``, ``conf.low``, or
            ``conf_low`` when omitted.
        conf_high: Upper CI column. Auto-detects ``hi``, ``conf.high``, or
            ``conf_high`` when omitted.
        ratio: Whether the estimates are ratios (odds, rate, or hazard
            ratios), as from ``tidy(exponentiate=True)``. Sets the defaults of
            ``null_value``, ``log_scale``, and ``xlabel``. When omitted it is
            inferred from the column names: ``oddsratio`` / ``lo`` / ``hi``
            and ``conf.low`` / ``conf.high`` are ratios, ``conf_low`` /
            ``conf_high`` are not. Because ``tidy(exponentiate=True)`` keeps
            the ``conf_low`` / ``conf_high`` names, pass ``ratio=True`` for
            it. If ``ratio``, ``log_scale``, and ``null_value`` are all
            omitted and ``statistic`` equals ``log(estimate) / std_error``,
            a warning says ``ratio=True`` is probably missing.
        null_value: Vertical reference. Defaults to 1 for ratios, 0 otherwise.
        drop_intercept: Drop intercept rows when recognized.
        log_scale: Log x-axis for ratio estimates (default when ratio columns
            are used).
        title: Optional plot title.
        xlabel: Optional x-axis label.
        xlim: Optional x-axis limits.
        figsize: Figure size; height scales with the number of terms when omitted.
        layout: ``"table"`` (default) or ``"points"``.
        style: ``"color"`` (screen/docs default) or ``"bw"`` (grayscale print).
        estimate_digits: Digits for the estimate (CI) text column.
        extra_cols: Optional extra tidy columns drawn as text in the table
            (for example ``n`` / ``event``).
        dpi: PNG resolution when ``path`` is set.
        also_pdf: Also write ``path`` with a ``.pdf`` suffix. The return value
            is still the PNG path.
        panel: Optional column that splits rows into stacked panels (in order of
            first appearance). Each panel gets its own x-axis (``xlim`` applies to
            all panels when given, otherwise each is fitted to its own rows); the
            table columns are aligned across panels and the panel name replaces the
            "Term" header. Requires ``layout="table"``. A null panel name
            raises ``ValueError``.
        estimate_header: Header of the estimate column (default
            ``"HR (95% CI)"`` / ``"OR (95% CI)"`` / ``"Estimate (95% CI)"``
            from ``xlabel``).

    Optional columns of ``tidy`` with a special meaning (all may be omitted):

    - ``estimate_text``: replaces the estimate (CI) text where non-null, e.g.
      ``"1 (reference)"`` or ``""`` (pair ``""`` with a NaN estimate for a row
      without a marker, such as a P-for-trend row).
    - ``p_text``: replaces the P text where non-null (``""`` blanks it).
    - ``row_style`` (panel layout only): ``"heading"`` (bold term; the
      alternating bands restart, so grouped rows are banded alike) or
      ``"spacer"`` (half-height empty row); other values are normal rows.
    - ``ref_estimate`` / ``ref_conf_low`` / ``ref_conf_high`` (panel layout
      only): a grey reference interval drawn just below the row's own
      interval, without text (e.g. an unadjusted estimate beside an adjusted
      one). NaN means none.

    Returns:
        ``Path`` when ``path`` is given, otherwise a matplotlib ``Figure``.
    """
    if tidy.height == 0:
        raise ValueError("tidy frame is empty")
    if layout not in {"table", "points"}:
        raise ValueError("layout must be 'table' or 'points'")
    if style not in {"color", "bw"}:
        raise ValueError('style must be "color" or "bw"')

    if panel is not None and layout != "table":
        raise ValueError('panel requires layout="table"')
    panel_only = [c for c in ("row_style", *REF_COLS) if c in tidy.columns]
    if panel_only and panel is None:
        raise ValueError(f"columns {panel_only} need panel (panel layout only)")
    extra_cols = tuple(extra_cols)
    frame, is_ratio = _prepare_frame(
        tidy,
        term=term,
        estimate=estimate,
        conf_low=conf_low,
        conf_high=conf_high,
        drop_intercept=drop_intercept,
        ratio=ratio,
        extra_cols=extra_cols,
        panel=panel,
    )

    labels = frame["term"].to_list()
    est = np.asarray(frame["estimate"].to_list(), dtype=float)
    lo = np.asarray(frame["conf_low"].to_list(), dtype=float)
    hi = np.asarray(frame["conf_high"].to_list(), dtype=float)
    unset = ratio is None and log_scale is None and null_value is None
    if unset and not is_ratio and _looks_exponentiated(tidy, frame):
        warnings.warn(
            "estimates look like tidy(exponentiate=True) ratios "
            "(statistic = log(estimate) / std_error); pass ratio=True for a log "
            "axis with the reference line at 1, or ratio=False to silence this",
            UserWarning,
            stacklevel=2,
        )
    if "p_value" in frame.columns:
        pvals = frame["p_value"].to_list()
        p_as_text = False
    elif "pvalue" in frame.columns:
        pvals = frame["pvalue"].to_list()
        p_as_text = True
    else:
        pvals = [None] * len(labels)
        p_as_text = False
    y = np.arange(len(labels))[::-1]

    use_log = is_ratio if log_scale is None else log_scale
    ref = (1.0 if is_ratio else 0.0) if null_value is None else float(null_value)
    if xlabel is None:
        xlabel = "Odds / hazard ratio" if is_ratio else "Coefficient"

    n = len(labels)
    colors = _style_spec(style)
    header_y = (n - 0.22) if layout == "table" else None
    resolved_xlim = xlim if xlim is not None else _auto_xlim(lo, hi, ref=ref, use_log=use_log)

    with plt.rc_context(_forest_rc()):
        if panel is not None:
            fig = _plot_forest_panels(
                frame,
                is_ratio=is_ratio,
                use_log=use_log,
                ref=ref,
                xlim=xlim,
                xlabel=xlabel,
                title=title,
                figsize=figsize,
                colors=colors,
                estimate_digits=estimate_digits,
                extra_cols=extra_cols,
                estimate_header=estimate_header,
            )
        elif layout == "points":
            if figsize is None:
                figsize = (6.4, max(1.4, _ROW_IN * n + _AXIS_IN + 0.35))
            fig, ax = plt.subplots(figsize=figsize, facecolor="white")
            fig.patch.set_facecolor("white")
            _draw_forest_panel(
                ax,
                est,
                lo,
                hi,
                y,
                labels,
                ref=ref,
                use_log=use_log,
                xlim=resolved_xlim,
                xlabel=xlabel,
                colors=colors,
                header_y=None,
            )
            if title:
                ax.set_title(title, fontsize=10, color=colors["ink"], pad=4)
            fig.tight_layout(pad=0.25)
        else:
            est_header = estimate_header or _estimate_header(xlabel, is_ratio=is_ratio)
            est_texts = _override_texts(frame, [
                _format_estimate(float(est[i]), float(lo[i]), float(hi[i]), digits=estimate_digits)
                for i in range(n)
            ])
            if p_as_text:
                p_texts = [
                    "—" if pvals[i] is None or str(pvals[i]).strip() == "" else str(pvals[i])
                    for i in range(n)
                ]
            else:
                p_texts = [
                    _format_pvalue(None if pvals[i] is None else float(pvals[i])) for i in range(n)
                ]
            p_texts = _override_texts(frame, p_texts, "p_text")
            extra_blocks: list[tuple[str, list[str], float]] = []
            for col in extra_cols:
                texts = ["" if v is None else str(v) for v in frame[col].to_list()]
                width = max(
                    0.35,
                    _text_in(col, fontsize=_HEADER_SIZE, weight="bold"),
                    *(_text_in(s, fontsize=_FONTSIZE) for s in texts),
                )
                extra_blocks.append((col, texts, width))
            extra_in = sum(w + _COL_PAD_IN for _, _, w in extra_blocks)
            term_in, est_in, p_in = _table_column_inches(labels, est_texts, p_texts, est_header)
            table_in = term_in + _COL_PAD_IN + extra_in + est_in + _COL_PAD_IN + p_in
            if figsize is None:
                extra = _TITLE_IN if title else 0.02
                figsize = (
                    table_in + _FOREST_PANEL_IN + 0.28,
                    max(0.95, _ROW_IN * n + _HEADER_IN + _AXIS_IN + extra),
                )
            fig = plt.figure(figsize=figsize, facecolor="white")
            fig.patch.set_facecolor("white")
            fig_h = float(figsize[1])
            top = 1.0 - ((_TITLE_IN / fig_h) if title else 0.02)
            bottom = min(0.18, _AXIS_IN / fig_h)
            gs = fig.add_gridspec(
                1,
                2,
                width_ratios=[table_in, _FOREST_PANEL_IN],
                wspace=0.04,
                left=0.02,
                right=0.985,
                top=max(0.78, top - 0.01),
                bottom=max(0.10, bottom),
            )
            ax_tab = fig.add_subplot(gs[0, 0])
            ax_forest = fig.add_subplot(gs[0, 1], sharey=ax_tab)
            cursor = term_in + _COL_PAD_IN
            columns: list[tuple[float, str, str, Any]] = [
                (0.0, "left", "Term", lambda i: labels[i]),
            ]
            for header, texts, width in extra_blocks:
                columns.append((cursor / table_in, "left", header, lambda i, t=texts: t[i]))
                cursor += width + _COL_PAD_IN
            columns.append(((cursor + est_in / 2.0) / table_in, "center", est_header, lambda i: est_texts[i]))
            columns.append((1.0, "right", "P", lambda i: p_texts[i]))
            _draw_table(ax_tab, y, header_y=header_y, columns=columns, colors=colors)
            _draw_forest_panel(
                ax_forest,
                est,
                lo,
                hi,
                y,
                labels=None,
                ref=ref,
                use_log=use_log,
                xlim=resolved_xlim,
                xlabel=xlabel,
                colors=colors,
                header_y=header_y,
            )
            if title:
                fig.text(
                    0.5,
                    0.995,
                    title,
                    ha="center",
                    va="top",
                    fontsize=10,
                    color=colors["ink"],
                )

        if path is None:
            return fig
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        save_kw = dict(
            dpi=dpi,
            facecolor="white",
            edgecolor="none",
            bbox_inches="tight",
            pad_inches=0.04,
        )
        fig.savefig(out, **save_kw)
        if also_pdf:
            fig.savefig(out.with_suffix(".pdf"), format="pdf", **save_kw)
        plt.close(fig)
        return out


def _draw_forest_panel(
    ax: Any,
    est: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    y: np.ndarray,
    labels: list[str] | None,
    *,
    ref: float,
    use_log: bool,
    xlim: tuple[float, float],
    xlabel: str,
    colors: dict[str, str],
    header_y: float | None,
    heights: np.ndarray | None = None,
    bands: np.ndarray | None = None,
    ref_rows: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> None:
    ax.set_facecolor("white")
    _row_bands(ax, y, color=colors["band"], header_y=header_y, heights=heights, bands=bands)
    x0, x1 = xlim
    if use_log:
        ax.set_xscale("log")
    ax.set_xlim(x0, x1)

    ax.axvline(ref, color=colors["ref"], linestyle="--", linewidth=0.9, zorder=1)
    if header_y is not None:
        sep_y = float(np.max(y) + 0.5)
        ax.plot([x0, x1], [sep_y, sep_y], color=colors["ink"], lw=0.7, zorder=1)

    for i, yi in enumerate(y):
        has_ref = ref_rows is not None and np.isfinite(ref_rows[0][i])
        _draw_interval(
            ax,
            float(est[i]),
            float(lo[i]),
            float(hi[i]),
            float(yi) + (_REF_OFFSET / 2.0 if has_ref else 0.0),
            xlim=(x0, x1),
            color=colors["error"],
            marker_color=colors["marker"],
        )
        if has_ref:
            _draw_interval(
                ax,
                float(ref_rows[0][i]),
                float(ref_rows[1][i]),
                float(ref_rows[2][i]),
                float(yi) - _REF_OFFSET,
                xlim=(x0, x1),
                color=_ROW_MUTED,
                marker_color=_ROW_MUTED,
            )

    ax.set_yticks(y)
    if labels is None:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
    else:
        ax.set_yticklabels(labels, fontsize=_FONTSIZE, color=colors["ink"])
        ax.tick_params(axis="y", length=0, pad=4)
    ax.set_xlabel(xlabel, fontsize=_FONTSIZE, color=colors["ink"], labelpad=2)
    ax.tick_params(axis="x", colors=colors["ink"], labelsize=_AXIS_SIZE, length=3.0, width=0.7, pad=1.5)
    if use_log:
        ticks = _ratio_ticks(x0, x1)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(_format_ratio_tick))
        ax.xaxis.set_minor_locator(FixedLocator([]))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(colors["ink"])
    ax.spines["bottom"].set_linewidth(0.7)
    ax.set_ylim(*_table_ylim(len(y), header_y))


def _draw_interval(
    ax: Any,
    est: float,
    lo: float,
    hi: float,
    y: float,
    *,
    xlim: tuple[float, float],
    color: str,
    marker_color: str,
) -> None:
    x0, x1 = xlim
    if not np.isfinite(est):
        return
    lo_v = lo if np.isfinite(lo) else est
    hi_v = hi if np.isfinite(hi) else est
    left_clip = lo_v < x0
    right_clip = hi_v > x1
    a = min(max(lo_v, x0), x1)
    b = max(min(hi_v, x1), x0)
    ax.plot([a, b], [y, y], color=color, linewidth=1.2, solid_capstyle="butt", zorder=2, clip_on=False)
    if left_clip:
        ax.plot(x0, y, marker="<", color=color, markersize=5.0, zorder=3, clip_on=False)
    if right_clip:
        ax.plot(x1, y, marker=">", color=color, markersize=5.0, zorder=3, clip_on=False)
    mx = min(max(est, x0), x1)
    ax.plot(
        mx,
        y,
        marker="s",
        color=marker_color,
        markersize=5.2,
        markeredgewidth=0.0,
        zorder=4,
        clip_on=False,
    )

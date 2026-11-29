"""Plot Stage 1 unified-reader learning, representation, and gate evidence.

Input is a run root with ``ipe/`` and ``no_ipe/`` subdirectories. Each
variant contains ``learning_curves.json`` and ``fit.json``; the primary
``gate.json`` is read from the root or ``ipe/``. The command writes three
PNG figures and ``stage1_plot_summary.json``. Null values and zero
denominators remain gaps or explicit ``unavailable`` labels.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


VARIANTS = ("ipe", "no_ipe")
VARIANT_LABEL = {"ipe": "IPE", "no_ipe": "No IPE"}
VARIANT_COLOR = {"ipe": "#1b6ca8", "no_ipe": "#b14d2c"}
TASKS = ("full", "cued")
CUES = (0, 1)
CUE_LABEL = {0: "blind", 1: "cued"}
TASK_LABEL = {"full": "Full leg", "cued": "Local scan"}
CELL_COLOR = {
    ("full", 0): "#1b6ca8", ("full", 1): "#5aa5d6",
    ("cued", 0): "#b14d2c", ("cued", 1): "#e69b6c",
}
RISK_CEILING = .20
COVERAGE_FLOOR = .25


def finite(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def integer(value: Any) -> int | None:
    value = finite(value)
    return None if value is None else int(value)


def fraction(value: Any) -> float | None:
    value = finite(value)
    if value is None:
        return None
    if 1. < abs(value) <= 100.:
        value /= 100.
    return value


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read valid JSON from {path}: {exc}") from exc


@dataclass
class Variant:
    name: str
    directory: Path
    curves_path: Path | None
    fit_path: Path | None
    curves: list[dict[str, Any]]
    fit: dict[str, Any]
    selected_epoch: int | None
    selection_source: str
    warnings: list[str]

    @property
    def label(self) -> str:
        return VARIANT_LABEL[self.name]

    @property
    def epochs(self) -> list[int]:
        return [integer(row.get("epoch")) if integer(row.get("epoch")) is not None else i
                for i, row in enumerate(self.curves)]

    def selected_row(self) -> dict[str, Any] | None:
        if not self.curves:
            return None
        if self.selected_epoch is None:
            return self.curves[-1]
        return min(self.curves, key=lambda row: abs((integer(row.get("epoch")) or 0) - self.selected_epoch))


def load_variant(root: Path, name: str) -> Variant:
    directory = root / name
    curves_path = directory / "learning_curves.json"
    fit_path = directory / "fit.json"
    warnings: list[str] = []
    curves: list[dict[str, Any]] = []
    fit: dict[str, Any] = {}
    if curves_path.exists():
        raw = read_json(curves_path)
        curves = [dict(row) for row in raw] if isinstance(raw, list) and all(isinstance(row, Mapping) for row in raw) else []
        if not curves:
            warnings.append("learning_curves.json is empty or not a list")
    else:
        curves_path = None
        warnings.append("learning_curves.json is missing")
    if fit_path.exists():
        raw = read_json(fit_path)
        fit = dict(raw) if isinstance(raw, Mapping) else {}
    else:
        fit_path = None
        warnings.append("fit.json is missing; selected epoch is inferred")
    epochs = [integer(row.get("epoch")) if integer(row.get("epoch")) is not None else i
              for i, row in enumerate(curves)]
    selected = integer(fit.get("best_epoch"))
    source = "fit.best_epoch"
    if selected not in epochs:
        selection = fit.get("checkpoint_selection")
        selected = integer(selection.get("winner_epoch")) if isinstance(selection, Mapping) else None
        source = "fit.checkpoint_selection.winner_epoch"
    if selected not in epochs:
        nonzero = [value for value in epochs if value != 0]
        selected = nonzero[-1] if nonzero else (epochs[-1] if epochs else None)
        source = "last available epoch"
    return Variant(name, directory, curves_path, fit_path, curves, fit, selected, source, warnings)


def epoch(row: Mapping[str, Any], index: int) -> int:
    value = integer(row.get("epoch"))
    return index if value is None else value


def train_value(row: Mapping[str, Any]) -> float | None:
    train = row.get("train")
    return finite(train.get("total")) if isinstance(train, Mapping) else None


def task_report(row: Mapping[str, Any], task: str) -> Mapping[str, Any] | None:
    tune = row.get("tune")
    if not isinstance(tune, Mapping) or not isinstance(tune.get(task), Mapping):
        return None
    return tune[task]


def cell_report(row: Mapping[str, Any], task: str, cue: int) -> Mapping[str, Any] | None:
    report = task_report(row, task)
    if not report or not isinstance(report.get("endpoint_metrics"), Mapping):
        return None
    value = report["endpoint_metrics"].get(f"{task}:{cue}")
    return value if isinstance(value, Mapping) else None


def cell_metric(cell: Mapping[str, Any] | None, key: str) -> float | None:
    if not cell:
        return None
    value: Any = cell
    for part in key.split("."):
        if not isinstance(value, Mapping):
            return None
        value = value.get(part)
    return finite(value)


def gain(row: Mapping[str, Any], task: str, cue: int) -> tuple[float | None, int | None]:
    cell = cell_report(row, task, cue)
    count = cell_metric(cell, "review_endpoint.active_vs_repeat.rows")
    return cell_metric(cell, "review_gain_active_vs_repeat"), integer(count or cell_metric(cell, "assigned_cases"))


def pair(row: Mapping[str, Any], task: str, cue: int, metric: str) -> tuple[float | None, int | None]:
    cell = cell_report(row, task, cue)
    return fraction(cell_metric(cell, metric)), integer(cell_metric(cell, "assigned_cases"))


def nll(row: Mapping[str, Any]) -> float | None:
    values = [finite(task_report(row, task).get("nll")) for task in TASKS if task_report(row, task)]
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def latent(row: Mapping[str, Any], key: str) -> float | None:
    values = row.get("latent")
    return finite(values.get(key)) if isinstance(values, Mapping) else None


def series(variant: Variant, fn) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray([epoch(row, i) for i, row in enumerate(variant.curves)], dtype=float)
    y = [fn(row) for row in variant.curves]
    return x, np.asarray([np.nan if value is None else value for value in y], dtype=float)


def selected_count(variant: Variant, values: list[int | None]) -> int | None:
    if not values:
        return None
    if variant.selected_epoch in variant.epochs:
        return values[variant.epochs.index(variant.selected_epoch)]
    return values[-1]


def value_text(value: float | None, digits: int = 3) -> str:
    return "—" if value is None or not math.isfinite(value) else f"{value:.{digits}f}"


def setup_axis(ax, title: str, ylabel: str, *, proportion: bool = False) -> None:
    ax.set_title(title, loc="left", fontsize=11, fontweight="semibold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#d7dde3", linewidth=.7)
    ax.axvline(0, color="#8b949e", linewidth=.8, linestyle=(0, (2, 2)), alpha=.65)
    if proportion:
        ax.set_ylim(-.05, 1.05)


def no_data(ax, text: str = "unavailable (missing or zero denominator)") -> None:
    ax.text(.5, .5, text, transform=ax.transAxes, ha="center", va="center",
            color="#667085", fontsize=9, style="italic")


def selected_marker(ax, variant: Variant, x: np.ndarray, y: np.ndarray, *, count: int | None = None,
                    digits: int = 3, offset: tuple[float, float] = (5, 7)) -> None:
    if variant.selected_epoch is None:
        return
    indexes = np.flatnonzero((x == variant.selected_epoch) & np.isfinite(y))
    if not len(indexes):
        return
    i = indexes[-1]
    ax.scatter([x[i]], [y[i]], s=44, marker="D", color=VARIANT_COLOR[variant.name],
               edgecolor="white", linewidth=.7, zorder=5)
    label = f"e{int(x[i])}  {value_text(float(y[i]), digits)}"
    if count is not None:
        label += f"\nn={count:,}"
    ax.annotate(label, (x[i], y[i]), xytext=offset, textcoords="offset points", fontsize=7.4,
                bbox=dict(boxstyle="round,pad=.20", fc="white", ec="#c9d1d9", alpha=.88))


def variant_legend(ax) -> None:
    ax.legend(handles=[Line2D([0], [0], color=VARIANT_COLOR[name], marker="o", linewidth=1.8,
                              markersize=4.5, label=VARIANT_LABEL[name]) for name in VARIANTS],
              frameon=False, fontsize=8, loc="best")


def plot_learning(variants: Mapping[str, Variant], out: Path) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.2), constrained_layout=True)
    axes = axes.ravel()
    for ax, title, ylabel, fn in (
        (axes[0], "Training objective", "Weighted loss", train_value),
        (axes[1], "Tune negative log-likelihood", "NLL (nats)", nll),
    ):
        setup_axis(ax, title, ylabel)
        plotted = False
        for name in VARIANTS:
            variant = variants[name]
            x, y = series(variant, fn)
            if np.isfinite(y).any():
                plotted = True
                ax.plot(x, y, color=VARIANT_COLOR[name], marker="o", markersize=3.5,
                        linewidth=1.8, label=variant.label)
                selected_marker(ax, variant, x, y)
        if plotted:
            variant_legend(ax)
        else:
            no_data(ax)
    axes[0].annotate("epoch 0 = initialized", xy=(0, 0), xycoords=("data", "axes fraction"),
                     xytext=(5, -12), textcoords="offset points", fontsize=7.5, color="#69717a")

    for ax, task in zip((axes[2], axes[3]), TASKS):
        setup_axis(ax, f"Fixed-address gain · {TASK_LABEL[task]}", "Active − repeat (fraction)")
        plotted = False
        for name in VARIANTS:
            variant = variants[name]
            for cue in CUES:
                x, y = series(variant, lambda row, task=task, cue=cue: gain(row, task, cue)[0])
                if not np.isfinite(y).any():
                    continue
                plotted = True
                counts = [gain(row, task, cue)[1] for row in variant.curves]
                ax.plot(x, y, color=CELL_COLOR[(task, cue)], linestyle="-" if name == "ipe" else "--",
                        marker="o" if name == "ipe" else "s", markersize=3.2, linewidth=1.5,
                        label=f"{VARIANT_LABEL[name]} · {CUE_LABEL[cue]}")
                selected_marker(ax, variant, x, y, count=selected_count(variant, counts),
                                offset=(5, 7 + (8 if cue else 0) + (15 if name == "no_ipe" else 0)))
        ax.axhline(0, color="#89929b", linewidth=.8)
        if plotted:
            handles = [Line2D([0], [0], color=CELL_COLOR[(task, cue)],
                              linestyle="-" if name == "ipe" else "--",
                              marker="o" if name == "ipe" else "s", markersize=4,
                              linewidth=1.5, label=f"{VARIANT_LABEL[name]} · {CUE_LABEL[cue]}")
                       for name in VARIANTS for cue in CUES]
            ax.legend(handles=handles, frameon=False, fontsize=7.5, ncol=2, loc="best")
        else:
            no_data(ax)

    ax = axes[4]
    setup_axis(ax, "Candidate pairs before threshold", "Fraction of requests", proportion=True)
    plotted = False
    for name in VARIANTS:
        variant = variants[name]
        for metric, linestyle, label in (("pair_coverage", "-", "pair found"),
                                          ("pair_accuracy", "--", "pair verified")):
            def fn(row, metric=metric):
                values = [pair(row, task, cue, metric)[0] for task in TASKS for cue in CUES]
                values = [value for value in values if value is not None]
                return float(np.mean(values)) if values else None

            x, y = series(variant, fn)
            if not np.isfinite(y).any():
                continue
            plotted = True
            counts = [sum(pair(row, task, cue, metric)[1] or 0 for task in TASKS for cue in CUES) or None
                      for row in variant.curves]
            ax.plot(x, y, color=VARIANT_COLOR[name], linestyle=linestyle, marker="o", markersize=3.2,
                    linewidth=1.5, label=f"{VARIANT_LABEL[name]} · {label}")
            selected_marker(ax, variant, x, y, count=selected_count(variant, counts), digits=2,
                            offset=(5, 7 if metric == "pair_coverage" else -22))
    if plotted:
        ax.legend(frameon=False, fontsize=7.7, loc="best")
        ax.text(.02, .03, "Macro across task × cue cells · n = assigned cases", transform=ax.transAxes,
                fontsize=7.5, color="#69717a")
    else:
        no_data(ax)

    ax = axes[5]
    ax.axis("off")
    ax.set_title("Selected checkpoints", loc="left", fontsize=11, fontweight="semibold")
    lines = ["Epoch 0 is retained as the initialization diagnostic.",
             "Gaps indicate JSON null or a zero denominator.", ""]
    for name in VARIANTS:
        variant = variants[name]
        row = variant.selected_row() or {}
        available = sum(gain(row, task, cue)[0] is not None for task in TASKS for cue in CUES)
        selected = "—" if variant.selected_epoch is None else str(variant.selected_epoch)
        lines.extend([f"{variant.label}: selected epoch {selected} ({variant.selection_source})",
                      f"  epochs={len(variant.curves)} · NLL={value_text(nll(row))} · fixed gains={available}/4 cells"])
        if variant.warnings:
            lines.append(f"  note: {variant.warnings[0]}")
        lines.append("")
    ax.text(.02, .96, "\n".join(lines), transform=ax.transAxes, va="top", ha="left", fontsize=9,
            linespacing=1.45, color="#31373d",
            bbox=dict(boxstyle="round,pad=.6", fc="#f7f9fb", ec="#d7dde3"))
    fig.suptitle("Stage 1 reader learning and fixed-address evidence", fontsize=14, fontweight="semibold")
    path = out / "stage1_learning_curves.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_representation(variants: Mapping[str, Variant], out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), constrained_layout=True)
    for ax, key, title, ylabel, limits in (
        (axes[0], "graph_geodesic_spearman", "Graph Spearman", "Spearman ρ", (-1.05, 1.05)),
        (axes[1], "spatial_near_branch_margin", "Near-branch margin", "Embedding-distance margin", None),
    ):
        setup_axis(ax, title, ylabel)
        plotted = False
        for name in VARIANTS:
            variant = variants[name]
            x, y = series(variant, lambda row, key=key: latent(row, key))
            if np.isfinite(y).any():
                plotted = True
                ax.plot(x, y, color=VARIANT_COLOR[name], marker="o", markersize=3.7,
                        linewidth=1.8, label=variant.label)
                selected_marker(ax, variant, x, y)
        if limits:
            ax.set_ylim(*limits)
        if plotted:
            variant_legend(ax)
        else:
            no_data(ax)
    counts = [integer((variant.selected_row() or {}).get("latent", {}).get("connected_geodesic_pairs"))
              for variant in variants.values()]
    count_text = next((f"n = {count:,} connected geodesic pairs" for count in counts if count is not None),
                      "n = unavailable")
    axes[0].text(.02, .03, count_text, transform=axes[0].transAxes, fontsize=7.5, color="#69717a")
    fig.suptitle("Stage 1 representation diagnostics", fontsize=14, fontweight="semibold")
    path = out / "stage1_representation_curves.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def risk_rows(gate: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not gate or not isinstance(gate.get("results"), Mapping):
        return []
    rows = []
    # All four cells have primary reader-risk requirements.
    for cell in (f"{task}:{cue}" for task in TASKS for cue in CUES):
        result = gate["results"].get(cell)
        if not isinstance(result, Mapping) or not isinstance(result.get("risk"), Mapping):
            continue
        for role, role_result in result["risk"].items():
            delivery = role_result.get("delivery") if isinstance(role_result, Mapping) else None
            if not isinstance(delivery, Mapping):
                continue
            rows.append({"cell": cell, "role": str(role), "risk": fraction(delivery.get("risk")),
                         "upper": fraction(delivery.get("parent_cluster_upper95")),
                         "coverage": fraction(delivery.get("coverage")),
                         "accepted": integer(delivery.get("accepted")),
                         "requested": integer(delivery.get("requested"))})
    return rows


def stress_rows(gate: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not gate or not isinstance(gate.get("independent_material_ipe"), Mapping):
        return []
    rows = []
    source = gate["independent_material_ipe"]
    for cell in (f"{task}:{cue}" for task in TASKS for cue in CUES):
        conditions = source.get(cell)
        if not isinstance(conditions, Mapping):
            continue
        for condition in ("held_deformation", "held_deformation_with_structural_drop"):
            report = conditions.get(condition)
            if not isinstance(report, Mapping) or not isinstance(report.get("paired"), Mapping):
                continue
            paired = report["paired"]
            ci = paired.get("paired_parent_ci95")
            ci = tuple(finite(value) for value in ci) if isinstance(ci, list) and len(ci) >= 2 else None
            ci = ci if ci and all(value is not None for value in ci) else None
            rows.append({"cell": cell, "condition": condition, "delta": finite(paired.get("delta")),
                         "ci": ci, "rows": integer(paired.get("rows")),
                         "cases": integer(report.get("cases")), "passed": report.get("passed"),
                         "required": report.get("required_for_release", cell != "cued:1")})
    return rows


def gate_status(gate: Mapping[str, Any] | None) -> tuple[str, str]:
    if gate is None:
        return "UNAVAILABLE", "primary gate.json not found (partial Stage 1 run)"
    if isinstance(gate.get("passed"), bool):
        mode = str(gate.get("gate_mode", "primary")).capitalize()
        return ("PASS" if gate["passed"] else "FAIL"), f"{mode} reader gate"
    return "UNAVAILABLE", "gate.json has no boolean passed field"


def cell_label(cell: str) -> str:
    task, cue = cell.split(":")
    return f"{TASK_LABEL[task]} · {CUE_LABEL[int(cue)]}"


def plot_gate(gate: Mapping[str, Any] | None, out: Path) -> Path:
    fig = plt.figure(figsize=(14.2, 8.8))
    grid = fig.add_gridspec(2, 2, height_ratios=(1., 1.25), left=.25, right=.985,
                            top=.82, bottom=.10, hspace=.34, wspace=.22)
    risk_ax, coverage_ax = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    stress_ax = fig.add_subplot(grid[1, :])
    status, note = gate_status(gate)
    color = {"PASS": "#18794e", "FAIL": "#b42318", "UNAVAILABLE": "#667085"}[status]
    fig.text(.5, .975, f"Stage 1 gate and IPE stress summary · {status}",
             ha="center", va="top", fontsize=14, fontweight="semibold", color=color)
    fig.text(.5, .935, note, ha="center", va="top", fontsize=8.5, color="#69717a")
    rows = risk_rows(gate)
    risk_ceiling = fraction((gate or {}).get("risk_ceiling"))
    coverage_floor = fraction((gate or {}).get("coverage_floor"))
    risk_ceiling = RISK_CEILING if risk_ceiling is None else risk_ceiling
    coverage_floor = COVERAGE_FLOOR if coverage_floor is None else coverage_floor
    labels = [cell_label(row["cell"]).replace(" · ", "\n") + f" · {row['role']}" for row in rows]
    x = np.arange(len(rows))
    for ax, key, title, ylabel in ((risk_ax, "upper", "Delivery risk upper bound", "Parent-cluster upper 95%"),
                                   (coverage_ax, "coverage", "Selective delivery coverage", "Coverage")):
        setup_axis(ax, title, ylabel, proportion=True)
        ax.set_xticks(x, labels, fontsize=7.2)
        plotted = False
        for index, row in enumerate(rows):
            value = row[key]
            if value is None:
                continue
            plotted = True
            within_limit = value >= coverage_floor if key == "coverage" else value <= risk_ceiling
            bar_color = "#3b8c67" if within_limit else "#c65347"
            ax.bar(index, value, color=bar_color, edgecolor="white", linewidth=.6, width=.72)
            count = f"\n{row['accepted'] if row['accepted'] is not None else '—'}/{row['requested'] if row['requested'] is not None else '—'}"
            ax.text(index, min(value + .025, 1.02), f"{value:.2f}{count}", ha="center", va="bottom", fontsize=7)
        if not plotted:
            no_data(ax, "unavailable (missing gate or zero denominator)")
    risk_ax.axhline(risk_ceiling, color="#b42318", linestyle=(0, (3, 2)), linewidth=1.,
                    label=f"Ceiling {risk_ceiling:.0%}")
    coverage_ax.axhline(coverage_floor, color="#b42318", linestyle=(0, (3, 2)), linewidth=1.,
                        label=f"Floor {coverage_floor:.0%}")
    risk_ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    coverage_ax.legend(frameon=False, fontsize=7.5, loc="lower right")

    stress = stress_rows(gate)
    setup_axis(stress_ax, "Independent IPE stress effect", "")
    stress_ax.set_xlabel("Accuracy difference (percentage points)")
    stress_ax.axvline(0, color="#89929b", linewidth=.9)
    stress_labels = [
        f"{cell_label(row['cell'])} · "
        + ("deformed + branch drop" if row["condition"].endswith("drop") else "deformed")
        + (" [diagnostic]" if row["required"] is False else "")
        for row in stress
    ]
    y = np.arange(len(stress))
    stress_ax.set_yticks(y, stress_labels, fontsize=8)
    plotted = False
    for index, row in enumerate(stress):
        if row["delta"] is None:
            continue
        plotted = True
        delta = 100. * row["delta"]
        marker_color = ("#667085" if row["required"] is False else
                        "#18794e" if row["passed"] is True else "#b42318")
        if row["ci"]:
            low, high = (100. * row["ci"][0], 100. * row["ci"][1])
            stress_ax.errorbar(delta, index, xerr=[[delta - low], [high - delta]], fmt="o",
                               color=marker_color, ecolor=marker_color, elinewidth=1.5,
                               capsize=3.5, markersize=5, zorder=4)
        else:
            stress_ax.plot(delta, index, "o", color=marker_color, markersize=5, zorder=4)
        count = f"  n={row['rows']:,}" if row["rows"] is not None else ""
        stress_ax.annotate(f"{delta:+.2f} pp{count}", (delta, index), xytext=(6, 5),
                           textcoords="offset points", va="bottom", fontsize=7.5)
    if not plotted:
        no_data(stress_ax, "unavailable (missing gate or stress deltas)")
    stress_ax.set_ylim(-.8, max(len(stress) - .2, .8))
    stress_ax.invert_yaxis()
    stress_ax.grid(axis="x", color="#d7dde3", linewidth=.7)
    fig.text(.25, .025, "Whiskers show parent-bootstrap 95% intervals. Gaps mark unavailable estimates.",
             fontsize=7.5, color="#69717a")
    path = out / "stage1_gate_summary.png"
    # Keep the explicit status title in the raster bounds; constrained layout
    # plus tight bounding boxes can otherwise crop a figure-level title.
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)
    return path


def json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    return value


def make_summary(variants: Mapping[str, Variant], gate: Mapping[str, Any] | None,
                 outputs: list[Path]) -> dict[str, Any]:
    result: dict[str, Any] = {"outputs": [str(path) for path in outputs], "variants": {}, "gate": None}
    for name, variant in variants.items():
        row = variant.selected_row() or {}
        result["variants"][name] = {
            "learning_curves": str(variant.curves_path) if variant.curves_path else None,
            "fit": str(variant.fit_path) if variant.fit_path else None,
            "epochs": variant.epochs, "selected_epoch": variant.selected_epoch,
            "selection_source": variant.selection_source, "warnings": variant.warnings,
            "selected": {
                "nll": nll(row),
                "fixed_address_active_vs_repeat": {
                    f"{task}:{cue}": {"delta": gain(row, task, cue)[0], "rows": gain(row, task, cue)[1]}
                    for task in TASKS for cue in CUES},
                "true_pair": {
                    f"{task}:{cue}": {"coverage": pair(row, task, cue, "pair_coverage")[0],
                                      "accuracy": pair(row, task, cue, "pair_accuracy")[0],
                                      "cases": pair(row, task, cue, "pair_coverage")[1]}
                    for task in TASKS for cue in CUES},
                "graph_spearman": latent(row, "graph_geodesic_spearman"),
                "near_branch_margin": latent(row, "spatial_near_branch_margin"),
            },
        }
    if gate is not None:
        status, note = gate_status(gate)
        result["gate"] = {"status": status, "note": note, "risk_rows": risk_rows(gate), "stress_rows": stress_rows(gate)}
    return json_safe(result)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--gate", type=Path, help="Override primary gate.json")
    parser.add_argument("--out", type=Path, help="Output directory (default: RUN_ROOT/stage1_plots)")
    args = parser.parse_args(argv)
    root = args.run_root.expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"run root does not exist or is not a directory: {root}")
    out = (args.out or root / "stage1_plots").expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    variants = {name: load_variant(root, name) for name in VARIANTS}
    if not any(variant.curves for variant in variants.values()):
        raise SystemExit("No ipe/learning_curves.json or no_ipe/learning_curves.json found")
    gate_path = args.gate.expanduser() if args.gate else root / "gate.json"
    if args.gate is None and not gate_path.exists() and (root / "ipe" / "gate.json").exists():
        gate_path = root / "ipe" / "gate.json"
    gate = None
    if gate_path.exists():
        raw = read_json(gate_path)
        gate = dict(raw) if isinstance(raw, Mapping) else None
    outputs = [plot_learning(variants, out), plot_representation(variants, out), plot_gate(gate, out)]
    summary_path = out / "stage1_plot_summary.json"
    summary_path.write_text(json.dumps(make_summary(variants, gate, outputs), indent=2) + "\n")
    print(f"Stage 1 plots written to {out}")
    for path in outputs + [summary_path]:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

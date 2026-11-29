"""Plot fixed-probe embeddings and decoded motion from actual checkpoint evidence."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

BASE = Path(__file__).resolve().parents[1]
ROLE_NAMES = ("target", "queried side", "rival", "clutter", "merged echo")


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


@dataclass(frozen=True)
class Panel:
    title: str
    ids: np.ndarray
    value: np.ndarray
    data: dict


def reader_panels(paths):
    panels = []
    for path in paths:
        data = read_npz(path)
        case = np.asarray(data["case_id"]).astype(np.int64)
        address = np.asarray(data["address"]).astype(np.int64)
        task = (np.asarray(data["task"]) == "cued").astype(np.int64)
        cue = np.asarray(data["cue"], dtype=np.int64)
        identities = np.column_stack((case, address, task, cue)).astype(np.int64)
        if len(np.unique(identities, axis=0)) != len(identities):
            raise ValueError(f"Reader checkpoint repeats a case/address identity: {path}")
        panels.append(Panel(f"Reader epoch {int(data['epoch'])}", identities, data["embedding"], data))
    return panels


def policy_panels(paths, policy):
    panels = []
    for path in paths:
        data = read_npz(path)
        selected = np.flatnonzero(data["policy"] == policy)
        names = list(dict.fromkeys(data["checkpoint"][selected].tolist()))
        for name in names:
            indexes = selected[data["checkpoint"][selected] == name]
            # Hash/provenance scalars and action names are panel-wide metadata.
            subset = {key: (value[indexes] if value.ndim and len(value) == len(data["latent"]) else value)
                      for key, value in data.items()}
            identities = np.asarray(subset["state_id"])
            if len(np.unique(identities)) != len(identities):
                raise ValueError(f"Policy checkpoint repeats a probe state identity: {name}")
            panels.append(Panel(f"{policy} {name}", identities, subset["latent"], subset))
    return panels


def groups(panel, kind):
    data = panel.data
    if kind == "reader":
        labels = np.asarray(data["label"], dtype=np.int64)
        if ((labels < 0) | (labels >= len(ROLE_NAMES))).any():
            raise ValueError("Fixed Reader probes must use a valid observed echo role")
        return np.asarray(ROLE_NAMES)[labels]
    return np.char.add(np.char.add(data["task"].astype(str), " / "), data["arm"].astype(str))


def color_data(panel, kind, color):
    """Return per-probe color values without changing the stored embedding."""
    if color == "task-arm":
        return groups(panel, kind), False, False
    if kind != "student":
        raise ValueError("Action, entropy and bone-shadow colors are student-only panels")
    if color == "action":
        from .policy_env import ACTIONS

        actions = np.asarray(panel.data["action"], dtype=np.int64).ravel()
        if len(actions) != len(panel.ids) or ((actions < 0) | (actions >= len(ACTIONS))).any():
            raise ValueError("Student panels must store one legal menu index per fixed probe")
        categories = {"window": "alternate window", "tilt": "alternate window", "trace": "trace",
                      "revisit": "revisit", "advance": "advance", "repeat": "repeat",
                      "compress": "compression", "commit": "commit"}
        names = np.asarray([categories[action.name.split("_", 1)[0]] for action in ACTIONS])
        return names[actions], False, False
    if color == "entropy":
        entropy = np.asarray(panel.data["entropy"], dtype=float).ravel()
        if len(entropy) != len(panel.ids) or not np.isfinite(entropy).all():
            raise ValueError("Student panels must store finite belief entropy for every probe")
        return entropy, True, False
    if color == "bone-shadow":
        if "bone_shadow" not in panel.data:
            return np.full(len(panel.ids), "unavailable (old archive)", dtype="U32"), False, True
        shadow = np.asarray(panel.data["bone_shadow"], dtype=float).ravel()
        if len(shadow) != len(panel.ids):
            raise ValueError("Student bone-shadow metadata must align with fixed probe IDs")
        labels = np.full(len(shadow), "unavailable (old archive)", dtype="U32")
        available = np.isfinite(shadow)
        labels[available & (shadow > .5)] = "bone shadow"
        labels[available & (shadow <= .5)] = "no bone shadow"
        return labels, False, bool((~available).any())
    raise ValueError(f"Unsupported embedding color: {color}")


def project(training, evaluation, args):
    from sklearn.manifold import TSNE

    if len(training) < 2 or len(training) != len(evaluation):
        raise ValueError("Supply the same two or more checkpoints for fitting and evaluation")
    first, held = training[0], evaluation[0]
    if len(first.ids) < 6 or not len(held.ids):
        raise ValueError("Supply at least six fixed training probes and nonempty held probes")
    if any(a.title != b.title for a, b in zip(training, evaluation)):
        raise ValueError("Training and evaluation must use the same ordered checkpoints")
    for fit, view in zip(training, evaluation):
        if (not np.array_equal(fit.ids, first.ids) or not np.array_equal(view.ids, held.ids)
                or fit.value.ndim != 2 or view.value.ndim != 2 or fit.value.shape[1] != view.value.shape[1]
                or len(fit.value) != len(fit.ids) or len(view.value) != len(view.ids)
                or not np.isfinite(fit.value).all() or not np.isfinite(view.value).all()):
            raise ValueError("Checkpoint panels must preserve fixed probe IDs, row order, and finite values")
        fit_hash, view_hash = fit.data.get("weights_sha256"), view.data.get("weights_sha256")
        if fit_hash is not None and view_hash is not None and str(fit_hash) != str(view_hash):
            raise ValueError("Training and evaluation panels use different weights")
    first_ids = np.asarray(first.ids).reshape(len(first.ids), -1)
    held_ids = np.asarray(held.ids).reshape(len(held.ids), -1)
    if {tuple(x) for x in first_ids}.intersection(tuple(x) for x in held_ids):
        raise ValueError("Projection fitting and evaluation must use separate probes")
    def parents(data):
        result = data.get("parent_seed", data.get("parent"))
        return None if result is None else set(np.asarray(result).ravel().tolist())
    first_parents, held_parents = parents(first.data), parents(held.data)
    if first_parents is not None and held_parents is not None and first_parents & held_parents:
        raise ValueError("Projection fitting and evaluation must use separate anatomy parents")
    stride_rng = np.random.default_rng(args.seed)
    chosen = np.sort(stride_rng.choice(len(first.ids), min(args.max_fit, len(first.ids)), replace=False))
    # Keep the fixed train/eval identities and fit each checkpoint's held
    # transform, but use the last supplied checkpoint as the shared landmark
    # frame.  This makes the final released representation the visual anchor.
    anchor = training[-1]
    reference = anchor.value[chosen] - anchor.value[chosen].mean(axis=0)
    aligned_fit, aligned_view = [], []
    for fit, view in zip(training, evaluation):
        start = fit.value[chosen]
        mean = start.mean(axis=0)
        centered = start - mean
        rotation, _ = orthogonal_procrustes(centered, reference)
        aligned_fit.append(centered @ rotation)
        aligned_view.append((view.value - mean) @ rotation)
    landmarks = np.concatenate(aligned_fit)
    perplexity = min(30., max(2., (len(landmarks) - 1.) / 4.))
    projected = TSNE(n_components=2, init="pca", random_state=args.seed, perplexity=perplexity,
                     learning_rate="auto", n_jobs=1).fit_transform(landmarks)
    # sklearn t-SNE has no transform method. Held probes use an explicit
    # inverse-distance interpolation on the fixed aligned training landmarks.
    tree = cKDTree(landmarks)
    locations = []
    for value in aligned_view:
        distance, neighbors = tree.query(value, k=min(8, len(landmarks)))
        weights = 1. / np.square(np.maximum(distance, 1.e-8))
        weights /= weights.sum(axis=1, keepdims=True)
        locations.append((weights[..., None] * projected[neighbors]).sum(axis=1))
    return locations, first_parents, held_parents, chosen


def pair_geodesics(panel):
    index = np.asarray(panel.data["pair_index"], dtype=np.int64)
    measured = np.asarray(panel.data["pair_geodesic_mm"], dtype=float).ravel()
    if not index.size:
        return np.empty((0, 2), dtype=np.int64), measured
    if index.ndim != 2 or (index.shape != (len(measured), 2) and index.T.shape != (len(measured), 2)):
        raise ValueError("Reader pair indices must align with graph distances")
    if index.shape != (len(measured), 2):
        index = index.T
    use = np.isfinite(measured) & (measured > 0.) & ((index >= 0) & (index < len(panel.ids))).all(axis=1)
    return index[use], measured[use]


def geodesic_metrics(panel):
    index, truth = pair_geodesics(panel)
    embedding = np.linalg.norm(panel.value[index[:, 0]] - panel.value[index[:, 1]], axis=1)
    rho = None
    if len(truth) > 2 and np.ptp(truth) > 0 and np.ptp(embedding) > 0:
        rho = float(spearmanr(embedding, truth).statistic)
    return {"geodesic_pairs": len(truth), "embedding_geodesic_spearman": rho}


def plot_embeddings(args):
    import matplotlib.pyplot as plt

    load = reader_panels if args.kind == "reader" else lambda paths: policy_panels(paths, args.policy)
    training, evaluation = load(args.fit), load(args.eval)
    locations, fit_parents, test_parents, chosen = project(training, evaluation, args)
    color = getattr(args, "color", "task-arm")
    panel_colors = [color_data(panel, args.kind, color) for panel in evaluation]
    continuous = any(item[1] for item in panel_colors)
    missing_bone_shadow = any(item[2] for item in panel_colors)
    if continuous:
        finite = np.concatenate([values[np.isfinite(values)] for values, _, _ in panel_colors])
        if not len(finite):
            raise ValueError("Entropy coloring requires finite vascular belief entropy")
        color_limits = float(finite.min()), float(finite.max())
        if color_limits[0] == color_limits[1]:
            color_limits = color_limits[0], color_limits[1] + 1.e-6
    else:
        categories = np.unique(np.concatenate([values for values, _, _ in panel_colors]))
        palette = plt.cm.tab20(np.linspace(0., 1., max(1, len(categories))))
        palettes = dict(zip(categories.tolist(), palette))
    figure, axes = plt.subplots(1, len(locations), figsize=(5.0 * len(locations), 5.1),
                               sharex=True, sharey=True, squeeze=False, layout="constrained")
    report = []
    colorbar = None
    for index, (panel, coords, axis, panel_color) in enumerate(zip(evaluation, locations, axes[0], panel_colors)):
        labels, _, _ = panel_color
        metrics = {"checkpoint": panel.title, "probe_count": len(coords)}
        for field in ("task", "cue", "has_cue", "case_stress", "chart_supported"):
            if field in panel.data:
                values, counts = np.unique(panel.data[field], return_counts=True)
                metrics[field] = {str(value): int(count) for value, count in zip(values, counts)}
        if args.kind == "reader":
            pairs, distances = pair_geodesics(panel)
            # Nearby verified connections only, with a fixed deterministic subset.
            if len(distances):
                for a, b in pairs[np.argsort(distances)[: min(120, len(distances))]]:
                    axis.plot(*coords[[a, b]].T, color="#748299", alpha=.14, linewidth=.7, zorder=1)
            metrics.update(geodesic_metrics(panel))
            if index and "prediction_label" in panel.data and "prediction_label" in evaluation[0].data:
                previous = evaluation[0].data["prediction_label"] == panel.data["label"]
                current = panel.data["prediction_label"] == panel.data["label"]
                changes = np.flatnonzero(previous != current)
                metrics.update(repaired=int((~previous & current).sum()), regressed=int((previous & ~current).sum()))
                for row in changes[:100]:
                    axis.annotate("", xy=coords[row], xytext=locations[0][row],
                                  arrowprops=dict(arrowstyle="->", alpha=.35, linewidth=.8,
                                                  color="#27956b" if current[row] else "#c65347"))
        if continuous:
            values = labels
            colorbar = axis.scatter(*coords.T, c=values, cmap="viridis", vmin=color_limits[0],
                                    vmax=color_limits[1], s=14, alpha=.78, linewidths=0, zorder=2)
            metrics["belief_entropy_nats"] = dict(min=float(np.nanmin(values)), max=float(np.nanmax(values)),
                                                   mean=float(np.nanmean(values)))
        else:
            for group, group_color in palettes.items():
                mask = labels == group
                axis.scatter(*coords[mask].T, label=group, c=[group_color], s=14, alpha=.7,
                              linewidths=0, zorder=2)
            values, counts = np.unique(labels, return_counts=True)
            metrics["color_counts"] = {str(value): int(count) for value, count in zip(values, counts)}
        axis.set_title(panel.title)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xticks([])
        axis.set_yticks([])
        report.append(metrics)
    if continuous:
        figure.colorbar(colorbar, ax=list(axes[0]), label="Vascular belief entropy (nats)")
    else:
        axes[0, -1].legend(frameon=False, loc="best", fontsize=8)
    figure.suptitle("Fixed held probes in a shared t-SNE projection")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    figure.savefig(args.out_dir / "embeddings.png", dpi=180)
    plt.close(figure)
    results = {
        "projection": "Training landmarks, orthogonal alignment to the last supplied checkpoint, shared t-SNE, held-point interpolation",
        "alignment_anchor": training[-1].title,
        "color": color,
        "color_note": ("Entropy is measured from the acquired-prefix vascular belief, in nats."
                       if color == "entropy" else
                       "Bone-shadow uses the latest actually acquired physical_log entry; older archives without that field are marked unavailable."
                       if color == "bone-shadow" else
                       "Action colors use the checkpoint's selected action category."
                       if color == "action" else
                       "Colors show task and cue arm."),
        "bone_shadow_missing_old_archive": missing_bone_shadow,
        "fit_landmarks_per_checkpoint": len(chosen),
        "fit_parents": sorted(fit_parents) if fit_parents is not None else None,
        "evaluation_parents": sorted(test_parents) if test_parents is not None else None,
        "fit_files": [str(path) for path in args.fit], "evaluation_files": [str(path) for path in args.eval],
        "checkpoints": report,
    }
    (args.out_dir / "embedding_metrics.json").write_text(json.dumps(results, indent=2) + "\n")


def trace_record(path, case_id, arm, policy):
    report = json.loads(path.read_text())
    evaluation = report.get("evaluation", report)
    rows = [row for row in evaluation["rows"]
            if row["case_key"] == case_id and row["arm"] == arm and row["policy"] == policy]
    if len(rows) != 1:
        raise ValueError("Each checkpoint must have exactly one executed trace for the selected case and arm")
    return rows[0]


def material_destinations(scan):
    """Extract only executed contact destinations in wrapped (theta, h)."""
    result = []
    for frame in scan.get("physical_actions", ()):
        material = np.asarray(frame.get("material", ()), dtype=float).ravel()
        if len(material) < 2 or not np.isfinite(material[:2]).all():
            continue
        theta = (float(material[1]) + 180.) % 360. - 180.
        result.append((theta, float(material[0]), frame))
    return result


def plot_trace(args):
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    from .capture import development_partitions
    from .policy_env import Case, SurfaceSource

    traces = [trace_record(path, args.case, args.arm, args.policy) for path in (args.before, args.after)]
    if traces[0]["case"] != traces[1]["case"]:
        raise ValueError("The two motion traces must refer to the same physical acquisition case")
    case = Case(**traces[0]["case"])
    if case.uid != args.case:
        raise ValueError("Motion trace does not match its declared anatomy and random tape")
    parts = development_partitions(args.manifest)
    if case.parent not in set(parts["fit"] + parts["tune"] + parts["reader_gate"]):
        raise PermissionError("Motion probes require prospectively selected development families")
    surface = SurfaceSource(args.manifest).scene(case).skin

    figure = plt.figure(figsize=(12, 8), layout="constrained")
    action_names = list(dict.fromkeys(
        frame["action"] for scan in traces for frame in scan["physical_actions"]
    ))
    cmap = plt.cm.tab20(np.linspace(0., 1., max(1, len(action_names))))
    colors = dict(zip(action_names, cmap))
    for column, (title, scan) in enumerate(zip((args.before_label, args.after_label), traces)):
        ax = figure.add_subplot(2, 2, column + 1, projection="3d")
        skin = Poly3DCollection(surface[::4], facecolor="#93a6b5", linewidth=0., alpha=.11)
        ax.add_collection3d(skin)
        points = surface.reshape(-1, 3)
        low, high = points.min(axis=0), points.max(axis=0)
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]),
               xlabel="x (mm)", ylabel="y (mm)", zlabel="z (mm)", title=title)
        ax.set_box_aspect(high - low)
        previous = None
        for frame in scan["physical_actions"]:
            path = np.asarray(frame["material_path"])
            if not len(path):
                continue
            stroke = path if previous is None else np.vstack((previous, path))
            color = colors[frame["action"]]
            ax.plot(*stroke.T, color=color, linewidth=2.4)
            ax.scatter(*path[-1], color=color, s=25, marker="x" if frame["bone_shadow"] else "o")
            previous = path[-1]
        ax.view_init(elev=20, azim=-52)
        timeline = figure.add_subplot(2, 2, column + 3)
        hold = scan["physical_actions"]
        steps = np.arange(len(hold))
        for frame_index, frame in enumerate(hold):
            timeline.scatter(frame["seconds"], steps[frame_index], color=colors[frame["action"]],
                             marker="x" if frame["bone_shadow"] else "o")
            timeline.text(frame["seconds"], steps[frame_index], f"  {frame['action']} ", fontsize=7, va="center")
        timeline.set(xlabel="Elapsed time (s)", ylabel="Executed maneuver",
                     title=f"{scan['elapsed_s']:.2f} s, {scan['distance_mm']:.1f} mm")
        timeline.grid(axis="x", alpha=.2)
    figure.suptitle(f"{case.task} / {args.arm} / measured contact paths on posed SMPL-X skin")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    figure.savefig(args.out_dir / "acquisition_traces.png", dpi=190)
    plt.close(figure)

    # Keep the original 3-D trace artifact above.  This companion view uses
    # only the executed destination material coordinates, never intermediate
    # path samples, and wraps theta to a stable [-180, 180) degree axis.
    projection = plt.figure(figsize=(11, 4.8), layout="constrained")
    destination_rows = [material_destinations(scan) for scan in traces]
    h_values = np.asarray([row[1] for rows in destination_rows for row in rows], dtype=float)
    h_limits = None
    if len(h_values):
        margin = max(1., .05 * np.ptp(h_values))
        h_limits = (float(h_values.min() - margin), float(h_values.max() + margin))
    for column, (title, rows) in enumerate(zip((args.before_label, args.after_label), destination_rows)):
        axis = projection.add_subplot(1, 2, column + 1)
        if rows:
            theta = np.asarray([row[0] for row in rows])
            height = np.asarray([row[1] for row in rows])
            # Split at the wrap seam rather than drawing across the leg.
            for segment in np.split(np.arange(len(theta)), np.flatnonzero(np.abs(np.diff(theta)) > 180.) + 1):
                axis.plot(theta[segment], height[segment], color="#8b98a8", linewidth=1., alpha=.65, zorder=1)
            for step, (angle, h, frame) in enumerate(rows, 1):
                color = colors.get(frame.get("action"), "#596579")
                axis.scatter(angle, h, color=color, s=34,
                             marker="x" if frame.get("bone_shadow", False) else "o", zorder=2)
                axis.annotate(f"{step}: {frame.get('action', '?')}", (angle, h), xytext=(4, 3),
                              textcoords="offset points", fontsize=7)
        else:
            axis.text(.5, .5, "No actual contact destinations", ha="center", va="center",
                      transform=axis.transAxes)
        axis.set(xlim=(-180., 180.), xlabel="theta (degrees, wrapped [-180, 180))",
                 ylabel="h (mm)", title=title)
        if h_limits is not None:
            axis.set_ylim(*h_limits)
        axis.grid(alpha=.2)
    projection.suptitle(f"{case.task} / {args.arm} / actual SMPL-X contact destinations")
    projection.savefig(args.out_dir / "material_projection.png", dpi=190)
    plt.close(projection)


def plot_policy_actions(args):
    import matplotlib.pyplot as plt

    from .policy_env import ACTIONS

    entries = policy_panels(args.panels, args.policy)
    if len(entries) < 2:
        raise ValueError("Supply at least two checkpoints with the requested public policy")
    figure, axis = plt.subplots(figsize=(12, 4.8), layout="constrained")
    width = .8 / len(entries)
    ticks = np.arange(len(ACTIONS))
    for idx, panel in enumerate(entries):
        subset = np.flatnonzero(panel.ids == args.state)
        if len(subset) != 1:
            raise ValueError("The same state must occur once at every policy checkpoint")
        probability = panel.data["probabilities"][subset[0]]
        if len(probability) != len(ACTIONS):
            raise ValueError("The action panel does not match the frozen action menu")
        axis.bar(ticks + (idx - (len(entries) - 1) / 2.) * width, probability,
                 label=panel.title, width=width)
    axis.set(xticks=ticks, ylabel="Action probability", title="Public policy on the same acquired prefix")
    axis.set_xticklabels([item.name for item in ACTIONS], rotation=35, ha="right")
    axis.legend(frameon=False)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    figure.savefig(args.out_dir / "action_probabilities.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    embedding = commands.add_parser("embedding")
    embedding.add_argument("--kind", choices=("reader", "student"), required=True)
    embedding.add_argument("--fit", nargs="+", type=Path, required=True)
    embedding.add_argument("--eval", nargs="+", type=Path, required=True)
    embedding.add_argument("--policy", default="student")
    embedding.add_argument("--color", choices=("task-arm", "action", "entropy", "bone-shadow"),
                           default="task-arm",
                           help="Student panel coloring; bone-shadow requires export_probes metadata and marks old archives unavailable")
    embedding.add_argument("--seed", type=int, default=71239)
    embedding.add_argument("--max-fit", type=int, default=600)
    embedding.add_argument("--out-dir", type=Path, required=True)
    embedding.set_defaults(operation=plot_embeddings)
    trace = commands.add_parser("trace")
    trace.add_argument("--before", type=Path, required=True)
    trace.add_argument("--after", type=Path, required=True)
    trace.add_argument("--before-label", default="Earlier checkpoint")
    trace.add_argument("--after-label", default="Later checkpoint")
    trace.add_argument("--case", type=int, required=True)
    trace.add_argument("--arm", choices=("without_cue", "with_cue"), required=True)
    trace.add_argument("--policy", default="student")
    trace.add_argument("--manifest", type=Path, default=BASE / "split_manifest.json")
    trace.add_argument("--out-dir", type=Path, required=True)
    trace.set_defaults(operation=plot_trace)
    actions = commands.add_parser("actions")
    actions.add_argument("--panels", nargs="+", type=Path, required=True)
    actions.add_argument("--policy", default="student")
    actions.add_argument("--state", required=True)
    actions.add_argument("--out-dir", type=Path, required=True)
    actions.set_defaults(operation=plot_policy_actions)
    args = parser.parse_args()
    if getattr(args, "max_fit", 6) < 6:
        parser.error("Use at least six fitting landmarks per checkpoint")
    if getattr(args, "state", None) == "":
        parser.error("Use the full public probe state ID")
    args.operation(args)


if __name__ == "__main__":
    main()

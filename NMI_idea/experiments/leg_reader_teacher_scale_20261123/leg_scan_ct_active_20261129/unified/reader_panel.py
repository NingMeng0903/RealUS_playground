"""Fixed echo addresses, GT metric data, and latent diagnostics across epochs."""
from __future__ import annotations

import hashlib

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

from .reader import FRAMES, SITES, digest
from .reader_data import examples_for_geometry
from .reader_eval import collect


def make_panel(sources, cases, rows, seed):
    selection = []
    for data in sources:
        rng = np.random.default_rng(seed)
        peers = np.unique(data.parents)
        panels = [rng.permutation(np.flatnonzero(data.parents == parent)) for parent in peers]
        # Round-robin sampling keeps independent parent coverage in the panel.
        order = [panel[i] for i in range(max(map(len, panels))) for panel in panels if i < len(panel)]
        chosen = np.asarray(order[:cases], dtype=np.int64)
        pairs = examples_for_geometry(data, max_rows=rows, seed=seed, cases=chosen)
        selection.append((data, chosen, pairs, data.provenance['public_sha256']))
    return selection


def panel_identity(ids, address, task, cue, label, pair_index, geodesic):
    h = hashlib.sha256()
    for array in (ids, address, task, cue, label, pair_index, geodesic):
        h.update(np.asarray(array).tobytes())
    return h.hexdigest()


def export_panel(model, panels, epoch, partition, checkpoint, destination, correlation, batch, device):
    columns = {}
    edges = []
    graph_metric = []
    offset = 0
    for data, ids, pairs, source_digest in panels:
        slots = data.public['valid'].shape[-1]
        latent = data.private['latent_xyz'].reshape(len(data.episode_ids), SITES, -1, 3)
        graph_edge = data.private['edge_id'].reshape(len(data.episode_ids), SITES, -1)
        output = collect(model, data, correlation, True, batch, device, histories=('active_order',),
                         embeddings=True, selected=ids)['active_order']
        for slot, case in enumerate(ids):
            station_row, geodesic = pairs[slot]
            s, r = station_row.T
            address = np.column_stack((s, r // (slots * FRAMES), r // slots % FRAMES, r % slots))
            n = len(address)
            indices = np.triu_indices(n, 1)
            edges.append(np.stack(indices, axis=-1) + offset)
            graph_metric.append(geodesic[indices])
            offset += n
            item = dict(
                case_id=np.full(n, data.episode_ids[case], dtype='int64'), address=address,
                task=np.full(n, data.task, dtype='U4'), cue=np.full(n, output['cue_used'][slot], dtype=bool),
                parent_seed=np.full(n, data.parents[case], dtype='int64'),
                case_stress=np.full(n, data.stress[case], dtype=bool),
                chart_supported=output['chart_supported'][slot, s, r],
                embedding=output['embedding'][slot, s, r],
                prediction_label=output['row_choice'][slot, s, r],
                label=data.label[case, s, r], physical_xyz=latent[case, s, r], edge_id=graph_edge[case, s, r],
                panel_source_sha256=np.full(n, source_digest, dtype='U64'),
            )
            for key, value in item.items():
                columns.setdefault(key, []).append(value)
    payload = {key: np.concatenate(items, axis=0) for key, items in columns.items()}
    payload['pair_index'] = np.concatenate(edges, axis=0)
    payload['pair_geodesic_mm'] = np.concatenate(graph_metric, axis=0)
    payload['sample_sha256'] = np.asarray(panel_identity(
        payload['case_id'], payload['address'], payload['task'], payload['cue'], payload['label'],
        payload['pair_index'], payload['pair_geodesic_mm'],
    ))
    payload['weights_sha256'] = np.asarray(digest(checkpoint))
    payload['format'] = np.asarray('unified-reader-fixed-panel-v1')
    payload['epoch'] = np.asarray(epoch)
    payload['partition'] = np.asarray(partition)
    output = destination / f'reader_panel_{partition}_epoch_{epoch:04d}.npz'
    np.savez_compressed(output, **payload)
    return payload


def readout_scores(fit, tune):
    """Evaluate graph rank, class separation, and a fixed cross-parent linear probe."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, silhouette_score

    indices = tune['pair_index']
    a, b = indices.T
    graph = tune['pair_geodesic_mm']
    emb = tune['embedding']
    dist = np.linalg.norm(emb[a] - emb[b], axis=-1)
    r = np.isfinite(graph)
    geo = spearmanr(dist[r], graph[r]).statistic if r.sum() > 2 else None
    euclidean = np.linalg.norm(tune['physical_xyz'][a] - tune['physical_xyz'][b], axis=-1)
    labels = tune['label']
    local = (euclidean < 15.) & (tune['case_id'][a] == tune['case_id'][b])
    vascular = (labels[a] < 3) & (labels[b] < 3)
    same = local & vascular & (labels[a] == labels[b])
    other = local & vascular & (labels[a] != labels[b])
    margin = float(np.median(dist[other]) - np.median(dist[same])) if same.any() and other.any() else None
    tasks = {}
    for task in np.unique(tune['task']):
        train_index = fit['task'] == task
        evaluate_index = tune['task'] == task
        truth = labels[evaluate_index]
        if len(np.unique(fit['label'][train_index])) < 2 or not len(truth):
            continue
        probe = LogisticRegression(max_iter=300, random_state=276, class_weight='balanced')
        probe.fit(fit['embedding'][train_index], fit['label'][train_index])
        prediction = probe.predict(emb[evaluate_index])
        silhouette = silhouette_score(emb[evaluate_index], truth, sample_size=min(len(truth), 1200),
                                      random_state=276) if 1 < len(np.unique(truth)) < len(truth) else None
        tasks[str(task)] = dict(linear_probe_f1=float(f1_score(truth, prediction, average='macro')),
                                silhouette=float(silhouette) if silhouette is not None else None)
    return dict(
        graph_geodesic_spearman=float(geo) if geo is not None and np.isfinite(geo) else None,
        connected_geodesic_pairs=int(r.sum()), spatial_near_branch_margin=margin, task=tasks,
        sample_sha256=str(tune['sample_sha256']), material_supported_rows=int(tune['chart_supported'].sum()),
    )

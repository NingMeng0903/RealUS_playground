"""Capture active-scan compatible echoes from the archived Blender retarget.

The held asset opens only after deployment release. The fixture exercises
the same mesh slicer, acquisition programs, renderer and file contracts.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from ct_capture import (
    BEAM_ANGLE, DEFAULT_MODEL_PATH, MAX_DEPTH, MAX_LATERAL, MIN_DEPTH, MIN_LATERAL,
    QUERY_NAMES, QUERY_SITE, SITE_Y, Frame, atomic_npz, occlusion, output_arrays, point_at_height,
    resting_site, section, sha256, unit,
)
from physical_v3 import capture_physical as physical

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent / "leg_scan_segment_risk_repair_20261127/topology_review_20261128"
ROUTE_REVIEW = REVIEW / "blender_av_retarget_20261128"
VAULT = Path("/media/camp/PEI_T7/SMPLX_Vascular_Retarget_Audit")
DEFAULT_STAGES = VAULT / "evidence/geometry_stages.npz"
DEFAULT_GEOMETRY = ROUTE_REVIEW / "retargeted_geometry.npz"
DEFAULT_LINES = ROUTE_REVIEW / "retargeted_candidate_lines.npz"
DEFAULT_RELATIONS = ROUTE_REVIEW / "native_branch_routes.json"
MESHES = ("Skin_Glass", "Vein", "Artery", "Femur_R", "Tibia_R", "Fibula_R", "Patella_R")
BONES = MESHES[3:]
QUERY_LABELS = np.array([3, 4, 2], dtype=np.int16)
QUERY_OPTIONS = tuple(range(len(QUERY_NAMES)))
VEIN_LINES = ("R_POST_TIB_V", "R_DEEP_FEM_V", "R_SAPH_V", "R_PERONEAL_V")
ARTERY_LINES = ("R_CALF_M", "R_DFA", "R_CALF_L")
NATIVE_KNEE_PLANE_MM = -875.013
LABEL_NAMES = {
    0: "Common-femoral/femoral/popliteal/posterior-tibial venous continuation",
    1: "Knee-continuing arterial candidate",
    2: "Proximal deep venous branch, archived R_DEEP_FEM_V candidate",
    3: "Proximal saphenous candidate, archived R_SAPH_V, subtype unresolved",
    4: "Small saphenous clinical query, unsupported by the archived correspondence",
    5: "Posterolateral calf venous candidate",
    6: "Other proximal venous lumen",
    7: "Other distal venous lumen",
    8: "Deep proximal arterial candidate",
    9: "Lateral calf arterial candidate",
    10: "Other proximal arterial lumen",
    11: "Other distal arterial lumen",
}
STATUS = (
    "saphenous_geometry_candidate_subtype_unresolved",
    "unsupported_small_saphenous_correspondence",
    "archived_deep_femoral_structural_candidate",
)

from native_wall import Slicer, mesh_graph


@dataclass
class NativeGeometry:
    parent: int
    scene: int
    names: dict
    query_labels: np.ndarray
    edges: np.ndarray


@dataclass
class Source:
    meshes: dict
    guides: np.ndarray
    target_skin: tuple
    veins: dict
    arteries: dict
    junctions: np.ndarray
    metadata: dict


def neutral_guides():
    with np.load(DEFAULT_MODEL_PATH, allow_pickle=False) as model:
        return (model["J_regressor"] @ model["v_template"])[[2, 5, 8]].astype(float) * 1000.


def load_reviewed_sources(stages_path, geometry_path, lines_path, relations_path, *, neutral_joints=None):
    with np.load(stages_path, allow_pickle=False) as native, np.load(geometry_path, allow_pickle=False) as aligned:
        meshes = {}
        for name in MESHES:
            source_xyz = native[f"{name}_retarget_mm"].astype(float)
            registered_xyz = aligned[f"{name}_new_neutral_mm"].astype(float)
            faces = native[f"{name}_faces"].astype(np.int64)
            if source_xyz.shape != registered_xyz.shape or not np.array_equal(faces, aligned[f"{name}_faces"]):
                raise ValueError(f"Final {name} registration changed native vertex/face indexing")
            meshes[name] = source_xyz, registered_xyz, faces
        skin = aligned["target_skin_vertices_mm"].astype(float), aligned["target_skin_faces"].astype(np.int64)
    with np.load(lines_path, allow_pickle=False) as lines:
        def transformed(names):
            return {name: lines[name + "_new_neutral_mm"].astype(float)
                    for name in names if name + "_new_neutral_mm" in lines}
        veins, arteries = transformed(VEIN_LINES), transformed(ARTERY_LINES)
    relation_document = json.loads(relations_path.read_text())
    relation_sha = relation_document.get("inputs", {}).get("geometry_stages_sha256")
    if relation_sha is not None and relation_sha != sha256(stages_path):
        raise ValueError("Archived branch correspondence uses a different native mesh export")
    relations = relation_document["relations"]
    junctions = np.full((len(QUERY_NAMES), 3), np.nan)
    for query, relation_key in ((0, "R_COM_FEM_V->R_SAPH_V"), (2, "R_SUPFEMV->R_DEEP_FEM_V")):
        relation = relations.get(relation_key, {})
        if relation.get("geometric_diagnostic") not in (
            "LOCAL_SURFACE_CONNECTION_CANDIDATE", "LONG_LOCAL_CANDIDATE"
        ):
            continue
        candidate = relation["shared_branch_position_candidate"]
        indices = np.asarray(candidate["mesh_vertex_indices"], dtype=np.int64)
        source_xyz, registered_xyz, _ = meshes["Vein"]
        if (indices.shape != (2,) or (indices < 0).any() or (indices >= len(registered_xyz)).any()
                or not np.allclose(source_xyz[indices], candidate["retarget_xyz_mm"], atol=1.e-4, rtol=0.)):
            raise ValueError("Native candidate endpoints disagree with the frozen wall vertex indices")
        # The same nonlinear transport applied to the wall supplies each endpoint.
        # Averaging the final endpoints avoids transporting a different source point.
        junctions[query] = registered_xyz[indices].mean(axis=0)
    guides = neutral_guides() if neutral_joints is None else np.asarray(neutral_joints, dtype=float)
    return Source(
        meshes, guides, skin, veins, arteries, junctions,
        {
            "mode": "frozen_native_blender_retarget",
            "stage": "Final shared SMPL-X neutral registration; unchanged native vessel face indices.",
            "skin": "Exact frozen target_skin_vertices_mm and target_skin_faces.",
            "assets_sha256": {
                str(p): sha256(p) for p in (stages_path, geometry_path, lines_path, relations_path)
            },
        },
    )

def reference_tree(paths, *names):
    points = [paths[name] for name in names if name in paths and len(paths[name])]
    return cKDTree(np.vstack(points)) if points else None


class VesselSections:
    def __init__(self, native, registered, faces, *, artery, paths):
        self.artery = artery
        self.vertices = registered
        self.faces = faces
        self.graph, _, _ = mesh_graph(native, faces)
        # This established plane and largest right lumen select the archive's
        # knee-continuing target. Geodesic weights come from native wall edges.
        native_slicer = Slicer(native, faces)
        anchor = [
            ring for ring in native_slicer.at(NATIVE_KNEE_PLANE_MM, min_area=.12)
            if ring.xyz[0] < 0.
        ]
        if not anchor:
            raise ValueError("Archived knee section has no closed right-side lumen")
        knee = max(anchor, key=lambda ring: ring.area)
        self.knee = knee.transport_center(registered)
        candidates = np.unique(knee.edges)
        native_center = knee.transport_center(native)
        root = int(candidates[np.argmin(np.linalg.norm(native[candidates] - native_center, axis=1))])
        self.knee_distance = dijkstra(self.graph, indices=root, directed=False)
        if artery:
            self.distal = reference_tree(paths, "R_CALF_M")
            self.sides = ((8, reference_tree(paths, "R_DFA"), 19.),
                          (9, reference_tree(paths, "R_CALF_L"), 19.))
        else:
            self.distal = reference_tree(paths, "R_POST_TIB_V")
            self.sides = ((2, reference_tree(paths, "R_DEEP_FEM_V"), 19.),
                          (3, reference_tree(paths, "R_SAPH_V"), 19.),
                          (5, reference_tree(paths, "R_PERONEAL_V"), 17.))

    def distance(self, ring):
        return float(np.min(self.knee_distance[ring.edges]))

    def main_ring(self, rings, y):
        connected = [i for i, ring in enumerate(rings) if np.isfinite(self.distance(ring))]
        if not connected:
            return None
        if y > self.knee[1] - 35.:
            return min(connected, key=lambda i: self.distance(rings[i]))
        if self.distal is None:
            return None
        # The distal anatomical correspondence is the reviewed named route.
        # Geodesic connection is also required and no geometric gap is filled.
        scores = [(float(self.distal.query(rings[i].xyz)[0]), -rings[i].xyz[0], i) for i in connected]
        distance, _, candidate = min(scores)
        return candidate if distance < 24. else None

    def at(self, origin, basis, *, center=None):
        """Cut any commanded slice while keeping native wall vertex indices."""
        center = origin if center is None else center
        local = (self.vertices - origin) @ basis
        face_heights = local[self.faces, 1]
        selected = (face_heights.min(axis=1) < 1.e-5) & (face_heights.max(axis=1) >= 1.e-5)
        rings = Slicer(local, self.faces[selected]).at(1.e-5, min_area=.24) if selected.any() else []
        for ring in rings:
            ring.xyz = origin + basis @ ring.xyz
        rings = [ring for ring in rings if ring.xyz[0] < 0.
                 and np.linalg.norm((ring.xyz - center) @ basis[:, [0, 2]]) < 135.]
        y = center[1]
        if not rings:
            return [], np.empty(0, np.int16)
        main = self.main_ring(rings, y)
        labels = np.full(
            len(rings),
            10 + int(y <= self.knee[1]) if self.artery else 6 + int(y <= self.knee[1]),
            dtype=np.int16,
        )
        unclaimed = set(range(len(rings)))
        if main is not None:
            labels[main] = int(self.artery)
            unclaimed.remove(main)
        candidate_matches = []
        for label, reference, max_distance in self.sides:
            if reference is None:
                continue
            for i in sorted(unclaimed):
                distance = float(reference.query(rings[i].xyz)[0])
                if distance <= max_distance:
                    candidate_matches.append((distance, label, i))
        used = set()
        for _, label, i in sorted(candidate_matches):
            if i in unclaimed and label not in used:
                labels[i] = label
                unclaimed.remove(i)
                used.add(label)
        return rings, labels

    def tangent(self, ring):
        v = self.vertices[ring.edges]
        direction = v[:, 1] - v[:, 0]
        nonzero = np.linalg.norm(direction, axis=1) > 1.e-8
        if not nonzero.any():
            return np.array([0., -1., 0.])
        direction = unit(direction[nonzero])
        direction *= np.where(direction[:, 1:2] > 0., -1., 1.)
        mean = direction.mean(axis=0)
        return unit(mean) if np.linalg.norm(mean) > 1e-8 else np.array([0., -1., 0.])


class NativeSweeper:
    def __init__(self, source, *, fixture):
        self.source = source
        self.geometry = NativeGeometry(
            parent=62013 if fixture else 62029,
            scene=62017 if fixture else 62031,
            names=LABEL_NAMES,
            query_labels=QUERY_LABELS,
            edges=np.empty((0, 2), np.int16),
        )
        self.beta = np.zeros(3)
        self.pose_q = np.zeros(4)
        self.pose_axes = np.stack([self.route_at(y)[1][:, 1] for y in SITE_Y])
        skin, faces = source.target_skin
        self.skin = skin[faces]
        self.bone = self.triangles(BONES)
        self.skin_nominal_y = self.skin[:, :, 1].mean(axis=1)
        self.bone_nominal_y = self.bone[:, :, 1].mean(axis=1)
        self.venous = VesselSections(*source.meshes["Vein"], artery=False, paths=source.veins)
        self.arterial = VesselSections(*source.meshes["Artery"], artery=True, paths=source.arteries)
        self.wall_edges = {}
        self.index_to_edge = []

    def triangles(self, names):
        return np.concatenate([self.source.meshes[name][1][self.source.meshes[name][2]] for name in names])

    def route_at(self, neutral_y):
        center, basis = resting_site(self.source.guides, neutral_y)
        return center, basis, center.copy(), basis.copy()

    def edge_id(self, mesh, ring):
        i, j = ring.edges[0]
        address = (mesh, int(i), int(j))
        if address not in self.wall_edges:
            self.wall_edges[address] = len(self.index_to_edge)
            self.index_to_edge.append(address)
        return self.wall_edges[address]

    def query_junction(self, query):
        return self.source.junctions[query]

    def query_supported(self, query):
        if query not in QUERY_OPTIONS or not np.isfinite(self.query_junction(query)).all():
            return False
        nominal = SITE_Y[QUERY_SITE[query]]
        count = 0
        for offset in np.linspace(-24., 24., 13):
            center, basis, _, _ = self.route_at(nominal + offset)
            _, labels = self.venous.at(center, basis)
            count += np.any(labels == QUERY_LABELS[query])
        return count >= 2

class NativePhysicalGeometry(physical.PhysicalGeometry):
    """Shared probe protocol with native wall contour intersections."""

    def frame(self, contact):
        world = self.sweeper
        probe, axes = contact.aperture, contact.axes
        found = [slicer.at(probe, axes, center=contact.route_center)
                 for slicer in (world.venous, world.arterial)]
        points = []
        labels = []
        diameters = []
        edges = []
        main = tangent = np.full(3, np.nan)
        for mesh, (rings, group) in enumerate(found):
            for ring, label in zip(rings, group):
                points.append(ring.xyz)
                labels.append(label)
                diameters.append(2. * np.sqrt(ring.area / np.pi))
                edges.append(world.edge_id(mesh, ring))
                if label == 0:
                    main = ring.xyz
                    tangent = world.venous.tangent(ring)
                    if np.dot(tangent, axes[:, 1]) > 0.:
                        tangent = -tangent
        if len(world.index_to_edge) > np.iinfo(np.int16).max:
            raise ValueError("Blender wall provenance exceeded the grading index type")
        points = np.asarray(points, float).reshape(-1, 3)
        diameters = np.asarray(diameters, float)
        edges = np.asarray(edges, np.int16)
        labels = np.asarray(labels, np.int16)
        local = (points - probe) @ axes[:, [0, 2]]
        width = np.minimum(MAX_LATERAL, MIN_LATERAL + local[:, 1] * np.tan(BEAM_ANGLE))
        inside = (np.abs(local[:, 0]) <= width) & (local[:, 1] >= MIN_DEPTH) & (local[:, 1] <= MAX_DEPTH)
        inside &= not contact.missing
        bone = world.bone[np.abs(world.bone_nominal_y - probe[1]) < 155.]
        bone_cut = section(bone, probe, axes)
        blocked = occlusion(np.zeros(2), local[inside], bone_cut)
        inverse = contact.world_to_neutral
        neutral_probe = contact.neutral_center + inverse @ (probe - contact.route_center)
        return Frame(
            probe, axes, neutral_probe, inverse, points[inside], local[inside], diameters[inside],
            labels[inside], edges[inside], blocked, main, tangent, contact.missing,
        )

def cylindrical_mesh(y, x, z, radius, n_angle=20):
    angle = np.arange(n_angle) * (2. * np.pi / n_angle)
    coords = np.stack((
        x[:, None] + radius * np.cos(angle)[None],
        np.broadcast_to(y[:, None], (len(y), n_angle)),
        z[:, None] + radius * np.sin(angle)[None],
    ), axis=-1).reshape(-1, 3)
    faces = []
    for i in range(len(y) - 1):
        for j in range(n_angle):
            p, q = i * n_angle + j, i * n_angle + (j + 1) % n_angle
            faces.extend(((p, q, p + n_angle), (q, q + n_angle, p + n_angle)))
    return coords, np.asarray(faces, np.int64)


def stack_meshes(meshes):
    vertices = []
    triangles = []
    offset = 0
    for v, f in meshes:
        vertices.append(v)
        triangles.append(f + offset)
        offset += len(v)
    v, f = np.vstack(vertices), np.vstack(triangles)
    return v.copy(), v, f


def fixture_source():
    guides = np.array([[-62., -470., 0.], [-110., -850., -15.], [-95., -1288., -57.]])
    y = np.linspace(-1295., -485., 201)
    center = np.stack([point_at_height(guides, h) for h in y])
    x, _, z = center.T
    vein = np.column_stack((x + 9., y, z - 18.))
    artery = np.column_stack((x + 15., y, z - 6.))
    deep = np.column_stack((x - 15., y, z + 8.))
    saph = np.column_stack((x + 36., y, z + 23.))
    bone_x, bone_z = x - 10., z - 1.
    create = lambda x0, z0, r: cylindrical_mesh(y, x0, z0, r)
    meshes = {
        "Skin_Glass": stack_meshes((create(x, z, 58.),)),
        "Vein": stack_meshes((create(vein[:, 0], vein[:, 2], 5.), create(deep[:, 0], deep[:, 2], 3.5),
                             create(saph[:, 0], saph[:, 2], 2.7))),
        "Artery": stack_meshes((create(artery[:, 0], artery[:, 2], 4.1),)),
        "Femur_R": stack_meshes((create(bone_x, bone_z, 7.5),)),
        "Tibia_R": stack_meshes((create(bone_x, bone_z, 5.),)),
        "Fibula_R": stack_meshes((create(bone_x - 20., bone_z, 4.),)),
        "Patella_R": stack_meshes((create(bone_x, bone_z + 20., 4.),)),
    }
    veins = {"R_POST_TIB_V": vein, "R_DEEP_FEM_V": deep, "R_SAPH_V": saph}
    arteries = {"R_CALF_M": artery}
    skin, skin_faces = create(x, z, 64.)
    # Use distinct raw and aligned spaces, and a target skin distinct from
    # transported Blender skin. Only this temporary synthetic pack is opened.
    raw = {}
    aligned = {"target_skin_vertices_mm": skin, "target_skin_faces": skin_faces}
    for name, (_, registered, faces) in meshes.items():
        raw[f"{name}_retarget_mm"] = registered / [1.1, 1.0, .95] + [11., -17., 6.]
        raw[f"{name}_faces"] = faces
        aligned[f"{name}_new_neutral_mm"] = registered
        aligned[f"{name}_faces"] = faces
    lines = {name + "_new_neutral_mm": path for name, path in (veins | arteries).items()}
    relation = {}
    wanted = np.full((len(QUERY_NAMES), 3), np.nan)
    _, registered, _ = meshes["Vein"]
    for query, name, endpoint in ((0, "R_COM_FEM_V->R_SAPH_V", saph[-10]),
                                  (2, "R_SUPFEMV->R_DEEP_FEM_V", deep[-14])):
        indices = cKDTree(registered).query(endpoint, k=2)[1]
        wanted[query] = registered[indices].mean(axis=0)
        relation[name] = {
            "geometric_diagnostic": "LOCAL_SURFACE_CONNECTION_CANDIDATE",
            "shared_branch_position_candidate": {
                "mesh_vertex_indices": indices.tolist(),
                "retarget_xyz_mm": raw["Vein_retarget_mm"][indices].tolist(),
            },
        }
    with TemporaryDirectory() as work:
        stages, geometry, curves, relations = [Path(work) / name for name in
                                              ("native.npz", "aligned.npz", "curves.npz", "wall.json")]
        np.savez(stages, **raw)
        np.savez(geometry, **aligned)
        np.savez(curves, **lines)
        relations.write_text(json.dumps({"relations": relation, "inputs": {"geometry_stages_sha256": sha256(stages)}}))
        source = load_reviewed_sources(stages, geometry, curves, relations, neutral_joints=guides)
    for name, (_, registered, faces) in meshes.items():
        native, delivered, delivered_faces = source.meshes[name]
        assert np.array_equal(native, raw[f"{name}_retarget_mm"])
        assert np.array_equal(delivered, registered)
        assert np.array_equal(delivered_faces, faces)
    assert np.array_equal(source.target_skin[0], skin)
    assert np.array_equal(source.target_skin[1], skin_faces)
    assert all(np.array_equal(source.veins[k], path) for k, path in veins.items())
    assert all(np.array_equal(source.arteries[k], path) for k, path in arteries.items())
    assert np.allclose(source.junctions, wanted, equal_nan=True)
    source.metadata = {"mode": "synthetic_fixture", "final_coordinate_loading_verified": True}
    return source


def enforce_release(path, episodes):
    from deployment_guard import require_deployment
    approved = require_deployment(path)
    if ("blender" not in approved.splits or approved.student.physics_signature != physical.physics_signature()
            or episodes != approved.blender_episodes):
        raise PermissionError("Blender capture differs from the validated release or frozen episode count")
    return approved.release_sha256


def encode(source, out, n, *, fixture, release_sha):
    if n < 2 * len(QUERY_OPTIONS):
        raise ValueError("Both acquisition modes must cover all three fixed queries")
    sweeper = NativeSweeper(source, fixture=fixture)
    public = output_arrays(physical.FIELDS, n)
    private = output_arrays(physical.GRADES, n)
    engine = NativePhysicalGeometry(sweeper)
    captures = [engine.acquisition(i) for i in range(min(12, n))]
    wall = np.asarray(sweeper.index_to_edge, dtype=np.int32).reshape(-1, 3)
    sweeper.geometry.edges = wall[:, 1:]
    for row in range(n):
        variant = row % len(captures)
        query = QUERY_OPTIONS[(row // 2) % len(QUERY_OPTIONS)]
        mode = "occluded" if row % 2 else "intact"
        physical.sample(sweeper, captures[variant], row, variant, (mode,), public, private, row,
                        query_id=query)
    support = np.array([sweeper.query_supported(query) for query in range(len(QUERY_NAMES))])
    private["query_supported"] = support[public["query_id"]]
    private["query_clinical_certified"] = np.zeros(n, bool)
    private["query_presence_known"] = np.zeros(n, bool)
    status = np.asarray(STATUS)[public["query_id"]]
    private["query_correspondence_status"] = np.where(
        private["query_supported"] | (public["query_id"] == 1), status,
        "no_verified_shared_native_correspondence",
    )
    private["query_junction_certified"] = np.zeros(n, bool)
    private["semantic_names"] = np.asarray(list(LABEL_NAMES.values()))
    private["query_truth_labels"] = QUERY_LABELS
    private["graph_edges"] = wall[:, 1:]
    private["native_wall_edge_mesh"] = wall[:, 0]
    private["native_wall_mesh_names"] = np.array(["Vein", "Artery"])
    for key in physical.FIELDS:
        assert np.all(np.isfinite(public[key])), key
    assert private["main_xyz"].shape == public["pose"].shape
    assert np.array_equal(public["episode_id"], private["episode_id"])
    assert (private["truth"][~public["valid"]] == -9).all()
    assert (public["echo"][~public["valid"]] == 0.).all()
    public.update(physical.public_physics_metadata())
    order = np.random.default_rng(20876142).permutation(n)
    for key in physical.FIELDS:
        public[key] = public[key][order]
    for key in (*physical.GRADES, "query_supported", "query_clinical_certified",
                "query_presence_known", "query_correspondence_status", "query_junction_certified"):
        private[key] = private[key][order]
    out.mkdir(parents=True, exist_ok=True)
    stem = "ct_blender_fixture" if fixture else "ct_blender"
    observations, grade = out / f"{stem}.npz", out / f"{stem}_private.npz"
    atomic_npz(observations, public)
    atomic_npz(grade, private)
    manifest = {
        **source.metadata,
        "episodes": n,
        "parents": 1,
        "capture_sha256": sha256(observations),
        "grade_sha256": sha256(grade),
        "deployment_release_sha256": release_sha,
        "physics_signature": str(public["physics_signature"].item()),
        "geometry_counterfactuals": "Untouched anatomy with independent intact and partly occluded acquisition tapes.",
        "neutral_projection": "Scanner sites, final vessel meshes, and the actual target skin share SMPL-X neutral millimeters.",
        "primary_venous_grade": "Reviewed knee-continuing source mesh geodesic; distal archived R_POST_TIB_V location correspondence.",
        "venous_side_correspondences": list(STATUS),
        "side_query_ids_written": list(QUERY_OPTIONS),
        "query_request_counts": np.bincount(public["query_id"], minlength=len(QUERY_OPTIONS)).tolist(),
        "query_support_definition": (
            "An archived short native wall path and matching closed lumens within two route sections support "
            "a candidate. The grading file marks clinical names and exact junctions as provisional."
        ),
        "unsupported_native_query": "Unresolved saphenous subtype is separate from confirmed anatomical absence.",
    }
    (out / f"{stem}_seal.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {n} {'synthetic fixture' if fixture else 'sealed native'} packets at {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument("--fixture", action="store_true")
    select.add_argument("--deployment-gate", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--native-stages", "--stages", type=Path, default=DEFAULT_STAGES)
    parser.add_argument("--geometry", type=Path, default=DEFAULT_GEOMETRY)
    parser.add_argument("--candidate-lines", type=Path, default=DEFAULT_LINES)
    parser.add_argument("--relations", type=Path, default=DEFAULT_RELATIONS)
    args = parser.parse_args()
    if args.episodes < 2 * len(QUERY_OPTIONS):
        parser.error("need at least six episodes for both modes at all three queries")
    if args.out_dir.resolve() == HERE:
        parser.error("use a separate directory for Blender capture or fixture")
    release = None if args.fixture else enforce_release(args.deployment_gate, args.episodes)
    with threadpool_limits(limits=1):
        source = fixture_source() if args.fixture else load_reviewed_sources(
            args.native_stages, args.geometry, args.candidate_lines, args.relations,
        )
        encode(source, args.out_dir, args.episodes, fixture=args.fixture, release_sha=release)


if __name__ == "__main__":
    main()

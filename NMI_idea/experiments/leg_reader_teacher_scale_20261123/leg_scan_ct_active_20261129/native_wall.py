"""Native triangular wall sections, retaining vertex identities through retargeting.

The Ring/Slicer implementation follows geometry_audit in the archived retarget
reproduction. mesh_graph follows native_branch_routes in the topology review.
Importing these operators requires no mesh or sealed source files.
"""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


@dataclass
class Ring:
    xyz: np.ndarray
    # Rows are polygon vertices. Both indices refer to the original Blender mesh.
    edges: np.ndarray
    t: np.ndarray
    weights: np.ndarray
    area: float

    def transport_polygon(self, vertices):
        return ((1.0 - self.t[:, None]) * vertices[self.edges[:, 0]]
                + self.t[:, None] * vertices[self.edges[:, 1]])

    def transport_center(self, vertices):
        return self.weights @ self.transport_polygon(vertices)


class Slicer:
    def __init__(self, vertices, faces):
        self.v = vertices
        self.f = faces
        indexes = faces[:, [[0, 1], [1, 2], [2, 0]]]
        self.edges, ids = np.unique(
            np.sort(indexes.reshape(-1, 2), axis=1), axis=0, return_inverse=True
        )
        self.face_edges = ids.reshape(-1, 3)
        ys = self.v[self.edges, 1]
        self.ys_min = ys.min(axis=1)
        self.ys_max = ys.max(axis=1)
        self.ys = ys

    def at(self, y, min_area=0.12):
        edge_hit = (self.ys_min < y) & (self.ys_max >= y)
        faces = self.face_edges[edge_hit[self.face_edges].sum(axis=1) == 2]
        if not len(faces):
            return []
        links = faces[edge_hit[faces]].reshape(-1, 2)
        use, packed = np.unique(links.ravel(), return_inverse=True)
        s = (y - self.ys[use, 0]) / (self.ys[use, 1] - self.ys[use, 0])
        edges = self.edges[use]
        coords = (1.0 - s[:, None]) * self.v[edges[:, 0]] + s[:, None] * self.v[edges[:, 1]]
        _, index, weld = np.unique(
            np.round(coords[:, [0, 2]], decimals=4), axis=0, return_index=True, return_inverse=True
        )
        adjacency = [set() for _ in range(len(index))]
        for a, b in weld[packed.reshape(-1, 2)]:
            if a != b:
                adjacency[a].add(b)
                adjacency[b].add(a)
        pending = set(range(len(index)))
        rings = []
        while pending:
            init = min(pending)
            path = [init]
            seen = {init}
            prev = -1
            current = init
            closed = False
            while len(adjacency[current]) == 2:
                nxt = next(i for i in sorted(adjacency[current]) if i != prev)
                if nxt in seen:
                    closed = nxt == init
                    break
                path.append(nxt)
                seen.add(nxt)
                prev, current = current, nxt
            pending.difference_update(seen)
            if not closed or len(path) < 3:
                continue
            row = index[path]
            polygon = coords[row]
            delta = polygon[:, [0, 2]] - polygon[:, [0, 2]].mean(axis=0)
            following = np.roll(delta, -1, axis=0)
            twice_area_i = delta[:, 0] * following[:, 1] - delta[:, 1] * following[:, 0]
            denom = twice_area_i.sum()
            if abs(denom) < 2.0 * min_area:
                continue
            w = (twice_area_i + np.roll(twice_area_i, 1)) / (3.0 * denom) + 1.0 / (3.0 * len(row))
            rings.append(Ring(w @ polygon, edges[row], s[row], w, abs(denom) * 0.5))
        return rings


def mesh_graph(vertices: np.ndarray, faces: np.ndarray) -> tuple[csr_matrix, np.ndarray, np.ndarray]:
    edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    weights = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    rows = np.r_[edges[:, 0], edges[:, 1]]
    cols = np.r_[edges[:, 1], edges[:, 0]]
    graph = csr_matrix((np.r_[weights, weights], (rows, cols)), shape=(len(vertices), len(vertices)))
    n_components, labels = connected_components(graph, directed=False)
    return graph, edges, labels

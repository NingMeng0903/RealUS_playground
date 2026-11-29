"""Source junctions and trunk traversal from longitudinal_junction_gt_20261128."""
import numpy as np


SIDE_NODE = {
    940: 426, 941: 570, 942: 834, 943: 353, 944: 516,
    945: 71, 946: 0, 947: 170, 948: 241,
}


def trunk_paths(q, edges):
    graph = [[] for _ in q]
    for a, b in edges:
        graph[a].append(b)
        graph[b].append(a)

    def walk(i, parent):
        result = []
        while True:
            onward = [j for j in graph[i] if j not in (parent, SIDE_NODE.get(i))]
            if not onward:
                return result
            if len(onward) != 1:
                raise ValueError(f'Main trunk ambiguous at node {i}: {onward}')
            parent, i = i, onward[0]
            result.append(i)

    paths = []
    for i in (940, 945):
        if SIDE_NODE[i] not in graph[i]:
            raise ValueError(f'Unexpected side branch at node {i}')
        a, b = [j for j in graph[i] if j != SIDE_NODE[i]]
        path = np.asarray(walk(i, b)[::-1] + [i] + walk(i, a), dtype=int)
        if q[path[0], 1] < q[path[-1], 1]:
            path = path[::-1]
        for j in path:
            if j in SIDE_NODE and SIDE_NODE[j] not in graph[j]:
                raise ValueError(f'Unexpected side branch at node {j}')
        paths.append(path)
    return paths

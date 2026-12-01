"""
Campus route finder.

The campus is a graph: places and junctions are nodes, roads are edges.
Dijkstra's algorithm finds the shortest walking route and NumPy turns
coordinates into distances and compass directions.
"""
import heapq

import numpy as np
import pandas as pd

WALK_METRES_PER_MIN = 80          # normal walking speed, about 4.8 km/h
COMPASS = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]


class CampusGraph:
    def __init__(self, places, edges):
        self.places = places.set_index("id")
        # x, y of every place, as a NumPy array
        self.coords = {pid: np.array([row.x, row.y], dtype=float) for pid, row in self.places.iterrows()}

        # adjacency list: for every place, which places are directly connected and how far
        self.adj = {pid: [] for pid in self.places.index}
        for a, b in edges[["a", "b"]].itertuples(index=False):
            d = float(np.linalg.norm(self.coords[a] - self.coords[b]))   # length of the road
            self.adj[a].append((b, d))
            self.adj[b].append((a, d))

    # ---- shortest path (Dijkstra) ----------------------------------------
    def shortest_path(self, start, goal):
        dist = {start: 0.0}          # best known distance to each place
        prev = {}                    # which place we came from
        heap = [(0.0, start)]        # always pick the closest unvisited place first
        while heap:
            d, node = heapq.heappop(heap)
            if node == goal:
                break
            if d > dist.get(node, np.inf):
                continue
            for nxt, w in self.adj[node]:
                nd = d + w
                if nd < dist.get(nxt, np.inf):
                    dist[nxt] = nd
                    prev[nxt] = node
                    heapq.heappush(heap, (nd, nxt))
        if goal not in dist:
            return None              # no road between the two places
        # walk backwards from goal to start to build the path
        path = [goal]
        while path[-1] != start:
            path.append(prev[path[-1]])
        return path[::-1], dist[goal]

    # ---- directions ------------------------------------------------------
    def bearing_name(self, a, b):
        """Compass direction when walking from place a to place b."""
        dx, dy = self.coords[b] - self.coords[a]
        degrees = (np.degrees(np.arctan2(dx, dy)) + 360) % 360      # 0 = north, 90 = east
        return COMPASS[int((degrees + 22.5) // 45) % 8]

    def name(self, pid):
        return self.places.loc[pid, "name"]

    def steps(self, path):
        """Turn a list of places into readable steps. Straight pieces are merged."""
        legs = []
        for a, b in zip(path[:-1], path[1:]):
            length = float(np.linalg.norm(self.coords[a] - self.coords[b]))
            direction = self.bearing_name(a, b)
            if legs and legs[-1]["direction"] == direction and self.places.loc[a, "type"] == "Junction":
                legs[-1]["metres"] += length
                legs[-1]["to"] = self.name(b)
            else:
                legs.append({"direction": direction, "metres": length, "to": self.name(b)})
        for leg in legs:
            leg["metres"] = int(round(leg["metres"] / 5.0) * 5) or 5
        return legs

    def route(self, start, goal):
        found = self.shortest_path(start, goal)
        if not found:
            return None
        path, metres = found
        return {
            "path": path,
            "metres": int(round(metres)),
            "minutes": max(1, int(round(metres / WALK_METRES_PER_MIN))),
            "steps": self.steps(path),
        }
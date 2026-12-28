from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from geopy.distance import great_circle
from scipy.spatial import cKDTree

Point = Tuple[float, float]


def euclidean_distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def geometric_median(points: Iterable[Point], tol: float = 1e-10, max_iter: int = 1000) -> Point:
    """Weiszfeld algorithm: minimises the sum of Euclidean distances."""
    pts = list(points)
    if not pts:
        raise ValueError("At least one point is required.")

    x = [sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)]

    for _ in range(max_iter):
        distances = [math.hypot(px - x[0], py - x[1]) for px, py in pts]
        if all(d <= tol for d in distances):
            return (x[0], x[1])

        weights = [1.0 / d if d > tol else 0.0 for d in distances]
        total_weight = sum(weights)
        if total_weight == 0.0:
            return (x[0], x[1])

        new_x = [
            sum(weights[i] * pts[i][0] for i in range(len(pts))) / total_weight,
            sum(weights[i] * pts[i][1] for i in range(len(pts))) / total_weight,
        ]

        if math.hypot(new_x[0] - x[0], new_x[1] - x[1]) < tol:
            return (new_x[0], new_x[1])

        x = new_x

    return (x[0], x[1])


def minimax_point(points: Iterable[Point], grid_size: int = 400) -> Point:
    """Approximate the minimax point on the bounding box of the points."""
    pts = list(points)
    if not pts:
        raise ValueError("At least one point is required.")

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    grid_x = [min_x + (max_x - min_x) * i / (grid_size - 1) for i in range(grid_size)]
    grid_y = [min_y + (max_y - min_y) * j / (grid_size - 1) for j in range(grid_size)]

    best_point = None
    best_value = math.inf

    for gx in grid_x:
        for gy in grid_y:
            candidate = (gx, gy)
            max_distance = max(euclidean_distance(candidate, p) for p in pts)
            if max_distance < best_value:
                best_value = max_distance
                best_point = candidate

    if best_point is None:
        raise ValueError("Failed to compute minimax point.")
    return best_point


def route_type_to_mode(route_type: Any) -> str:
    mapping = {
        0: "tram",
        1: "metro",
        2: "train",
        3: "bus",
        4: "ferry",
        5: "cable",
        6: "funicular",
        7: "train",
    }
    try:
        value = int(route_type)
    except (TypeError, ValueError):
        return "pt"
    return mapping.get(value, "pt")


def load_gtfs_data(gtfs_root: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load GTFS stop/route/trip/timetable tables from the feed folders already in the project."""
    gtfs_root = Path(gtfs_root)

    stops_frames: List[pd.DataFrame] = []
    routes_frames: List[pd.DataFrame] = []
    trips_frames: List[pd.DataFrame] = []
    stop_times_frames: List[pd.DataFrame] = []

    for feed_dir in sorted(gtfs_root.iterdir()):
        if not feed_dir.is_dir():
            continue

        for file_name in ("stops.txt", "routes.txt", "trips.txt", "stop_times.txt"):
            path = feed_dir / file_name
            if not path.exists():
                continue

            table = pd.read_csv(path)
            if file_name == "stops.txt":
                stops_frames.append(table)
            elif file_name == "routes.txt":
                routes_frames.append(table)
            elif file_name == "trips.txt":
                trips_frames.append(table)
            elif file_name == "stop_times.txt":
                stop_times_frames.append(table)

    if not stops_frames:
        raise FileNotFoundError(f"No GTFS stop tables found in {gtfs_root}.")

    stops = pd.concat(stops_frames, ignore_index=True)
    routes = pd.concat(routes_frames, ignore_index=True) if routes_frames else pd.DataFrame()
    trips = pd.concat(trips_frames, ignore_index=True) if trips_frames else pd.DataFrame()
    stop_times = pd.concat(stop_times_frames, ignore_index=True) if stop_times_frames else pd.DataFrame()

    return stops, routes, trips, stop_times


def build_public_transport_graph(gtfs_root: str | Path) -> nx.MultiDiGraph:
    """Construct the public transport graph from GTFS feeds using scheduled travel times."""
    stops, routes, trips, stop_times = load_gtfs_data(gtfs_root)
    graph = nx.MultiDiGraph()

    stops = stops.copy()
    stops["stop_id"] = stops["stop_id"].astype(str)
    stops["stop_lat"] = pd.to_numeric(stops["stop_lat"], errors="coerce")
    stops["stop_lon"] = pd.to_numeric(stops["stop_lon"], errors="coerce")
    stops = stops.dropna(subset=["stop_id", "stop_lat", "stop_lon"])

    for _, row in stops.iterrows():
        graph.add_node(
            str(row["stop_id"]),
            lat=float(row["stop_lat"]),
            lon=float(row["stop_lon"]),
            stop_name=str(row.get("stop_name", "")),
            node_type="stop",
        )

    if routes.empty or trips.empty or stop_times.empty:
        return graph

    routes = routes.copy()
    routes["route_id"] = routes["route_id"].astype(str)
    trips = trips.copy()
    trips["trip_id"] = trips["trip_id"].astype(str)
    trips["route_id"] = trips["route_id"].astype(str)
    stop_times = stop_times.copy()
    stop_times["trip_id"] = stop_times["trip_id"].astype(str)
    stop_times["stop_id"] = stop_times["stop_id"].astype(str)
    stop_times["stop_sequence"] = pd.to_numeric(stop_times["stop_sequence"], errors="coerce").fillna(0)

    def to_seconds(value: str) -> float:
        if pd.isna(value):
            return 0.0
        try:
            h, m, s = map(int, str(value).split(":"))
            return h * 3600 + m * 60 + s
        except ValueError:
            return 0.0

    stop_times["arrival_sec"] = stop_times["arrival_time"].apply(to_seconds)
    stop_times["departure_sec"] = stop_times["departure_time"].apply(to_seconds)

    trip_route = trips[["trip_id", "route_id"]].dropna().set_index("trip_id").to_dict()["route_id"]
    route_info = routes[["route_id", "route_type"]].dropna().set_index("route_id").to_dict()["route_type"]

    for trip_id, trip_group in stop_times.groupby("trip_id"):
        ordered = trip_group.sort_values("stop_sequence")
        if len(ordered) < 2:
            continue
        route_id = trip_route.get(trip_id)
        if route_id is None:
            continue
        route_type = route_info.get(route_id, 3)
        mode = route_type_to_mode(route_type)

        for idx in range(len(ordered) - 1):
            current = ordered.iloc[idx]
            nxt = ordered.iloc[idx + 1]
            source = str(current["stop_id"])
            target = str(nxt["stop_id"])
            if source not in graph or target not in graph:
                continue

            travel_time_s = max(float(nxt["arrival_sec"]) - float(current["departure_sec"]), 0.0)
            if travel_time_s <= 0:
                continue

            graph.add_edge(
                source,
                target,
                mode=mode,
                weight=travel_time_s,
                travel_time_s=travel_time_s,
                route_id=str(route_id),
                route_type=int(route_type),
                trip_id=str(trip_id),
                graph_id="gtfs",
            )

    return graph


def add_walking_edges(graph: nx.MultiDiGraph, max_walk_m: float = 800.0, walk_speed_mps: float = 1.4) -> nx.MultiDiGraph:
    """Add walking edges between nearby transport stops to imitate pedestrian mobility."""
    nodes = [n for n, data in graph.nodes(data=True) if "lat" in data and "lon" in data]
    if len(nodes) < 2:
        return graph

    mean_lat = np.mean([graph.nodes[n]["lat"] for n in nodes])
    xs = np.array([graph.nodes[n]["lon"] * math.cos(math.radians(mean_lat)) * 111_000.0 for n in nodes])
    ys = np.array([graph.nodes[n]["lat"] * 111_000.0 for n in nodes])
    coords = np.column_stack([xs, ys])
    tree = cKDTree(coords)

    for i, source in enumerate(nodes):
        neighbours = tree.query_ball_point(coords[i], r=max_walk_m)
        for j in neighbours:
            if i == j:
                continue
            target = nodes[j]
            if source == target:
                continue

            d_m = great_circle(
                (graph.nodes[source]["lat"], graph.nodes[source]["lon"]),
                (graph.nodes[target]["lat"], graph.nodes[target]["lon"]),
            ).meters

            if d_m <= max_walk_m:
                travel_time_s = d_m / walk_speed_mps
                graph.add_edge(
                    source,
                    target,
                    mode="walk",
                    weight=travel_time_s,
                    travel_time_s=travel_time_s,
                    length_m=d_m,
                    graph_id="walk",
                )
                graph.add_edge(
                    target,
                    source,
                    mode="walk",
                    weight=travel_time_s,
                    travel_time_s=travel_time_s,
                    length_m=d_m,
                    graph_id="walk",
                )

    return graph


def build_actual_graph(gtfs_root: str | Path, max_walk_m: float = 800.0, walk_speed_mps: float = 1.4) -> nx.MultiDiGraph:
    """Build the full graph used in the IA: GTFS transport network plus walking connectivity."""
    graph = build_public_transport_graph(gtfs_root)
    graph = add_walking_edges(graph, max_walk_m=max_walk_m, walk_speed_mps=walk_speed_mps)
    return graph


def nearest_stop_id(graph: nx.MultiDiGraph, lat: float, lon: float) -> str:
    """Return the closest graph stop to a latitude/longitude coordinate."""
    candidates = [
        (node, data)
        for node, data in graph.nodes(data=True)
        if "lat" in data and "lon" in data
    ]
    if not candidates:
        raise ValueError("Graph contains no stops.")

    best_node = None
    best_distance = math.inf
    for node, data in candidates:
        d = great_circle((lat, lon), (float(data["lat"]), float(data["lon"]))).meters
        if d < best_distance:
            best_distance = d
            best_node = node
    return str(best_node)


def choose_meeting_place_on_actual_graph(
    graph: nx.MultiDiGraph,
    people: Sequence[Tuple[str, Point]],
) -> Dict[str, Any]:
    """Use Dijkstra on the actual graph to determine the best meeting stop for the given people."""
    if not people:
        raise ValueError("At least one person is required.")

    source_nodes = [nearest_stop_id(graph, lat, lon) for _, (lat, lon) in people]
    distances_by_source = [
        nx.single_source_dijkstra_path_length(graph, source, weight="weight") for source in source_nodes
    ]

    candidates: Dict[str, Dict[str, float]] = {}
    for node in graph.nodes:
        total_cost = 0.0
        max_cost = 0.0
        for distances in distances_by_source:
            if node not in distances:
                continue
            total_cost += distances[node]
            max_cost = max(max_cost, distances[node])
        if total_cost == 0.0 and max_cost == 0.0:
            continue
        candidates[node] = {"total": total_cost, "max": max_cost}

    min_sum_node = min(candidates, key=lambda node: candidates[node]["total"])
    min_max_node = min(candidates, key=lambda node: candidates[node]["max"])

    return {
        "source_nodes": source_nodes,
        "candidates": candidates,
        "min_sum_node": min_sum_node,
        "min_sum_cost": candidates[min_sum_node]["total"],
        "min_max_node": min_max_node,
        "min_max_cost": candidates[min_max_node]["max"],
    }


def run_ia_pipeline() -> Dict[str, Any]:
    """Chain the mathematical demonstration and the actual GTFS transport graph together."""
    friends = [
        ("P1", (1.0, 3.0)),
        ("P2", (2.0, 1.0)),
        ("P3", (3.0, 2.0)),
        ("P4", (4.0, 2.0)),
        ("P5", (1.5, 2.0)),
    ]

    plane_min_sum = geometric_median([point for _, point in friends])
    plane_min_max = minimax_point([point for _, point in friends])

    graph = build_actual_graph(Path(__file__).with_name("gtfs_data"))
    graph_result = choose_meeting_place_on_actual_graph(
        graph,
        [
            ("P1", (0.0, 0.0)),
            ("P2", (0.0, 0.0)),
            ("P3", (0.0, 0.0)),
        ],
    )

    return {
        "plane_min_sum": plane_min_sum,
        "plane_min_max": plane_min_max,
        "graph_nodes": graph.number_of_nodes(),
        "graph_edges": graph.number_of_edges(),
        "graph_result": graph_result,
    }


if __name__ == "__main__":
    result = run_ia_pipeline()
    print("Plane min-sum point:", result["plane_min_sum"])
    print("Plane min-max point:", result["plane_min_max"])
    print("Transport graph nodes:", result["graph_nodes"])
    print("Transport graph edges:", result["graph_edges"])
    print("Best min-sum node:", result["graph_result"]["min_sum_node"])
    print("Best min-sum cost:", result["graph_result"]["min_sum_cost"])
    print("Best min-max node:", result["graph_result"]["min_max_node"])
    print("Best min-max cost:", result["graph_result"]["min_max_cost"])

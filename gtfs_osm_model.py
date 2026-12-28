"""Time-dependent GTFS + OpenStreetMap walking model for the Maths IA.

The model is deliberately explicit: a transit connection can only be used when
its scheduled departure is at or after the traveller's current time. Walking
uses the actual OSM pedestrian graph, not a straight-line approximation.
"""

from __future__ import annotations

import csv
import heapq
import io
import logging
import math
import zipfile
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

Node = tuple[str, str | int]


@dataclass(frozen=True)
class Stop:
    stop_id: str
    name: str
    lat: float
    lon: float


@dataclass(frozen=True)
class TransitConnection:
    from_stop: str
    to_stop: str
    departure: int
    arrival: int
    trip_id: str
    route_id: str


@dataclass(frozen=True)
class Step:
    mode: str
    start: Node
    end: Node
    departure: int
    arrival: int
    path: tuple[Node, ...] = ()
    trip_id: str = ""


@dataclass
class Journey:
    origin: Node
    destination: Node
    departure: int
    arrival: int
    steps: list[Step]


def parse_gtfs_time(value: str) -> int:
    """Convert GTFS HH:MM:SS to seconds; GTFS permits HH >= 24."""
    parts = value.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid GTFS time: {value!r}")
    hour, minute, second = (int(part) for part in parts)
    if hour < 0 or not 0 <= minute < 60 or not 0 <= second < 60:
        raise ValueError(f"Invalid GTFS time: {value!r}")
    return hour * 3600 + minute * 60 + second


def format_time(seconds: int) -> str:
    """Format service-day seconds without wrapping after midnight."""
    hour, remainder = divmod(int(seconds), 3600)
    minute, second = divmod(remainder, 60)
    return f"{hour:02d}:{minute:02d}:{second:02d}"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0088
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    value = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(value))


def _source(root: Path, number: str, member: str) -> io.TextIOBase:
    if root.is_file():
        archive = root
    else:
        directory = root / number
        extracted = directory / member
        if extracted.exists():
            return extracted.open("r", encoding="utf-8-sig", newline="")
        archive = directory / "google_transit.zip"
        if not archive.exists() and (root / "google_transit.zip").exists():
            archive = root / "google_transit.zip"
    archive_file = zipfile.ZipFile(archive)
    return io.TextIOWrapper(archive_file.open(member), encoding="utf-8-sig", newline="")


def _active_services(root: Path, number: str, service_date: date) -> set[str]:
    weekday = service_date.weekday()
    active: set[str] = set()
    with _source(root, number, "calendar.txt") as stream:
        for row in csv.DictReader(stream):
            start = datetime.strptime(row["start_date"], "%Y%m%d").date()
            end = datetime.strptime(row["end_date"], "%Y%m%d").date()
            weekday_column = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")[weekday]
            if start <= service_date <= end and row[weekday_column] == "1":
                active.add(row["service_id"])
    try:
        with _source(root, number, "calendar_dates.txt") as stream:
            for row in csv.DictReader(stream):
                if row["date"] != service_date.strftime("%Y%m%d"):
                    continue
                if row["exception_type"] == "1":
                    active.add(row["service_id"])
                elif row["exception_type"] == "2":
                    active.discard(row["service_id"])
    except (FileNotFoundError, KeyError):
        pass
    return active


def _inside(stop: Stop, bbox: tuple[float, float, float, float] | None) -> bool:
    if bbox is None:
        return True
    west, south, east, north = bbox
    return west <= stop.lon <= east and south <= stop.lat <= north


def load_gtfs_connections(
    root: str | Path,
    service_date: date,
    numbers: Iterable[str] = ("1", "2", "3", "5", "6", "10", "11"),
    bbox: tuple[float, float, float, float] | None = None,
) -> tuple[dict[str, Stop], list[TransitConnection]]:
    """Load active scheduled connections from the supplied GTFS archives.

    `bbox` is `(west, south, east, north)` and reduces the graph to the study
    area. Connections remain timetable-based; they are not converted to a
    minimum static edge duration.
    """
    root = Path(root)
    if root.is_file() or (root / "google_transit.zip").exists():
        numbers = ("root",)
    stops: dict[str, Stop] = {}
    connections: list[TransitConnection] = []
    for number in numbers:
        logger.info("Loading GTFS feed %s", number)
        try:
            with _source(root, number, "stops.txt") as stream:
                for row in csv.DictReader(stream):
                    if row.get("location_type", "0") not in ("", "0"):
                        continue
                    stop = Stop(row["stop_id"], row["stop_name"], float(row["stop_lat"]), float(row["stop_lon"]))
                    if _inside(stop, bbox):
                        stops[stop.stop_id] = stop
            services = _active_services(root, number, service_date)
            if not services:
                logger.info("Feed %s has no active service on %s", number, service_date)
                continue
            with _source(root, number, "trips.txt") as stream:
                trips = {row["trip_id"]: row for row in csv.DictReader(stream) if row["service_id"] in services}
            with _source(root, number, "stop_times.txt") as stream:
                previous_trip = ""
                previous_row: dict[str, str] | None = None
                for row in csv.DictReader(stream):
                    trip_id = row["trip_id"]
                    if trip_id not in trips:
                        continue
                    if trip_id != previous_trip:
                        previous_trip, previous_row = trip_id, None
                    if previous_row is not None and previous_row["stop_id"] in stops and row["stop_id"] in stops:
                        departure = parse_gtfs_time(previous_row["departure_time"])
                        arrival = parse_gtfs_time(row["arrival_time"])
                        if arrival < departure:
                            raise ValueError(f"Non-monotonic trip times in {trip_id}")
                        connections.append(TransitConnection(previous_row["stop_id"], row["stop_id"], departure, arrival, trip_id, trips[trip_id]["route_id"]))
                    previous_row = row
        except FileNotFoundError:
            logger.warning("GTFS feed %s is missing a required file", number)
            continue
    connections.sort(key=lambda item: (item.departure, item.trip_id, item.from_stop, item.to_stop))
    logger.info("Loaded %d stops and %d scheduled connections", len(stops), len(connections))
    return stops, connections


def download_pedestrian_graph(
    bbox: tuple[float, float, float, float],
    cache_path: str | Path,
    network_type: str = "walk",
) -> Any:
    """Download and cache the OSM pedestrian graph using OSMnx.

    OSMnx is imported only when this function is called, so the parsing and
    GTFS tests remain usable without a network connection.
    """
    import osmnx as ox

    cache_path = Path(cache_path)
    if cache_path.exists():
        logger.info("Loading cached pedestrian graph from %s", cache_path)
        return ox.load_graphml(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading OSM pedestrian graph for bbox %s", bbox)
    west, south, east, north = bbox
    graph = ox.graph_from_bbox((west, south, east, north), network_type=network_type, simplify=True, retain_all=False)
    graph = ox.project_graph(graph, to_crs="EPSG:4326")
    ox.save_graphml(graph, cache_path)
    logger.info("Saved pedestrian graph with %d nodes and %d edges to %s", graph.number_of_nodes(), graph.number_of_edges(), cache_path)
    return graph


def _walk_graph(graph: Any, speed_kmh: float) -> tuple[dict[Node, list[tuple[Node, int, tuple[Node, ...]]]], dict[Node, tuple[float, float]]]:
    adjacency: dict[Node, list[tuple[Node, int, tuple[Node, ...]]]] = {}
    coords: dict[Node, tuple[float, float]] = {}
    for node, data in graph.nodes(data=True):
        key = ("osm", node)
        coords[key] = (float(data["y"]), float(data["x"]))
    for start, end, data in graph.edges(data=True):
        length = float(data.get("length", 0.0))
        duration = max(1, round(length / (speed_kmh * 1000 / 3600)))
        first, second = ("osm", start), ("osm", end)
        adjacency.setdefault(first, []).append((second, duration, (first, second)))
    return adjacency, coords


def nearest_osm_node(graph: Any, lat: float, lon: float) -> Node:
    nearest = min(
        graph.nodes,
        key=lambda node: haversine_km(lat, lon, float(graph.nodes[node]["y"]), float(graph.nodes[node]["x"])),
    )
    return ("osm", nearest)


class MultimodalNetwork:
    """Combined OSM walking graph and scheduled GTFS connections."""

    def __init__(self, graph: Any, stops: dict[str, Stop], connections: list[TransitConnection], walk_speed_kmh: float = 5.0):
        logger.info("Building multimodal graph from %d OSM nodes, %d stops, and %d transit connections", graph.number_of_nodes(), len(stops), len(connections))
        self.walk, self.coords = _walk_graph(graph, walk_speed_kmh)
        self.stops = stops
        self.transit: dict[Node, list[TransitConnection]] = {}
        self.stop_nodes: dict[str, Node] = {}
        for stop_id, stop in stops.items():
            node = ("stop", stop_id)
            self.stop_nodes[stop_id] = node
            self.coords[node] = (stop.lat, stop.lon)
        for connection in connections:
            self.transit.setdefault(self.stop_nodes[connection.from_stop], []).append(connection)
        for stop_id, stop in stops.items():
            stop_node = self.stop_nodes[stop_id]
            osm_node = nearest_osm_node(graph, stop.lat, stop.lon)
            seconds = max(1, round(haversine_km(stop.lat, stop.lon, *self.coords[osm_node]) / (walk_speed_kmh / 60)))
            self.walk.setdefault(stop_node, []).append((osm_node, seconds, (stop_node, osm_node)))
            self.walk.setdefault(osm_node, []).append((stop_node, seconds, (osm_node, stop_node)))
        for edges in self.transit.values():
            edges.sort(key=lambda item: (item.departure, item.trip_id, item.to_stop))
        logger.info("Multimodal graph ready: %d walking nodes and %d transit origin nodes", len(self.walk), len(self.transit))

    def earliest_arrival(self, origin: Node, destination: Node, start_time: int) -> Journey | None:
        distances, previous = self.earliest_arrivals(origin, start_time)
        if destination not in distances:
            return None
        return self._journey_from_search(origin, destination, start_time, distances, previous)

    def earliest_arrivals(self, origin: Node, start_time: int) -> tuple[dict[Node, int], dict[Node, Step]]:
        """Run one time-dependent Dijkstra search from ``origin``."""
        logger.debug("Starting earliest-arrival search from %s at %d", origin, start_time)
        distances = {origin: start_time}
        previous: dict[Node, Step] = {}
        queue = [(start_time, origin)]
        while queue:
            current_time, node = heapq.heappop(queue)
            if current_time != distances.get(node):
                continue
            for neighbour, duration, path in self.walk.get(node, []):
                arrival = current_time + duration
                if arrival < distances.get(neighbour, math.inf):
                    distances[neighbour] = arrival
                    previous[neighbour] = Step("walk", node, neighbour, current_time, arrival, path)
                    heapq.heappush(queue, (arrival, neighbour))
            for connection in self.transit.get(node, []):
                if connection.departure < current_time:
                    continue
                neighbour = self.stop_nodes[connection.to_stop]
                arrival = connection.arrival
                if arrival < distances.get(neighbour, math.inf):
                    distances[neighbour] = arrival
                    previous[neighbour] = Step("transit", node, neighbour, connection.departure, arrival, (node, neighbour), connection.trip_id)
                    heapq.heappush(queue, (arrival, neighbour))
        logger.debug("Search from %s reached %d nodes", origin, len(distances))
        return distances, previous

    def _journey_from_search(self, origin: Node, destination: Node, start_time: int, distances: dict[Node, int], previous: dict[Node, Step]) -> Journey:
        steps: list[Step] = []
        node = destination
        while node != origin:
            step = previous[node]
            steps.append(step)
            node = step.start
        steps.reverse()
        return Journey(origin, destination, start_time, distances[destination], steps)


CITY_CONFIG = {
    "city1": {
        "bbox": (0.0, 0.0, 0.0, 0.0),
        "gtfs_root": "../gtfs_data",
        "date": "2026-08-01",
        "origins": {
            "Person1": (0.0, 0.0),
            "Person2": (0.0, 0.0),
            "Person3": (0.0, 0.0),
            "Person4": (0.0, 0.0),
            "Person5": (0.0, 0.0),
        },
    },
    "city2": {
        "bbox": (0.0, 0.0, 0.0, 0.0),
        "gtfs_root": "../gtfs_data/city2/placeholder.zip",
        "date": "2026-08-21",
        "origins": {
            "Person1": (0.0, 0.0),
            "Person2": (0.0, 0.0),
            "Person3": (0.0, 0.0),
            "Person4": (0.0, 0.0),
            "Person5": (0.0, 0.0),
        },
    },
}


def city_config(city: str) -> dict[str, Any]:
    try:
        return CITY_CONFIG[city]
    except KeyError as error:
        raise ValueError(f"Unknown city {city!r}; choose from {sorted(CITY_CONFIG)}") from error


def origin_points(city: str = "city1") -> dict[str, tuple[float, float]]:
    return dict(city_config(city)["origins"])


def journey_component_seconds(journey: Journey) -> dict[str, int]:
    result = {"elapsed": journey.arrival - journey.departure, "walking": 0, "waiting": 0, "transit": 0}
    previous_arrival = journey.departure
    for step in journey.steps:
        if step.mode == "walk":
            result["walking"] += step.arrival - step.departure
        else:
            result["waiting"] += max(0, step.departure - previous_arrival)
            result["transit"] += step.arrival - step.departure
        previous_arrival = step.arrival
    return result
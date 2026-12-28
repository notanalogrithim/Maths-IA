"""Find min-max and min-sum scheduled meeting points and create IA figures."""

from __future__ import annotations

import argparse
import csv
import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from gtfs_osm_model import MultimodalNetwork, city_config, format_time, journey_component_seconds, origin_points

logger = logging.getLogger(__name__)


@dataclass
class Result:
    candidate: str
    lat: float
    lon: float
    journeys: dict[str, Any]
    common_arrival: int
    objective: tuple[int, int, str]


def solve_meeting_points(network: MultimodalNetwork, origins: dict[str, Any], candidates: dict[str, Any], availability: dict[str, int]) -> tuple[Result, Result]:
    logger.info("Running one routing search for each of %d people", len(origins))
    searches = {}
    for person, origin in sorted(origins.items()):
        searches[person] = network.earliest_arrivals(origin, availability[person])
        logger.info("Search complete for %s: reached %d nodes", person, len(searches[person][0]))
    results: list[Result] = []
    for name, candidate in sorted(candidates.items()):
        journeys = {}
        for person, origin in sorted(origins.items()):
            distances, previous = searches[person]
            if candidate[0] not in distances:
                break
            journey = network._journey_from_search(origin, candidate[0], availability[person], distances, previous)
            journeys[person] = journey
        if len(journeys) != len(origins):
            continue
        common = max(journey.arrival for journey in journeys.values())
        total_elapsed = sum(journey.arrival - journey.departure for journey in journeys.values())
        results.append(Result(name, candidate[1], candidate[2], journeys, common, (common, total_elapsed, name)))
    logger.info("Evaluated %d reachable meeting-point candidates", len(results))
    if not results:
        raise RuntimeError("No candidate can be reached by every person on the selected service date.")
    min_max = min(results, key=lambda result: result.objective)
    min_sum = min(results, key=lambda result: (sum(j.arrival - j.departure for j in result.journeys.values()), result.common_arrival, result.candidate))
    return min_max, min_sum


def write_table(path: Path, result: Result) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["person", "candidate", "departure", "arrival", "elapsed_minutes", "walking_minutes", "waiting_minutes", "transit_minutes"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for person, journey in sorted(result.journeys.items()):
            components = journey_component_seconds(journey)
            writer.writerow({"person": person, "candidate": result.candidate, "departure": format_time(journey.departure), "arrival": format_time(journey.arrival), "elapsed_minutes": round(components["elapsed"] / 60, 1), "walking_minutes": round(components["walking"] / 60, 1), "waiting_minutes": round(components["waiting"] / 60, 1), "transit_minutes": round(components["transit"] / 60, 1)})


def make_ia_graph(path: Path, result: Result, network_graph: Any, model: MultimodalNetwork, origins: dict[str, Any], objective: str, service_date: date) -> None:
    """Create one clearly labelled IA route graph for an optimisation result."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    fig, ax = plt.subplots(figsize=(10, 8))
    background_segments = []
    for start, end, data in network_graph.edges(data=True):
        a, b = network_graph.nodes[start], network_graph.nodes[end]
        background_segments.append(((a["x"], a["y"]), (b["x"], b["y"])))
    ax.add_collection(LineCollection(background_segments, colors="#d9d9d9", linewidths=0.25, zorder=1))
    colours = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
    for colour, (person, journey) in zip(colours, sorted(result.journeys.items())):
        xs, ys = [], []
        for step in journey.steps:
            for node in step.path:
                lat, lon = model.coords[node]
                xs.append(lon)
                ys.append(lat)
        if xs:
            ax.plot(xs, ys, color=colour, linewidth=2, label=f"{person} ({(journey.arrival - journey.departure) / 60:.1f} min)", zorder=3)
        lat, lon = model.coords[origins[person]]
        ax.scatter(lon, lat, color=colour, s=35, zorder=4)
    omp_name = model.stops[result.candidate].name
    ax.scatter(result.lon, result.lat, marker="*", color="black", s=180, label="OMP", zorder=5)
    ax.set_title(objective.lower())
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(fontsize=8)
    ax.set_aspect("equal")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING"), default="INFO")
    parser.add_argument("--city", choices=("city1", "city2"), default="city2")
    parser.add_argument("--date", help="GTFS service date; defaults to the configured date for the selected city")
    parser.add_argument("--osm-graph", type=Path, help="Cached GraphML pedestrian network")
    parser.add_argument("--gtfs-root", type=Path, help="GTFS directory or zip; defaults to the selected city's data")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s: %(message)s")
    from gtfs_osm_model import download_pedestrian_graph, load_gtfs_connections, nearest_osm_node

    config = city_config(args.city)
    study_bbox = config["bbox"]
    service_date = date.fromisoformat(args.date or config["date"])
    osm_graph_path = args.osm_graph or Path("data") / f"{args.city}_walk.graphml"
    gtfs_root = args.gtfs_root or Path(config["gtfs_root"])
    logger.info("Starting meeting-point analysis for %s", service_date)
    stops, connections = load_gtfs_connections(gtfs_root, service_date, bbox=study_bbox)
    graph = download_pedestrian_graph(study_bbox, osm_graph_path)
    network = MultimodalNetwork(graph, stops, connections)
    centres = origin_points(args.city)
    origins = {name: nearest_osm_node(graph, lat, lon) for name, (lat, lon) in centres.items()}
    candidates = {stop.stop_id: (network.stop_nodes[stop.stop_id], stop.lat, stop.lon) for stop in stops.values()}
    availability = {name: 10 * 3600 for name in origins}
    min_max, min_sum = solve_meeting_points(network, origins, candidates, availability)
    for label, result in (("MIN-MAX", min_max), ("MIN-SUM", min_sum)):
        logger.info("Writing %s outputs for candidate %s", label, result.candidate)
        print(f"{label}: {result.candidate} at {format_time(result.common_arrival)}")
        prefix = f"{args.city}_"
        write_table(args.output / f"{prefix}{label.lower()}_travel_times.csv", result)
        make_ia_graph(args.output / f"{prefix}{label.lower()}_routes.png", result, graph, network, origins, label, service_date)
    logger.info("Analysis complete; outputs written to %s", args.output)


if __name__ == "__main__":
    main()

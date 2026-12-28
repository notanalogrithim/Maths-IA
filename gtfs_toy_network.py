"""Download OSM street networks for the City1 and City2 demonstrations."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from gtfs_osm_model import CITY_CONFIG, download_pedestrian_graph


CITY_BBOXES = {city: config["bbox"] for city, config in CITY_CONFIG.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache a walkable OSM graph for an IA city study area.")
    parser.add_argument("--city", choices=("city1", "city2", "all"), default="city2")
    parser.add_argument("--output", type=Path, help="GraphML output; defaults to data/<city>_walk.graphml")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING"), default="INFO")
    args = parser.parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s: %(message)s")
    cities = CITY_BBOXES if args.city == "all" else {args.city: CITY_BBOXES[args.city]}
    for city, bbox in cities.items():
        output = args.output or Path("data") / f"{city}_walk.graphml"
        if args.output and len(cities) > 1:
            output = args.output.parent / f"{city}_{args.output.name}"
        graph = download_pedestrian_graph(bbox, output)
        print(f"{city}: saved {graph.number_of_nodes()} pedestrian nodes and {graph.number_of_edges()} edges to {output}")


if __name__ == "__main__":
    main()

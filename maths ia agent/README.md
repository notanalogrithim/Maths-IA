# Scheduled meeting-point analysis

The Cartesian calculation is intentionally not included here because it has
already been completed separately. This project calculates the five-person
public-transport and pedestrian-network problem.

## City demonstrations and date limitation

The project supports both **City1** and **City2**. City2 uses the official
PLACEHOLDER GTFS archive and an OpenStreetMap pedestrian network.
Its configured demonstration date is **21 August 2026**; update this date when
the rolling 30-day feed is refreshed.

The supplied GTFS archives contain service calendars ending on **2 August
2026**. They therefore cannot prove a timetable for **Saturday 22 August
2026**. The default demonstration date is **Saturday 1 August 2026**, the last
Saturday covered by the feed. To analyse 22 August, replace the feed with a
version whose calendar includes that date and run the same command with
`--date 2026-08-22`.

## Method

- Origins are documented origin approximations for Person1,
  Person2, Person3, Person4, and Person5.
- Transit is schedule-aware: a connection is usable only after its departure
  time, so waiting and transfers are included.
- Walking uses the OSMnx pedestrian graph at 5 km/h.
- Candidate meeting points are GTFS stops connected to the pedestrian graph.
- The min-max result minimises the latest arrival time.
- The min-sum result minimises the sum of elapsed journey durations.
- Each result produces a CSV table and a PNG map with the OSM network in the
  background and reconstructed walking/transit route lines.

## Commands

First cache each OSM pedestrian network. These are large Overpass requests and
should be run only once per city:

```text
/opt/homebrew/bin/python3 5_gtfs_toy_network.py --city city1
/opt/homebrew/bin/python3 5_gtfs_toy_network.py --city city2
```

Then run the analysis:

```text
/opt/homebrew/bin/python3 4_optimal_meeting_point.py --city city1
/opt/homebrew/bin/python3 4_optimal_meeting_point.py --city city2
```

Outputs are written to `outputs/`:

- `<city>_min-max_routes.png`
- `<city>_min-sum_routes.png`
- `<city>_min-max_travel_times.csv`
- `<city>_min-sum_travel_times.csv`

The City2 archive should be stored at
`../gtfs_data/city2/placeholder.zip`, or passed explicitly with `--gtfs-root`.
The archive is published by PLACEHOLDER; the road and pedestrian
network is downloaded from OpenStreetMap through OSMnx.

The line plots show the actual OSM walking portions and the stop-to-stop
transit portions of each selected journey. Transit shape geometry is not
silently invented when the feed does not provide a shape for a reconstructed
journey.
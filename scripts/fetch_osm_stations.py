#!/usr/bin/env python3
"""Fetch OSM railway stations and halts in Poland (Overpass), cached as JSON.

The raw response is cached; ``grzybki.rail.stations.load_stations`` reads it.
Stations mapped as areas or relations are reduced to their centre point.

Attribution: © OpenStreetMap contributors, ODbL 1.0.
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_COUNTRY = "PL"
DEFAULT_ENDPOINT = "https://overpass-api.de/api/interpreter"
ATTRIBUTION = "© OpenStreetMap contributors, ODbL 1.0"


# Poland's bounding box (south, west, north, east); cheaper for Overpass than
# an area query, but also returns stations just across the border.
POLAND_BBOX = (49.0, 14.1, 54.9, 24.2)


def build_query(
    timeout: int,
    country: str = DEFAULT_COUNTRY,
    bbox: tuple[float, float, float, float] | None = None,
) -> str:
    selector = 'nwr["railway"~"^(station|halt)$"]'
    if bbox is not None:
        south, west, north, east = bbox
        return (
            f"[out:json][timeout:{timeout}];"
            f"{selector}({south},{west},{north},{east});"
            "out center tags;"
        )
    return (
        f"[out:json][timeout:{timeout}];"
        f'area["ISO3166-1"="{country}"][admin_level=2]->.region;'
        f"{selector}(area.region);"
        "out center tags;"
    )


def fetch(endpoint: str, query: str, timeout: int) -> dict[str, Any]:
    data = urllib.parse.urlencode({"data": query}).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=data,
        headers={"User-Agent": "grzybki/0.1 (rail network research)"},
    )
    with urllib.request.urlopen(request, timeout=timeout + 30) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--country", default=DEFAULT_COUNTRY)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument(
        "--bbox",
        action="store_true",
        help="query Poland's bounding box instead of the country area (faster; "
        "includes some stations across the border)",
    )
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument(
        "--cache", type=Path, default=Path("data/reference/osm_stations_poland.json")
    )
    parser.add_argument("--force", action="store_true", help="re-download")
    args = parser.parse_args()

    if args.cache.exists() and not args.force:
        print(f"{args.cache} exists; use --force to re-download")
        return
    query = build_query(args.timeout, args.country, POLAND_BBOX if args.bbox else None)
    payload = fetch(args.endpoint, query, args.timeout)
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    with args.cache.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)
        handle.write("\n")
    print(f"wrote {len(payload.get('elements', []))} stations/halts to {args.cache}")
    print(ATTRIBUTION)


if __name__ == "__main__":
    main()

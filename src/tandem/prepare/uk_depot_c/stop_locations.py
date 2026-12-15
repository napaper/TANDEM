"""
Location class of the away stops of Depot C (UK) from OpenStreetMap, for the motorway-only sensitivity (review 2, M6).

The German telematics carry flags per stop (rest_area, service_area_fuel, industrial_area) from the TUM database, and
bev_log_builder.stop_location_classes maps rest_area or service_area_fuel to the class 'motorway'. The telematics
data of Depot C has no such flags, so this module derives the two motorway flags from public
OpenStreetMap features:

    service_area_fuel  stop inside a feature tagged highway=services (motorway service area), or within
                       TOLERANCE_M of it
    rest_area          stop inside a feature tagged highway=rest_area, or within TOLERANCE_M of it

Areas (closed ways, multipolygon relations) count by distance to their outline, open ways and nodes by distance to the
geometry. The feature file is a public Overpass export of all GB features with these two tags (no stop coordinate leaves
the machine): data/uk/osm/gb_services_rest_areas_geom.json, query in data/uk/osm/README.txt.
Distances in a local equirectangular projection around the stop latitude (error well below 1 m at these distances).

TOLERANCE_M is an assumption of this sensitivity, not a sourced parameter: a parked truck stands on the lorry park of a
service area, whose OSM outline does not always include it. It is reported in the log check file and in the manuscript.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.strtree import STRtree

TOLERANCE_M = 150.0
TAG_TO_FLAG = {"services": "service_area_fuel", "rest_area": "rest_area"}
_M_PER_DEG_LAT = 111_320.0


def _project(lat, lon, lat0: float) -> Tuple[np.ndarray, np.ndarray]:
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    return lon * _M_PER_DEG_LAT * math.cos(math.radians(lat0)), lat * _M_PER_DEG_LAT


class StopClassifier:
    """Callable (lat, lon) -> {'rest_area': bool, 'service_area_fuel': bool} for one stop."""

    def __init__(self, osm_json: Path, tolerance_m: float = TOLERANCE_M, lat0: float = 54.0):
        self.tolerance_m = float(tolerance_m)
        self.lat0 = float(lat0)
        data = json.loads(Path(osm_json).read_text(encoding="utf-8"))
        geoms, flags = [], []
        for el in data["elements"]:
            flag = TAG_TO_FLAG.get(el.get("tags", {}).get("highway"))
            if flag is None:
                continue
            for g in self._geometries(el):
                geoms.append(g)
                flags.append(flag)
        if not geoms:
            raise ValueError(f"{osm_json}: no highway=services or highway=rest_area feature")
        self.geoms, self.flags = geoms, flags
        self.tree = STRtree(geoms)
        self.n_features = {f: flags.count(f) for f in set(flags)}

    def _xy(self, pts):
        x, y = _project([p["lat"] for p in pts], [p["lon"] for p in pts], self.lat0)
        return list(zip(x, y))

    def _geometries(self, el):
        if el["type"] == "node":
            x, y = _project([el["lat"]], [el["lon"]], self.lat0)
            return [Point(x[0], y[0])]
        if el["type"] == "way" and el.get("geometry"):
            xy = self._xy(el["geometry"])
            if len(xy) >= 4 and xy[0] == xy[-1]:
                return [Polygon(xy)]
            return [LineString(xy)] if len(xy) >= 2 else [Point(*xy[0])]
        if el["type"] == "relation":
            out = []
            for m in el.get("members", []):
                if m.get("geometry"):
                    xy = self._xy(m["geometry"])
                    out.append(
                        Polygon(xy)
                        if len(xy) >= 4 and xy[0] == xy[-1]
                        else (LineString(xy) if len(xy) >= 2 else Point(*xy[0]))
                    )
            return out
        return []

    def __call__(self, lat: float, lon: float) -> Dict[str, bool]:
        """Flags of the stop at (lat, lon): True for each class with a feature within tolerance_m.

        A stop without finite coordinates gets both flags False.
        """
        out = {"rest_area": False, "service_area_fuel": False}
        if lat is None or lon is None or not np.isfinite(lat) or not np.isfinite(lon):
            return out
        x, y = _project([lat], [lon], self.lat0)
        p = Point(x[0], y[0])
        for i in self.tree.query(p.buffer(self.tolerance_m)):
            if self.geoms[i].distance(p) <= self.tolerance_m:
                out[self.flags[i]] = True
        return out

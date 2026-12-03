"""Geodesy helpers for GPS processing: distances, local metric projection, polygons, polylines.

All public functions take [lat, lon] in degrees. For geometry we project to a local
East-North plane in metres around a reference point (equirectangular), which is accurate to
well under 1 m over the few-kilometre areas a surveillance site covers.
"""
import math

EARTH_R = 6_371_008.8  # mean Earth radius, metres


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R * math.asin(min(1.0, math.sqrt(a)))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360) % 360


class LocalFrame:
    """Equirectangular projection around (lat0, lon0): degrees <-> metres east/north."""

    def __init__(self, lat0: float, lon0: float) -> None:
        self.lat0, self.lon0 = lat0, lon0
        self.kx = math.radians(1) * EARTH_R * math.cos(math.radians(lat0))
        self.ky = math.radians(1) * EARTH_R

    def to_xy(self, lat: float, lon: float) -> tuple[float, float]:
        return (lon - self.lon0) * self.kx, (lat - self.lat0) * self.ky

    def to_latlon(self, x: float, y: float) -> tuple[float, float]:
        return self.lat0 + y / self.ky, self.lon0 + x / self.kx


def point_in_polygon(lat: float, lon: float, polygon: list[list[float]]) -> bool:
    """Ray casting on [lat, lon] pairs."""
    inside = False
    n = len(polygon)
    for i in range(n):
        y1, x1 = polygon[i]
        y2, x2 = polygon[(i + 1) % n]
        if (y1 > lat) != (y2 > lat) and lon < (x2 - x1) * (lat - y1) / (y2 - y1 + 1e-12) + x1:
            inside = not inside
    return inside


def _seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> tuple[float, float]:
    """Distance from P to segment AB, and the projection parameter t in [0, 1]."""
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy)), t


def distance_to_polyline_m(lat: float, lon: float, line: list[list[float]], closed: bool = False) -> tuple[float, float]:
    """Shortest distance (m) from a point to a polyline, and the along-track progress (m) of the closest point."""
    if not line:
        return math.inf, 0.0
    f = LocalFrame(lat, lon)
    pts = [f.to_xy(a, b) for a, b in line]
    if closed and len(pts) > 2:
        pts.append(pts[0])
    if len(pts) == 1:
        return math.hypot(*pts[0]), 0.0
    best, best_along, along = math.inf, 0.0, 0.0
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        d, t = _seg_dist(0.0, 0.0, ax, ay, bx, by)
        seg = math.hypot(bx - ax, by - ay)
        if d < best:
            best, best_along = d, along + t * seg
        along += seg
    return best, best_along


def polyline_length_m(line: list[list[float]]) -> float:
    return sum(haversine_m(a[0], a[1], b[0], b[1]) for a, b in zip(line, line[1:]))


def zone_distance_m(lat: float, lon: float, polygon: list[list[float]] | None,
                    center: list[float] | None = None, radius_m: float | None = None) -> float:
    """Signed distance to a zone boundary: negative inside, positive outside (metres).

    A zone is either a circle (center + radius_m) or a polygon.
    """
    if center and radius_m:
        return haversine_m(lat, lon, center[0], center[1]) - radius_m
    if not polygon or len(polygon) < 3:
        return math.inf
    d, _ = distance_to_polyline_m(lat, lon, polygon, closed=True)
    return -d if point_in_polygon(lat, lon, polygon) else d

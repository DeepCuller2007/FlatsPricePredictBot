from __future__ import annotations

from math import asin, cos, radians, sin, sqrt

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1_rad = radians(lat1)
    lat2_rad = radians(lat2)
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)

    a = sin(dlat / 2) ** 2 + cos(lat1_rad) * cos(lat2_rad) * sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * asin(sqrt(a))


def distance_to_ring_km(distance_to_center_km: float, ring_radius_km: float) -> float:
    return abs(distance_to_center_km - ring_radius_km)


def inside_ring(distance_to_center_km: float, ring_radius_km: float) -> int:
    return int(distance_to_center_km <= ring_radius_km)

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

import numpy as np

from config import Settings
from ml.geocoding import geocode
from ml.geo_features import distance_to_ring_km, haversine_km, inside_ring

TE_COLUMNS = ("district", "settlement", "metro_station", "housing_type", "house_type", "parking", "lifts_info")


def _safe_float(value: Any, default: float = np.nan) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    if denominator in (0, 0.0) or math.isnan(denominator):
        return default
    return numerator / denominator


def _inv_distance(value: float) -> float:
    if math.isnan(value):
        return 0.0
    return 1.0 / (1.0 + value)


def _text_features(description: str) -> dict[str, int]:
    clean_description = (description or "").strip()
    return {
        "description_len": len(clean_description),
        "description_words": len(clean_description.split()) if clean_description else 0,
        "has_description": int(bool(clean_description)),
    }


def _normalize_parking_for_model(value: str) -> str:
    lower = (value or "").strip().lower().replace("ё", "е")
    if lower == "да":
        return "наземная"
    if lower == "нет":
        return "нет"
    return ""


def _normalize_lifts_for_model(value: str) -> str:
    lower = (value or "").strip().lower().replace("ё", "е")
    if lower == "да":
        return "1 пассажирский"
    if lower == "нет":
        return "нет"
    return ""


def _target_encode(features: dict[str, Any], artifacts: dict[str, Any]) -> None:
    te_maps: dict[str, dict[Any, float]] = artifacts.get("te_maps", {})
    global_mean = float(artifacts.get("te_global_mean", 0.0))

    for column in TE_COLUMNS:
        mapping = te_maps.get(column, {})
        raw_value = features.get(column, "")
        encoded = mapping.get(raw_value, global_mean)
        features[f"te_{column}"] = float(encoded)


def _fill_missing_feature_columns(features: dict[str, Any], artifacts: dict[str, Any]) -> dict[str, Any]:
    result = dict(features)
    for column in artifacts.get("features", []):
        if column in result:
            continue
        if column in artifacts.get("cat_features", []):
            result[column] = "missing"
        else:
            result[column] = np.nan
    return result


async def build_features(user_input: dict[str, Any], artifacts: dict[str, Any], settings: Settings) -> dict[str, Any]:
    address_query = user_input["address"]
    if "москва" not in address_query.lower():
        address_query = "Москва, " + address_query

    flat_geo = await geocode(address_query, settings.yandex_geocoder_api_key, settings.request_timeout_sec)
    metro_geo = await geocode(
        "Москва, метро " + user_input["metro_station"],
        settings.yandex_geocoder_api_key,
        settings.request_timeout_sec,
    )

    geo_constants = artifacts.get("geo_constants", {})
    center_lat = float(geo_constants.get("moscow_center_lat", 55.7558))
    center_lon = float(geo_constants.get("moscow_center_lon", 37.6173))
    garden_radius = float(geo_constants.get("garden_ring_radius_km", 3.5))
    ttk_radius = float(geo_constants.get("ttk_radius_km", 7.5))
    mkad_radius = float(geo_constants.get("mkad_radius_km", 18.0))

    area_m2 = _safe_float(user_input.get("area_m2"))
    rooms = _safe_float(user_input.get("rooms"))
    floor = _safe_float(user_input.get("floor"))
    floors_total = _safe_float(user_input.get("floors_total"))
    build_year = _safe_float(user_input.get("build_year"))

    flat_to_metro_km = haversine_km(flat_geo.lat, flat_geo.lon, metro_geo.lat, metro_geo.lon)
    flat_dist_to_center_km = haversine_km(flat_geo.lat, flat_geo.lon, center_lat, center_lon)
    flat_dist_to_garden_ring_km = distance_to_ring_km(flat_dist_to_center_km, garden_radius)
    flat_dist_to_ttk_km = distance_to_ring_km(flat_dist_to_center_km, ttk_radius)
    flat_dist_to_mkad_approx_km = distance_to_ring_km(flat_dist_to_center_km, mkad_radius)

    current_year = datetime.now().year
    building_age = current_year - build_year if not math.isnan(build_year) else np.nan
    description = user_input.get("description") or ""

    features: dict[str, Any] = {
        "area_m2": area_m2,
        "rooms": rooms,
        "floor": floor,
        "floors_total": floors_total,
        "build_year": build_year,
        "housing_type": user_input.get("housing_type", ""),
        "house_type": user_input.get("house_type", ""),
        "metro_station": user_input.get("metro_station", ""),
        "parking": _normalize_parking_for_model(user_input.get("parking", "")),
        "lifts_info": _normalize_lifts_for_model(user_input.get("lifts_info", "")),
        "description": description,
        "district": user_input.get("district", ""),
        "settlement": flat_geo.settlement,
        "flat_lat": flat_geo.lat,
        "flat_lon": flat_geo.lon,
        "metro_lat": metro_geo.lat,
        "metro_lon": metro_geo.lon,
        "flat_to_metro_km": flat_to_metro_km,
        "flat_dist_to_center_km": flat_dist_to_center_km,
        "flat_dist_to_garden_ring_km": flat_dist_to_garden_ring_km,
        "flat_dist_to_ttk_km": flat_dist_to_ttk_km,
        "flat_dist_to_mkad_approx_km": flat_dist_to_mkad_approx_km,
        "flat_inside_garden_ring_approx": inside_ring(flat_dist_to_center_km, garden_radius),
        "flat_inside_ttk_approx": inside_ring(flat_dist_to_center_km, ttk_radius),
        "flat_inside_mkad_approx": inside_ring(flat_dist_to_center_km, mkad_radius),
        "log_area_m2": math.log1p(area_m2) if area_m2 > 0 else 0.0,
        "floor_ratio": _safe_div(floor, floors_total),
        "rooms_per_m2": _safe_div(rooms, area_m2),
        "area_per_room": _safe_div(area_m2, rooms),
        "building_age": building_age,
        "log1p_flat_to_metro_km": math.log1p(flat_to_metro_km),
        "inv_flat_to_metro_km": _inv_distance(flat_to_metro_km),
        "log1p_flat_dist_to_center_km": math.log1p(flat_dist_to_center_km),
        "inv_flat_dist_to_center_km": _inv_distance(flat_dist_to_center_km),
        "log1p_flat_dist_to_garden_ring_km": math.log1p(flat_dist_to_garden_ring_km),
        "inv_flat_dist_to_garden_ring_km": _inv_distance(flat_dist_to_garden_ring_km),
        "log1p_flat_dist_to_ttk_km": math.log1p(flat_dist_to_ttk_km),
        "inv_flat_dist_to_ttk_km": _inv_distance(flat_dist_to_ttk_km),
        "log1p_flat_dist_to_mkad_approx_km": math.log1p(flat_dist_to_mkad_approx_km),
        "inv_flat_dist_to_mkad_approx_km": _inv_distance(flat_dist_to_mkad_approx_km),
        "age_x_center": building_age * flat_dist_to_center_km if not math.isnan(building_age) else np.nan,
        "area_x_center": area_m2 * flat_dist_to_center_km,
        "lat_diff_metro": abs(flat_geo.lat - metro_geo.lat),
        "lon_diff_metro": abs(flat_geo.lon - metro_geo.lon),
    }
    features.update(_text_features(description))
    _target_encode(features, artifacts)
    return _fill_missing_feature_columns(features, artifacts)

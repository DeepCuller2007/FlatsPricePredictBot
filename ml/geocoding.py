from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import aiohttp


class GeocodingError(RuntimeError):
    pass


@dataclass(frozen=True)
class GeocodingResult:
    query: str
    lat: float
    lon: float
    settlement: str = ""


async def geocode(query: str, api_key: str, timeout_sec: float = 12.0) -> GeocodingResult:
    if not api_key:
        raise GeocodingError("Yandex Geocoder API key is empty")

    params = {
        "apikey": api_key,
        "geocode": query,
        "format": "json",
        "lang": "ru_RU",
        "results": 1,
    }

    timeout = aiohttp.ClientTimeout(total=timeout_sec)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get("https://geocode-maps.yandex.ru/1.x/", params=params) as response:
            if response.status != 200:
                body = await response.text()
                raise GeocodingError(f"Yandex Geocoder returned HTTP {response.status}: {body[:200]}")
            payload = await response.json()

    return _parse_yandex_response(query, payload)


def _parse_yandex_response(query: str, payload: dict[str, Any]) -> GeocodingResult:
    try:
        members = payload["response"]["GeoObjectCollection"]["featureMember"]
    except KeyError as exc:
        raise GeocodingError("Unexpected Yandex Geocoder response format") from exc

    if not members:
        raise GeocodingError(f"No geocoding result for: {query}")

    geo_object = members[0].get("GeoObject", {})
    pos = geo_object.get("Point", {}).get("pos")
    if not pos:
        raise GeocodingError(f"No coordinates in geocoding result for: {query}")

    try:
        lon_raw, lat_raw = pos.split()
        lon = float(lon_raw)
        lat = float(lat_raw)
    except ValueError as exc:
        raise GeocodingError(f"Invalid coordinates in geocoding result: {pos}") from exc

    return GeocodingResult(query=query, lat=lat, lon=lon, settlement=_extract_settlement(geo_object))


def _extract_settlement(geo_object: dict[str, Any]) -> str:
    metadata = geo_object.get("metaDataProperty", {}).get("GeocoderMetaData", {})
    address = metadata.get("Address", {})
    formatted = str(address.get("formatted", ""))
    components = address.get("Components", [])
    component_names = [str(item.get("name", "")).strip() for item in components]
    candidates = component_names + [part.strip() for part in formatted.split(",")]

    keywords = ("поселение", "деревня", "поселок", "посёлок", "село")
    for name in candidates:
        lower = name.lower().replace("ё", "е")
        if any(keyword.replace("ё", "е") in lower for keyword in keywords):
            normalized = _normalize_settlement_name(name)
            if normalized.lower() not in {"москва", "город москва"}:
                return normalized
    return ""


def _normalize_settlement_name(value: str) -> str:
    value = " ".join(value.replace(",", " ").split())
    lower = value.lower().replace("ё", "е")

    for prefix, suffix in (
        ("поселение ", " поселение"),
        ("деревня ", " деревня"),
        ("поселок ", " поселок"),
        ("посёлок ", " поселок"),
        ("село ", " село"),
    ):
        normalized_prefix = prefix.replace("ё", "е")
        if lower.startswith(normalized_prefix):
            return value[len(prefix):].strip() + suffix
    return value

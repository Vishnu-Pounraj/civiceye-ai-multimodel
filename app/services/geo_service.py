import math
from typing import Optional, Tuple

import httpx

from app.core.config import settings

EARTH_RADIUS_METERS = 6_371_000.0


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two GPS coordinates in meters."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return EARTH_RADIUS_METERS * c


def bounding_box(lat: float, lon: float, radius_meters: float) -> Tuple[float, float, float, float]:
    """Return (min_lat, max_lat, min_lon, max_lon) for SQL pre-filtering."""
    delta_lat = (radius_meters / EARTH_RADIUS_METERS) * (180.0 / math.pi)
    cos_lat = max(math.cos(math.radians(lat)), 1e-6)
    delta_lon = (radius_meters / (EARTH_RADIUS_METERS * cos_lat)) * (180.0 / math.pi)
    return (lat - delta_lat, lat + delta_lat, lon - delta_lon, lon + delta_lon)


def reverse_geocode(lat: Optional[float], lon: Optional[float]) -> Tuple[Optional[str], Optional[str]]:
    """Reverse geocode via OpenStreetMap Nominatim with graceful offline fallback."""
    if lat is None or lon is None:
        return None, None

    fallback_address = f"{lat:.6f}, {lon:.6f}"
    if not settings.ENABLE_REVERSE_GEOCODING:
        return fallback_address, None

    url = "https://nominatim.openstreetmap.org/reverse"
    params = {"lat": lat, "lon": lon, "format": "jsonv2", "zoom": 16}
    headers = {"User-Agent": "CivicEyeAI-CollegeProject/1.0"}

    try:
        with httpx.Client(timeout=settings.GEOCODE_TIMEOUT_SEC) as client:
            resp = client.get(url, params=params, headers=headers)
            if resp.status_code != 200:
                return fallback_address, None
            data = resp.json()
            address_text = data.get("display_name") or fallback_address
            addr_parts = data.get("address") or {}
            ward = (
                addr_parts.get("suburb")
                or addr_parts.get("neighbourhood")
                or addr_parts.get("city_district")
                or addr_parts.get("town")
                or addr_parts.get("city")
            )
            return address_text[:255], (str(ward)[:100] if ward else None)
    except Exception:
        return fallback_address, None

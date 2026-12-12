"""Places on a map: a small built-in gazetteer, and boundary shapes you supply.

AutoBI places a geographic column on a map in two ways:

* **Bubbles** (always available, offline). Indian states and union territories, Indian and world
  cities, countries and US states are in a built-in table of approximate centre points, with common
  aliases ("Bombay", "Bangalore", "Orissa", "USA", "UAE", "CA"). Each value becomes a bubble sized by
  the measure. :func:`locate` matches a column's values against each table and uses the one that
  matches best, so "Georgia" in a column of US states is the state.
* **Shaded regions** (a choropleth) when you register boundary shapes with :func:`register_shapes` or
  put ``.geojson`` files in the directory named by ``AC_AUTOBI_SHAPES``. AutoBI ships no boundaries:
  use the ones your organisation is required to use (for India, the Survey of India's).

The coordinates are approximate centres for drawing, not survey data.
"""

from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

# name -> (lat, lon). Approximate centres, rounded.
_INDIA_STATES = {
    "andhra pradesh": (15.9, 79.7), "arunachal pradesh": (28.2, 94.7), "assam": (26.2, 92.9), "bihar": (25.1, 85.3),
    "chhattisgarh": (21.3, 81.9), "goa": (15.3, 74.1), "gujarat": (22.3, 71.2), "haryana": (29.1, 76.1),
    "himachal pradesh": (31.9, 77.2), "jharkhand": (23.6, 85.3), "karnataka": (15.3, 75.7), "kerala": (10.5, 76.3),
    "madhya pradesh": (23.5, 78.7), "maharashtra": (19.4, 76.1), "manipur": (24.7, 93.9), "meghalaya": (25.5, 91.4),
    "mizoram": (23.2, 92.9), "nagaland": (26.2, 94.6), "odisha": (20.5, 84.4), "punjab": (30.9, 75.4),
    "rajasthan": (26.6, 73.8), "sikkim": (27.5, 88.5), "tamil nadu": (11.1, 78.7), "telangana": (17.9, 79.0),
    "tripura": (23.8, 91.7), "uttar pradesh": (26.9, 80.9), "uttarakhand": (30.1, 79.2), "west bengal": (22.9, 87.9),
    "delhi": (28.65, 77.2), "jammu and kashmir": (33.7, 75.0), "ladakh": (34.2, 77.6), "puducherry": (11.9, 79.8),
    "chandigarh": (30.73, 76.78), "andaman and nicobar islands": (11.7, 92.7), "lakshadweep": (10.6, 72.6),
    "dadra and nagar haveli and daman and diu": (20.4, 72.9),
}
_INDIA_STATE_ALIASES = {
    "orissa": "odisha", "pondicherry": "puducherry", "nct of delhi": "delhi", "new delhi": "delhi", "uttaranchal": "uttarakhand",
    "jammu & kashmir": "jammu and kashmir", "j&k": "jammu and kashmir", "j and k": "jammu and kashmir",
    "andaman & nicobar islands": "andaman and nicobar islands", "andaman and nicobar": "andaman and nicobar islands",
    "a&n islands": "andaman and nicobar islands", "up": "uttar pradesh", "mp": "madhya pradesh", "tn": "tamil nadu",
    "ap": "andhra pradesh", "wb": "west bengal", "hp": "himachal pradesh", "dnh and dd": "dadra and nagar haveli and daman and diu",
    "daman and diu": "dadra and nagar haveli and daman and diu", "dadra and nagar haveli": "dadra and nagar haveli and daman and diu",
}
_CITIES = {
    # India
    "mumbai": (19.08, 72.88), "delhi": (28.70, 77.10), "new delhi": (28.61, 77.21), "bengaluru": (12.97, 77.59),
    "hyderabad": (17.39, 78.49), "ahmedabad": (23.02, 72.57), "chennai": (13.08, 80.27), "kolkata": (22.57, 88.36),
    "pune": (18.52, 73.86), "surat": (21.17, 72.83), "jaipur": (26.91, 75.79), "lucknow": (26.85, 80.95),
    "kanpur": (26.45, 80.33), "nagpur": (21.15, 79.09), "indore": (22.72, 75.86), "thane": (19.22, 72.98),
    "bhopal": (23.26, 77.41), "visakhapatnam": (17.69, 83.22), "patna": (25.59, 85.14), "vadodara": (22.31, 73.18),
    "ghaziabad": (28.67, 77.45), "ludhiana": (30.90, 75.86), "agra": (27.18, 78.01), "nashik": (20.00, 73.79),
    "faridabad": (28.41, 77.32), "meerut": (28.98, 77.71), "rajkot": (22.30, 70.80), "varanasi": (25.32, 82.97),
    "srinagar": (34.08, 74.80), "aurangabad": (19.88, 75.34), "dhanbad": (23.80, 86.43), "amritsar": (31.63, 74.87),
    "navi mumbai": (19.03, 73.03), "prayagraj": (25.44, 81.85), "ranchi": (23.34, 85.31), "howrah": (22.60, 88.26),
    "coimbatore": (11.02, 76.96), "jabalpur": (23.18, 79.99), "gwalior": (26.22, 78.18), "vijayawada": (16.51, 80.65),
    "jodhpur": (26.24, 73.02), "madurai": (9.93, 78.12), "raipur": (21.25, 81.63), "kota": (25.21, 75.87),
    "guwahati": (26.14, 91.74), "chandigarh": (30.73, 76.78), "solapur": (17.66, 75.91), "mysuru": (12.30, 76.64),
    "tiruchirappalli": (10.79, 78.70), "bareilly": (28.37, 79.43), "gurugram": (28.46, 77.03), "noida": (28.54, 77.39),
    "aligarh": (27.90, 78.09), "jalandhar": (31.33, 75.58), "bhubaneswar": (20.30, 85.82), "salem": (11.66, 78.15),
    "warangal": (17.97, 79.59), "thiruvananthapuram": (8.52, 76.94), "kochi": (9.93, 76.27), "kozhikode": (11.26, 75.78),
    "dehradun": (30.32, 78.03), "jammu": (32.73, 74.86), "mangaluru": (12.91, 74.86), "udaipur": (24.59, 73.71),
    "shimla": (31.10, 77.17), "panaji": (15.49, 73.83), "gandhinagar": (23.22, 72.64), "cuttack": (20.46, 85.88),
    "hubballi": (15.36, 75.12), "belagavi": (15.85, 74.50), "tirupati": (13.63, 79.42), "siliguri": (26.73, 88.40),
    "jamshedpur": (22.80, 86.20), "bhilai": (21.21, 81.43), "imphal": (24.82, 93.94), "shillong": (25.58, 91.89),
    "agartala": (23.83, 91.29), "aizawl": (23.73, 92.72), "kohima": (25.67, 94.11), "itanagar": (27.08, 93.61),
    "gangtok": (27.34, 88.61), "port blair": (11.62, 92.73), "leh": (34.15, 77.58),
    # world
    "new york": (40.71, -74.01), "london": (51.51, -0.13), "paris": (48.86, 2.35), "tokyo": (35.68, 139.65),
    "singapore": (1.35, 103.82), "dubai": (25.20, 55.27), "hong kong": (22.32, 114.17), "sydney": (-33.87, 151.21),
    "san francisco": (37.77, -122.42), "los angeles": (34.05, -118.24), "chicago": (41.88, -87.63), "toronto": (43.65, -79.38),
    "berlin": (52.52, 13.40), "frankfurt": (50.11, 8.68), "amsterdam": (52.37, 4.90), "shanghai": (31.23, 121.47),
    "beijing": (39.90, 116.41), "seoul": (37.57, 126.98), "melbourne": (-37.81, 144.96), "abu dhabi": (24.45, 54.38),
    "riyadh": (24.71, 46.68), "doha": (25.29, 51.53), "kuala lumpur": (3.14, 101.69), "bangkok": (13.76, 100.50),
    "jakarta": (-6.21, 106.85), "madrid": (40.42, -3.70), "rome": (41.90, 12.50), "zurich": (47.38, 8.54),
    "dhaka": (23.81, 90.41), "karachi": (24.86, 67.01), "lahore": (31.52, 74.36), "colombo": (6.93, 79.86),
    "kathmandu": (27.72, 85.32), "nairobi": (-1.29, 36.82), "johannesburg": (-26.20, 28.05), "lagos": (6.52, 3.38),
    "cairo": (30.04, 31.24), "sao paulo": (-23.55, -46.63), "mexico city": (19.43, -99.13), "boston": (42.36, -71.06),
    "seattle": (47.61, -122.33), "austin": (30.27, -97.74), "washington": (38.91, -77.04), "manchester": (53.48, -2.24),
}
_CITY_ALIASES = {
    "bombay": "mumbai", "bangalore": "bengaluru", "calcutta": "kolkata", "madras": "chennai", "gurgaon": "gurugram",
    "allahabad": "prayagraj", "mysore": "mysuru", "trivandrum": "thiruvananthapuram", "cochin": "kochi", "calicut": "kozhikode",
    "mangalore": "mangaluru", "vizag": "visakhapatnam", "baroda": "vadodara", "poona": "pune", "hubli": "hubballi",
    "belgaum": "belagavi", "trichy": "tiruchirappalli", "pondicherry": "puducherry", "nyc": "new york",
    "new york city": "new york", "la": "los angeles", "sf": "san francisco", "washington dc": "washington",
    "washington d c": "washington", "saigon": "ho chi minh city",
}
_CITIES["puducherry"] = (11.93, 79.83)
_CITIES["ho chi minh city"] = (10.82, 106.63)
_COUNTRIES = {
    "india": (22.9, 79.6), "united states": (39.8, -98.6), "canada": (56.1, -106.3), "mexico": (23.6, -102.6),
    "brazil": (-14.2, -51.9), "argentina": (-38.4, -63.6), "chile": (-35.7, -71.5), "colombia": (4.6, -74.3),
    "peru": (-9.2, -75.0), "venezuela": (6.4, -66.6), "united kingdom": (54.0, -2.5), "ireland": (53.4, -8.2),
    "france": (46.2, 2.2), "germany": (51.2, 10.5), "spain": (40.5, -3.7), "portugal": (39.4, -8.2), "italy": (41.9, 12.6),
    "netherlands": (52.1, 5.3), "belgium": (50.5, 4.5), "switzerland": (46.8, 8.2), "austria": (47.5, 14.6),
    "sweden": (60.1, 18.6), "norway": (60.5, 8.5), "denmark": (56.3, 9.5), "finland": (61.9, 25.7), "poland": (51.9, 19.1),
    "czechia": (49.8, 15.5), "greece": (39.1, 21.8), "turkey": (39.0, 35.2), "russia": (61.5, 105.3), "ukraine": (48.4, 31.2),
    "romania": (45.9, 25.0), "hungary": (47.2, 19.5), "united arab emirates": (23.4, 53.8), "saudi arabia": (23.9, 45.1),
    "qatar": (25.4, 51.2), "kuwait": (29.3, 47.5), "oman": (21.5, 55.9), "bahrain": (26.0, 50.6), "israel": (31.0, 34.9),
    "egypt": (26.8, 30.8), "iran": (32.4, 53.7), "iraq": (33.2, 43.7), "pakistan": (30.4, 69.3), "bangladesh": (23.7, 90.4),
    "sri lanka": (7.9, 80.8), "nepal": (28.4, 84.1), "bhutan": (27.5, 90.4), "maldives": (3.2, 73.2),
    "afghanistan": (33.9, 67.7), "myanmar": (21.9, 96.0), "china": (35.9, 104.2), "japan": (36.2, 138.3),
    "south korea": (35.9, 127.8), "taiwan": (23.7, 121.0), "hong kong": (22.3, 114.2), "singapore": (1.35, 103.8),
    "malaysia": (4.2, 102.0), "thailand": (15.9, 101.0), "vietnam": (14.1, 108.3), "indonesia": (-0.8, 113.9),
    "philippines": (12.9, 121.8), "australia": (-25.3, 133.8), "new zealand": (-40.9, 174.9), "south africa": (-30.6, 22.9),
    "nigeria": (9.1, 8.7), "kenya": (0.0, 37.9), "ethiopia": (9.1, 40.5), "ghana": (7.9, -1.0), "morocco": (31.8, -7.1),
    "tanzania": (-6.4, 34.9), "uganda": (1.4, 32.3),
}
_COUNTRY_ALIASES = {
    "usa": "united states", "us": "united states", "u s": "united states", "u s a": "united states", "america": "united states",
    "united states of america": "united states", "uk": "united kingdom", "u k": "united kingdom", "great britain": "united kingdom",
    "britain": "united kingdom", "uae": "united arab emirates", "u a e": "united arab emirates", "czech republic": "czechia",
    "korea": "south korea", "republic of korea": "south korea", "russian federation": "russia", "holland": "netherlands",
    "turkiye": "turkey", "bharat": "india", "viet nam": "vietnam", "ksa": "saudi arabia",
}
_US_STATES = {
    "alabama": (32.8, -86.8), "alaska": (64.0, -152.0), "arizona": (34.3, -111.7), "arkansas": (34.9, -92.4),
    "california": (37.2, -119.5), "colorado": (39.0, -105.5), "connecticut": (41.6, -72.7), "delaware": (39.0, -75.5),
    "florida": (28.6, -82.4), "georgia": (32.7, -83.4), "hawaii": (20.8, -156.3), "idaho": (44.4, -114.6),
    "illinois": (40.0, -89.2), "indiana": (39.9, -86.3), "iowa": (42.1, -93.5), "kansas": (38.5, -98.4),
    "kentucky": (37.5, -85.3), "louisiana": (31.1, -92.0), "maine": (45.4, -69.2), "maryland": (39.0, -76.8),
    "massachusetts": (42.3, -71.8), "michigan": (44.3, -85.4), "minnesota": (46.3, -94.3), "mississippi": (32.7, -89.7),
    "missouri": (38.4, -92.5), "montana": (47.0, -109.6), "nebraska": (41.5, -99.8), "nevada": (39.3, -116.6),
    "new hampshire": (43.7, -71.6), "new jersey": (40.2, -74.7), "new mexico": (34.4, -106.1), "new york": (42.9, -75.5),
    "north carolina": (35.6, -79.4), "north dakota": (47.5, -100.5), "ohio": (40.3, -82.8), "oklahoma": (35.6, -97.5),
    "oregon": (43.9, -120.6), "pennsylvania": (40.9, -77.8), "rhode island": (41.7, -71.5), "south carolina": (33.9, -80.9),
    "south dakota": (44.4, -100.2), "tennessee": (35.9, -86.4), "texas": (31.5, -99.3), "utah": (39.3, -111.7),
    "vermont": (44.1, -72.7), "virginia": (37.5, -78.9), "washington": (47.4, -120.5), "west virginia": (38.6, -80.6),
    "wisconsin": (44.6, -89.9), "wyoming": (43.0, -107.6), "district of columbia": (38.9, -77.0),
}
_US_ABBR = dict(zip(
    "al ak az ar ca co ct de fl ga hi id il in ia ks ky la me md ma mi mn ms mo mt ne nv nh nj nm ny nc nd oh ok or pa ri sc sd tn tx "
    "ut vt va wa wv wi wy dc".split(), list(_US_STATES)))
_US_ALIASES = {**_US_ABBR, "washington dc": "district of columbia", "washington d c": "district of columbia"}

# table name -> (points, aliases, the column meanings it is preferred for)
GAZETTEERS = {
    "india_states": (_INDIA_STATES, _INDIA_STATE_ALIASES, {"state", "region", "zone", "province", "territory"}),
    "cities": (_CITIES, _CITY_ALIASES, {"city", "location", "district", "market", "area"}),
    "countries": (_COUNTRIES, _COUNTRY_ALIASES, {"country", "market", "geo", "geography"}),
    "us_states": (_US_STATES, _US_ALIASES, {"state"}),
}


def normalize(name) -> str:
    """Lower case, accents and punctuation removed, "&" kept: ``"São Paulo"`` -> ``"sao paulo"``."""
    import unicodedata
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower().strip()
    s = re.sub(r"[^a-z0-9&]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _lookup(table: str, name) -> tuple | None:
    pts, aliases, _ = GAZETTEERS[table]
    n = normalize(name)
    n = aliases.get(n, n)
    if n in pts:
        return pts[n]
    if n.startswith("the "):
        return pts.get(n[4:])
    return None


def locate(values, business: str | None = None) -> dict:
    """Place a column's values: ``{"table", "points": {value: [lat, lon]}, "missing": [...], "coverage"}``.

    Each built-in table is tried. The one that places the most values wins; on a tie, the one meant
    for the column's business meaning (city, state, country ...)."""
    vals = [v for v in dict.fromkeys(values) if v is not None and str(v).strip()]
    if not vals:
        return {"table": None, "points": {}, "missing": [], "coverage": 0.0}
    best = None
    for table, (_, _, prefer) in GAZETTEERS.items():
        pts = {}
        for v in vals:
            p = _lookup(table, v)
            if p is not None:
                pts[str(v)] = [p[0], p[1]]
        score = (len(pts), 1 if business in prefer else 0)
        if best is None or score > best[0]:
            best = (score, table, pts)
    _, table, pts = best
    return {"table": table if pts else None, "points": pts, "missing": [str(v) for v in vals if str(v) not in pts],
            "coverage": round(len(pts) / len(vals), 3)}


def mappable(column) -> bool:
    """True when at least 60% of a column's known values can be placed on a map (built-in or registered)."""
    members = [m for m in (column.members or []) if isinstance(m, str)]
    if column.role != "geo" or len(members) < 2:
        return False
    if locate(members, column.business)["coverage"] >= 0.6:
        return True
    return any(_shape_coverage(s, members) >= 0.6 for s in shapes().values())


# ---------------------------------------------------------------------------------------------------------
# boundary shapes (choropleth)
# ---------------------------------------------------------------------------------------------------------

_SHAPES: dict[str, dict] = {}
_ATTRIBUTION: dict[str, str] = {}
_LOADED_DIR: str | None = None
_LOCK = threading.Lock()
_NAME_KEYS = ("name", "NAME", "Name", "st_nm", "ST_NM", "NAME_1", "name_1", "state", "STATE", "state_name",
              "admin", "ADMIN", "district", "DISTRICT", "city", "CITY", "country", "COUNTRY")


def _simplify_ring(ring: list, max_points: int) -> list:
    pts = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in ring]
    if len(pts) > max_points:
        step = len(pts) / max_points
        pts = [pts[int(i * step)] for i in range(max_points)] + [pts[-1]]
    return pts


def register_shapes(name: str, geojson, *, key: str | None = None, max_points: int = 300,
                    attribution: str | None = None) -> int:
    """Register boundary shapes (a GeoJSON FeatureCollection as a dict, a JSON string or a file path)
    so a map of matching values is shaded by value. ``key`` is the feature property holding the place
    name (default: the first of ``name``, ``st_nm``, ``NAME_1``, ``state`` ... that the features have).
    Rings are rounded to 3 decimals and thinned to ``max_points`` points. ``attribution`` (or an
    ``"attribution"`` member of the FeatureCollection) is the credit shown under every map that uses
    the shapes, as licences such as CC BY require. Returns the number of features."""
    if isinstance(geojson, (str, Path)) and not str(geojson).lstrip().startswith("{"):
        geojson = json.loads(Path(geojson).read_text(encoding="utf-8"))
    elif isinstance(geojson, str):
        geojson = json.loads(geojson)
    feats = geojson.get("features") if isinstance(geojson, dict) else None
    if not isinstance(feats, list) or not feats:
        raise ValueError("Shapes must be a GeoJSON FeatureCollection with features")
    props0 = feats[0].get("properties") or {}
    key = key or next((k for k in _NAME_KEYS if k in props0), None)
    if key is None:
        raise ValueError(f"Say which property names the place (key=); the features have {sorted(props0)[:12]}")
    out = {}
    for f in feats:
        g = f.get("geometry") or {}
        label = (f.get("properties") or {}).get(key)
        if label is None or g.get("type") not in ("Polygon", "MultiPolygon"):
            continue
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        rings = [_simplify_ring(ring, max_points) for poly in polys for ring in poly[:1] if len(ring) >= 3]
        if rings:
            out[_canon(label)] = {"name": str(label), "rings": rings}
    if not out:
        raise ValueError("No Polygon or MultiPolygon features with a name")
    credit = attribution if attribution is not None else geojson.get("attribution")
    with _LOCK:
        _SHAPES[name] = out
        if isinstance(credit, str) and credit.strip():
            _ATTRIBUTION[name] = credit.strip()[:300]
        else:
            _ATTRIBUTION.pop(name, None)
    return len(out)


def shapes() -> dict:
    """The registered shape sets, after loading any ``.geojson`` files in ``AC_AUTOBI_SHAPES``."""
    global _LOADED_DIR
    d = os.environ.get("AC_AUTOBI_SHAPES")
    if d and d != _LOADED_DIR:
        _LOADED_DIR = d
        for p in sorted(Path(d).glob("*.geojson")) + sorted(Path(d).glob("*.json")):
            try:
                register_shapes(p.stem, p)
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return _SHAPES


def clear_shapes() -> None:
    global _LOADED_DIR
    with _LOCK:
        _SHAPES.clear()
        _ATTRIBUTION.clear()
    _LOADED_DIR = None


def _canon(name) -> str:
    """A place name as the gazetteers spell it, so "Jammu & Kashmir" in a shape file meets "J&K" in the data."""
    n = normalize(name)
    for v in dict.fromkeys((n, " ".join(n.replace("&", " and ").split()))):
        for table in ("india_states", "us_states", "countries", "cities"):
            pts, aliases, _ = GAZETTEERS[table]
            if v in pts:
                return v
            if v in aliases:
                return aliases[v]
    return n


def _match(feats: dict, value) -> str | None:
    n = normalize(value)
    if n in feats:
        return n
    c = _canon(value)
    return c if c in feats else None


def _shape_coverage(feats: dict, values) -> float:
    vals = [v for v in values if v is not None]
    return sum(1 for v in vals if _match(feats, v) is not None) / len(vals) if vals else 0.0


def shapes_for(values) -> dict | None:
    """The registered shape set that matches these values best (60% or more), as
    ``{"name", "features": [{"value": <data value or None>, "name", "rings"}], "attribution"?}``, largest
    places first; ``None`` when none fits."""
    vals = [v for v in dict.fromkeys(values) if v is not None]
    best = None
    for name, feats in shapes().items():
        cov = _shape_coverage(feats, vals)
        if cov >= 0.6 and (best is None or cov > best[0]):
            best = (cov, name, feats)
    if best is None:
        return None
    _, name, feats = best
    owner = {}
    for v in vals:
        k = _match(feats, v)
        if k is not None:
            owner[k] = str(v)
    def extent(f):                          # bounding-box area: small places are drawn last, on top of
        xs = [p[0] for r in f["rings"] for p in r]   # neighbours whose outlines (holes dropped) cover them
        ys = [p[1] for r in f["rings"] for p in r]
        return (max(xs) - min(xs)) * (max(ys) - min(ys))
    out = {"name": name, "features": [{"value": owner.get(k), "name": f["name"], "rings": f["rings"]}
                                      for k, f in sorted(feats.items(), key=lambda kv: -extent(kv[1]))]}
    if name in _ATTRIBUTION:
        out["attribution"] = _ATTRIBUTION[name]
    return out


__all__ = ["GAZETTEERS", "locate", "mappable", "normalize", "register_shapes", "shapes", "shapes_for", "clear_shapes"]

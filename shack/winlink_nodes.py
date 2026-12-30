import json
import urllib.parse
import urllib.request
from shack.rig_rotor import bearing_and_distance


def fetch_winlink_nodes(
    api_url: str = "https://api.winlink.org/gateway/status.json",
    api_key: str = "",
    mode_filter: str = "AnyAll",
    service_codes: str = "PUBLIC",
    my_grid: str = "EL96",
    history_hours: int = 48,
    timeout: float = 12.0,
) -> tuple[bool, list[dict], str]:
    """Poll Winlink gateway/status.json (or openRMS Atlas-compatible feed) and sort nodes by distance."""
    url = api_url.strip()
    params = {"mode": mode_filter, "HistoryHours": str(int(history_hours)), "ServiceCodes": service_codes}
    if api_key.strip():
        params["key"] = api_key.strip()
    sep = "&" if "?" in url else "?"
    full_url = f"{url}{sep}{urllib.parse.urlencode(params)}"

    req = urllib.request.Request(full_url, headers={"User-Agent": "MLRadioShackConsole/1.1", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception as e:
        hint = " (Set your Winlink API key in Settings, or use an openRMS Atlas feed URL.)" if "401" in str(e) or "403" in str(e) else ""
        return False, [], f"Node poll failed: {e}{hint}"

    raw_list = payload.get("Gateways") if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
    if not isinstance(raw_list, list):
        return False, [], "Unexpected JSON response shape from Winlink gateway endpoint."

    nodes: list[dict] = []
    for g in raw_list:
        if not isinstance(g, dict):
            continue
        call = str(g.get("Callsign", g.get("callsign", ""))).strip().upper()
        grid = str(g.get("GridSquare", g.get("grid", ""))).strip().upper()
        if not call:
            continue
        binfo = bearing_and_distance(my_grid, grid) if grid else None
        az, dist_km = (binfo[0], binfo[1]) if binfo else (0.0, 99999.0)

        channels = g.get("GatewayChannels") or g.get("Channels") or g.get("channels") or []
        if not isinstance(channels, list) or not channels:
            channels = [g]
        for ch in channels:
            if not isinstance(ch, dict):
                continue
            freq_hz = float(ch.get("Frequency", ch.get("frequency", 0)) or 0)
            if 0 < freq_hz < 100000:
                # Some feeds report kHz
                freq_hz *= 1000.0
            modes_str = str(ch.get("SupportedModes", ch.get("Modes", ch.get("mode", "VARA"))))
            hours = str(ch.get("OperatingHours", ch.get("hours", "00-23")))
            svc = str(ch.get("ServiceCode", g.get("ServiceCode", service_codes)))
            nodes.append({
                "call": call,
                "grid": grid,
                "freq_hz": freq_hz,
                "modes": modes_str,
                "hours": hours,
                "service": svc,
                "dist_km": dist_km,
                "az": az,
            })

    nodes.sort(key=lambda r: (r["dist_km"], r["call"], r["freq_hz"]))
    return True, nodes, f"Fetched {len(nodes)} RMS channel(s) from {url}"

"""A real weather tool (Open-Meteo, free, no key), offered as a Python function and as an MCP server.

    python -m glassbox.servers.weather          # run as an MCP server over stdio

Set GLASSBOX_WEATHER_FIXTURE to a JSON file mapping lower-case city names to results to answer from
that file instead of the network (tests, reproducible recordings); such results are labelled.
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from typing import Annotated

from pydantic import Field

# WMO weather interpretation codes, as documented by Open-Meteo (grouped, plain words).
WMO = {0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast", 45: "Fog", 48: "Fog",
       51: "Light drizzle", 53: "Drizzle", 55: "Heavy drizzle", 61: "Light rain", 63: "Rain", 65: "Heavy rain",
       80: "Light showers", 81: "Showers", 82: "Heavy showers", 95: "Thunderstorm", 96: "Thunderstorm with hail",
       99: "Thunderstorm with hail"}


def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=20) as r:
        return json.load(r)


def get_weather_forecast(city: str, date: str) -> dict:
    """Get the weather forecast for a city on a given date."""
    fixture = os.environ.get("GLASSBOX_WEATHER_FIXTURE")
    if fixture:
        data = json.loads(open(fixture).read())
        found = data.get(city.strip().lower())
        return {**found, "date": date, "source": "fixture"} if found else {"error": f"city not found: {city}"}
    q = urllib.parse.urlencode({"name": city, "count": 1, "format": "json"})
    places = _get(f"https://geocoding-api.open-meteo.com/v1/search?{q}").get("results") or []
    if not places:
        return {"error": f"city not found: {city}"}
    p = places[0]
    q = urllib.parse.urlencode({
        "latitude": p["latitude"], "longitude": p["longitude"], "timezone": "auto", "start_date": date, "end_date": date,
        "daily": "weather_code,precipitation_probability_max,temperature_2m_max,temperature_2m_min"})
    daily = _get(f"https://api.open-meteo.com/v1/forecast?{q}")["daily"]
    code = daily["weather_code"][0]
    return {
        "city": p["name"], "country": p.get("country"), "date": daily["time"][0],
        "condition": WMO.get(code, f"WMO code {code}"),
        "chance_of_rain": f"{daily['precipitation_probability_max'][0]}%",
        "high_c": daily["temperature_2m_max"][0], "low_c": daily["temperature_2m_min"][0],
        "source": "Open-Meteo",
    }


# Argument descriptions shown in the tool menu (the same text whichever way the tool is offered).
PARAMS = {"city": "City name", "date": "Date in YYYY-MM-DD format"}


def main() -> None:
    from mcp.server.mcpserver import MCPServer  # optional dependency: only needed to serve over MCP

    server = MCPServer("weather")

    @server.tool(name="get_weather_forecast", description=get_weather_forecast.__doc__)
    def forecast(city: Annotated[str, Field(description=PARAMS["city"])],
                 date: Annotated[str, Field(description=PARAMS["date"])]) -> dict:
        return get_weather_forecast(city, date)

    server.run()


if __name__ == "__main__":
    main()

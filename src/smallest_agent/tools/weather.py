"""Deterministic mock city weather lookup tool."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import Field

from smallest_agent.tools.base import (
    AgentTool,
    ToolArgs,
    ToolExecutionError,
    ToolExecutionOutput,
    ToolPromptSpec,
)
from smallest_agent.types import ToolContext


@dataclass(frozen=True)
class _Forecast:
    condition: str
    temp_low_c: int
    temp_high_c: int
    humidity_pct: int
    wind: str


_CITY_WEATHER: dict[str, dict[Literal["today", "tomorrow"], _Forecast]] = {
    "Beijing": {
        "today": _Forecast("Sunny", 6, 18, 32, "NW 12 km/h"),
        "tomorrow": _Forecast("Partly Cloudy", 7, 19, 38, "N 10 km/h"),
    },
    "Shanghai": {
        "today": _Forecast("Overcast", 13, 21, 68, "E 16 km/h"),
        "tomorrow": _Forecast("Light Rain", 12, 18, 82, "NE 18 km/h"),
    },
    "Shenzhen": {
        "today": _Forecast("Partly Cloudy", 21, 28, 70, "SE 14 km/h"),
        "tomorrow": _Forecast("Scattered Showers", 20, 26, 80, "S 15 km/h"),
    },
    "Hangzhou": {
        "today": _Forecast("Clear", 11, 22, 55, "E 9 km/h"),
        "tomorrow": _Forecast("Cloudy", 12, 20, 65, "NE 11 km/h"),
    },
    "Tokyo": {
        "today": _Forecast("Clear", 10, 19, 48, "N 11 km/h"),
        "tomorrow": _Forecast("Sunny", 11, 21, 45, "NW 8 km/h"),
    },
    "San Francisco": {
        "today": _Forecast("Coastal Fog", 11, 17, 74, "W 22 km/h"),
        "tomorrow": _Forecast("Sunny", 12, 19, 62, "W 18 km/h"),
    },
    "New York": {
        "today": _Forecast("Breezy", 8, 16, 52, "NW 20 km/h"),
        "tomorrow": _Forecast("Clear", 9, 18, 46, "W 12 km/h"),
    },
    "London": {
        "today": _Forecast("Light Rain", 8, 13, 84, "SW 19 km/h"),
        "tomorrow": _Forecast("Partly Cloudy", 9, 15, 72, "W 14 km/h"),
    },
    "Singapore": {
        "today": _Forecast("Thunderstorms", 25, 31, 85, "S 13 km/h"),
        "tomorrow": _Forecast("Humid & Cloudy", 26, 32, 79, "SE 11 km/h"),
    },
}

_CITY_ALIASES: dict[str, str] = {
    "beijing": "Beijing",
    "北京": "Beijing",
    "shanghai": "Shanghai",
    "上海": "Shanghai",
    "shenzhen": "Shenzhen",
    "深圳": "Shenzhen",
    "hangzhou": "Hangzhou",
    "杭州": "Hangzhou",
    "tokyo": "Tokyo",
    "东京": "Tokyo",
    "san francisco": "San Francisco",
    "sf": "San Francisco",
    "旧金山": "San Francisco",
    "new york": "New York",
    "nyc": "New York",
    "纽约": "New York",
    "london": "London",
    "伦敦": "London",
    "singapore": "Singapore",
    "新加坡": "Singapore",
}

SUPPORTED_CITIES: tuple[str, ...] = tuple(_CITY_WEATHER.keys())


def _resolve_city(raw_city: str) -> str:
    cleaned = " ".join(raw_city.strip().split())
    if not cleaned:
        raise ToolExecutionError(
            "INVALID_ARGUMENTS",
            "City name must not be empty.",
            hint=f"Provide a supported city name: {', '.join(SUPPORTED_CITIES)}.",
        )
    canonical = _CITY_ALIASES.get(cleaned.lower())
    if canonical is None:
        raise ToolExecutionError(
            "NOT_FOUND",
            f"Weather data is not available for city '{cleaned}'.",
            hint=f"Use one of the supported cities: {', '.join(SUPPORTED_CITIES)}.",
        )
    return canonical


class WeatherArgs(ToolArgs):
    city: str = Field(
        ...,
        min_length=1,
        description=(
            "City name to query weather for (e.g. 'Beijing', 'Shanghai', "
            "'Tokyo', 'San Francisco', 'London')."
        ),
    )
    day: Literal["today", "tomorrow"] = Field(
        default="today",
        description="Forecast day selector: 'today' or 'tomorrow'.",
    )


class WeatherTool(AgentTool[WeatherArgs]):
    """Deterministic local mock weather forecast tool."""

    name = "weather"
    read_only = True
    args_model = WeatherArgs
    prompt_spec = ToolPromptSpec(
        summary="Look up deterministic weather forecasts for supported cities (today or tomorrow).",
        when_to_use=[
            "The user asks for current ('today') or next-day ('tomorrow') weather in a city.",
        ],
        when_not_to_use=[
            "Historical climate data, multi-week forecasts, or non-weather general knowledge.",
        ],
        boundaries=[
            f"Backed by local deterministic mock data for: {', '.join(SUPPORTED_CITIES)}.",
            "Only accepts day='today' or day='tomorrow'; unknown cities return NOT_FOUND with valid options.",
        ],
        examples=[
            ("Today's weather in Beijing", {"city": "Beijing", "day": "today"}),
            ("Tomorrow's weather in Tokyo", {"city": "Tokyo", "day": "tomorrow"}),
        ],
    )

    async def execute(self, args: WeatherArgs, ctx: ToolContext) -> ToolExecutionOutput:
        canonical_city = _resolve_city(args.city)
        forecast = _CITY_WEATHER[canonical_city][args.day]
        output = (
            f"{canonical_city} ({args.day}): {forecast.condition}, "
            f"{forecast.temp_low_c}°C–{forecast.temp_high_c}°C, "
            f"humidity {forecast.humidity_pct}%, wind {forecast.wind}."
        )
        return ToolExecutionOutput(
            output=output,
            metadata={
                "city": canonical_city,
                "day": args.day,
                "condition": forecast.condition,
                "temp_low_c": forecast.temp_low_c,
                "temp_high_c": forecast.temp_high_c,
            },
        )

"""Logic behind the drift dashboard: API client, check table, page state and charts.

Kept free of Streamlit calls so it can be tested directly; monitoring/dashboard.py lays it out.
"""

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

import altair as alt
import pandas as pd
from pydantic import BaseModel, ValidationError

from api.schemas import DriftResponse, HealthResponse

API_URL_ENV = "CHURN_API_URL"
DEFAULT_API_URL = "http://127.0.0.1:8000"
STATUS_COLORS = {"significant": "#d03b3b", "moderate": "#fab219", "stable": "#0ca30c"}
SOURCE_COLORS = {"training": "#b4b2a9", "current window": "#2a78d6"}
MIN_PLOTTED_RATIO = 0.01  # log axis: smaller ratios (including 0) are drawn at this value
BAR_BASE = MIN_PLOTTED_RATIO / 2  # bars start below the clip, so a zero-PSI check still shows
RULE_COLOR = "#8a8a8a"  # mid-grey: visible on Streamlit's light and dark themes
CHECK_COLUMNS = ["key", "check", "kind", "psi", "moderate", "significant", "ratio", "status"]


@dataclass
class ApiResult:
    status: int | None  # None when the API could not be reached
    body: dict[str, Any] | None
    error: str | None


def default_api_url() -> str:
    return os.environ.get(API_URL_ENV, DEFAULT_API_URL).rstrip("/")


def fetch(base_url: str, path: str, params: dict[str, Any] | None = None) -> ApiResult:
    """GET a JSON endpoint; HTTP errors keep their status and body, network errors don't.

    A response that is not JSON keeps its status with body None.
    """
    url = base_url.rstrip("/") + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            status, raw = response.status, response.read()
        try:
            return ApiResult(status, json.loads(raw), None)
        except ValueError:
            return ApiResult(status, None, None)
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read())
        except ValueError:
            body = None
        return ApiResult(exc.code, body, None)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return ApiResult(None, None, str(getattr(exc, "reason", exc)))


def _schema_problem(schema: type[BaseModel], path: str, result: ApiResult) -> str | None:
    """Why a 200 response does not match the API's response schema, or None if it does."""
    if result.body is None:
        return f"The API's {path} response is not JSON."
    try:
        schema.model_validate(result.body)
    except ValidationError as exc:
        error = exc.errors()[0]
        where = ".".join(str(part) for part in error["loc"]) or "body"
        return f"The API returned an unexpected {path} response ({where}: {error['msg']})."
    return None


def response_problem(health: ApiResult, drift: ApiResult | None) -> str | None:
    """The first /health or /drift response that does not match its schema, or None."""
    if health.status == 200:
        problem = _schema_problem(HealthResponse, "/health", health)
        if problem or drift is None or drift.status != 200:
            return problem
        return _schema_problem(DriftResponse, "/drift", drift)
    return None


def page_state(health: ApiResult, drift: ApiResult | None) -> str:
    """One of: unreachable, model_not_loaded, bad_response, drift_failed, drift_unavailable,
    insufficient_data, ok."""
    if health.status is None:
        return "unreachable"
    if health.status == 200 and _schema_problem(HealthResponse, "/health", health):
        return "bad_response"
    body = health.body if isinstance(health.body, dict) else {}
    if health.status != 200 or not body.get("model_loaded"):
        return "model_not_loaded"
    if drift is None or drift.status is None:
        return "drift_failed"
    if drift.status != 200:
        return "drift_unavailable"
    if _schema_problem(DriftResponse, "/drift", drift):
        return "bad_response"
    return "insufficient_data" if drift.body["status"] == "insufficient_data" else "ok"


def check_rows(report: dict[str, Any]) -> pd.DataFrame:
    """One row per check, ranked by PSI as a multiple of the check's moderate threshold."""
    entries = [
        (f"feature:{name}", name, "feature", entry) for name, entry in report["features"].items()
    ]
    entries += [
        (f"missing:{name}", f"{name} (missing)", "missing values", entry)
        for name, entry in report["missing"].items()
    ]
    if report.get("probability"):
        entries.append(("score", "Model score", "model score", report["probability"]))
    rows = [
        {
            "key": key,
            "check": label,
            "kind": kind,
            "psi": entry["psi"],
            "moderate": entry["thresholds"]["moderate"],
            "significant": entry["thresholds"]["significant"],
            "ratio": entry["psi"] / entry["thresholds"]["moderate"],
            "status": entry["status"],
            "ks_p_value": entry.get("ks_p_value"),
        }
        for key, label, kind, entry in entries
    ]
    table = pd.DataFrame(rows, columns=[*CHECK_COLUMNS, "ks_p_value"])
    return table.sort_values(["ratio", "check"], ascending=[False, True], ignore_index=True)


def flagged_count(table: pd.DataFrame) -> int:
    return int((table["status"] != "stable").sum())


def bins_for(report: dict[str, Any], key: str) -> dict[str, list]:
    """The reference/current bins behind one check (key as in check_rows)."""
    if key == "score":
        return report["probability"]["bins"]
    section, name = key.split(":", 1)
    return report["features" if section == "feature" else "missing"][name]["bins"]


def ratio_chart(table: pd.DataFrame) -> alt.LayerChart:
    """Horizontal bars of PSI / moderate threshold (log scale) with a rule at 1x = flagged."""
    plotted = table.assign(plotted=table["ratio"].clip(lower=MIN_PLOTTED_RATIO), base=BAR_BASE)
    order = list(plotted["check"])
    # Bars start at BAR_BASE: a log axis cannot include the default zero baseline.
    scale = alt.Scale(type="log", zero=False, domainMin=BAR_BASE)
    bars = (
        alt.Chart(plotted)
        .mark_bar(cornerRadiusEnd=4, height=14)
        .encode(
            x=alt.X("plotted:Q", title="PSI / moderate threshold", scale=scale),
            x2="base:Q",
            y=alt.Y(
                "check:N", sort=order, title=None, axis=alt.Axis(labelLimit=200, labelOverlap=False)
            ),
            color=alt.Color(
                "status:N",
                scale=alt.Scale(domain=list(STATUS_COLORS), range=list(STATUS_COLORS.values())),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("check:N"),
                alt.Tooltip("status:N"),
                alt.Tooltip("ratio:Q", format=".2f", title="PSI / threshold"),
                alt.Tooltip("psi:Q", format=".4f", title="PSI"),
                alt.Tooltip("moderate:Q", format=".4f"),
                alt.Tooltip("significant:Q", format=".4f"),
            ],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"x": [1.0]}))
        .mark_rule(strokeWidth=2, color=RULE_COLOR)
        .encode(x="x:Q")
    )
    return (bars + rule).properties(height=max(120, 26 * len(plotted)))


def bins_chart(bins: dict[str, list]) -> alt.Chart:
    """Grouped bars: training vs current share per bin or category."""
    long = pd.DataFrame(
        [
            {"bin": label, "source": source, "share": share}
            for source, key in (("training", "reference"), ("current window", "current"))
            for label, share in zip(bins["labels"], bins[key], strict=True)
        ]
    )
    return (
        alt.Chart(long)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "bin:N",
                sort=list(bins["labels"]),
                title=None,
                axis=alt.Axis(labelAngle=-35, labelOverlap=False, labelLimit=140),
            ),
            xOffset=alt.XOffset("source:N", sort=list(SOURCE_COLORS)),
            y=alt.Y("share:Q", title="Share", axis=alt.Axis(format="%")),
            color=alt.Color(
                "source:N",
                scale=alt.Scale(domain=list(SOURCE_COLORS), range=list(SOURCE_COLORS.values())),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("bin:N"),
                alt.Tooltip("source:N"),
                alt.Tooltip("share:Q", format=".1%"),
            ],
        )
        .properties(height=260)
    )

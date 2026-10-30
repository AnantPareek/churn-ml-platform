"""Streamlit drift dashboard. Run with `make dashboard` while the API is up (`make serve`).

It only reads the API (GET /health and /drift); it never writes or reads the log directly.
"""

from datetime import datetime

import streamlit as st

from api.schemas import DriftResponse
from monitoring import drift_view
from src import config

st.set_page_config(page_title="Churn model monitoring", layout="wide")
st.title("Churn model monitoring")

with st.sidebar:
    api_url = st.text_input("API URL", drift_view.default_api_url())
    window = st.number_input(
        "Window (latest predictions)",
        min_value=config.DRIFT_MIN_SAMPLES,  # /drift never reports on fewer rows than this
        max_value=10_000,
        value=config.DRIFT_WINDOW,
        step=100,
    )
    st.button("Refresh")
    st.caption(
        "Compares the latest predictions made by the served model with its training data. "
        "Send demo traffic with `make drift-demo`."
    )

health = drift_view.fetch(api_url, "/health")
drift_result = None
if health.status == 200:
    drift_result = drift_view.fetch(api_url, "/drift", params={"window": int(window)})
state = drift_view.page_state(health, drift_result)
st.caption(f"Last checked {datetime.now():%H:%M:%S}. Press Refresh to check again.")

if state == "unreachable":
    st.error(f"Can't reach the API at {api_url} ({health.error}). Start it with `make serve`.")
    st.stop()
if state == "model_not_loaded":
    st.error(
        "The API is running, but its model isn't loaded. Train with `make train`, "
        "then restart the API."
    )
    st.stop()
if state == "bad_response":
    st.error(
        f"{drift_view.response_problem(health, drift_result)} Check that the API runs the same "
        "version of this code as the dashboard: restart `make serve`, or rebuild the Docker image."
    )
    st.stop()
if state == "drift_failed":
    st.error(
        f"The /drift request failed ({drift_result.error if drift_result else 'not sent'}). "
        "The API may be overloaded or restarting; check its log and press Refresh."
    )
    st.stop()
if state == "drift_unavailable":
    body = drift_result.body if isinstance(drift_result.body, dict) else {}
    detail = str(body.get("detail") or "no details")
    hint = (
        "Retrain with `make train` and restart the API."
        if "reference" in detail.lower()
        else "Check the API's log."
    )
    st.warning(f"Drift isn't available (HTTP {drift_result.status}: {detail}). {hint}")
    st.stop()

if health.body.get("prediction_log") == "failing":
    st.warning(
        "The API can't write its prediction log "
        f"({health.body.get('log_write_failures') or 0} failed writes so far). Drift only sees "
        "logged predictions, so this report may be out of date; see the API's log."
    )

report = DriftResponse.model_validate(drift_result.body).model_dump()
if report["n_skipped"]:
    st.warning(
        f"{report['n_skipped']} unreadable rows in the prediction log were skipped; "
        "see the API's log."
    )
table = drift_view.check_rows(report) if state == "ok" else None
if table is not None and table.empty:
    st.warning("The drift report has no checks to show.")
    st.stop()

if table is not None:
    banner = {"significant": st.error, "moderate": st.warning, "stable": st.success}
    flagged = drift_view.flagged_count(table)
    banner[report["status"]](
        f"Drift status: {report['status']} ({flagged} of {report['n_checks']} checks flagged)"
    )

service, rows, score = st.columns(3)
with service:
    st.metric("Service", health.body["status"])
    st.caption(f"{health.body['model_name']} · {health.body['model_version']}")
with rows:
    st.metric("Rows in window", f"{report['n_samples']}")
    st.caption(f"minimum {report['min_samples']}")
with score:
    probability = report.get("probability")
    st.metric("Model score drift", probability["status"] if probability else "n/a")
    st.caption("supporting signal only")

if state == "insufficient_data":
    n, needed = report["n_samples"], report["min_samples"]
    st.info(f"Not enough data yet: {n} of {needed} predictions in the window.")
    st.progress(min(n / needed, 1.0) if needed > 0 else 1.0)
    st.stop()

st.subheader("PSI as a multiple of each check's threshold")
st.caption(
    "1x (the vertical line) means flagged. Each check has its own threshold, so bars are "
    "comparable across rows. Input-feature drift is the primary signal; the model score is "
    "supporting evidence."
)
st.altair_chart(drift_view.ratio_chart(table), width="stretch")

with st.expander("All checks"):
    st.dataframe(
        table.drop(columns=["key"]),
        hide_index=True,
        width="stretch",
        column_config={
            "psi": st.column_config.NumberColumn("PSI", format="%.4f"),
            "moderate": st.column_config.NumberColumn("moderate threshold", format="%.4f"),
            "significant": st.column_config.NumberColumn("significant threshold", format="%.4f"),
            "ratio": st.column_config.NumberColumn("PSI / threshold", format="%.2f"),
            "ks_p_value": st.column_config.NumberColumn("KS p-value (info)", format="%.4f"),
        },
    )

st.subheader("Training vs current window")
choice = st.selectbox("Inspect check", list(table["check"]), key="inspect")
row = table.loc[table["check"] == choice].iloc[0]
st.markdown(
    f"**{choice}**: PSI {row['psi']:.3f}, thresholds {row['moderate']:.3f} / "
    f"{row['significant']:.3f}, {row['status']}"
)
st.altair_chart(drift_view.bins_chart(drift_view.bins_for(report, row["key"])), width="stretch")

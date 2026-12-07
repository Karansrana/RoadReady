import hashlib
import json

import altair as alt
import pandas as pd
import streamlit as st
from groq import GroqError, RateLimitError
from streamlit.errors import StreamlitSecretNotFoundError

from ai_summary import generate_chat_response, generate_maintenance_summary
from wear_model import (
    TripLog,
    VehicleHealthState,
    simulate_trips,
)

st.set_page_config(page_title="Dynamic Vehicle Wear Model", layout="wide")


def get_default_sample_df() -> pd.DataFrame:
    rows = []
    # Generate ~5,400 miles of realistic mixed driving so the last 5,000 miles chart is rich
    patterns = [
        (180, "highway", "normal"),
        (65,  "city",    "normal"),
        (40,  "city",    "aggressive"),
        (150, "mixed",   "normal"),
        (95,  "city",    "wet_rough"),
        (110, "mixed",   "towing_mountain"),
    ]
    day = 1
    total = 0.0
    idx = 0
    while total < 5400:
        miles, t_type, cond = patterns[idx % len(patterns)]
        rows.append({
            "date": f"2026-{(day // 28) + 1:02d}-{(day % 28) + 1:02d}",
            "miles": miles,
            "trip_type": t_type,
            "condition": cond,
        })
        total += miles
        day += 2
        idx += 1
    return pd.DataFrame(rows)


def build_advisory_cards(df: pd.DataFrame, state: VehicleHealthState) -> list[dict]:
    cards = []
    if df.empty:
        return [{
            "level": "info",
            "title": "No Trip Data Loaded",
            "body": "Upload a trip CSV or log a trip in the sidebar to generate personalized maintenance advice."
        }]

    city_share = (df["trip_type"].str.lower() == "city").mean()
    agg_share = (df["condition"].str.lower() == "aggressive").mean()
    tow_share = (df["condition"].str.lower() == "towing_mountain").mean()

    # Component urgency cards
    if state.oil_life_pct < 20:
        cards.append({
            "level": "error",
            "title": "Oil Change Urgent (<20% Remaining)",
            "body": f"Engine oil life is at {state.oil_life_pct:.1f}%. Schedule an oil and filter change soon to prevent sludge and thermal wear."
        })
    elif state.oil_life_pct < 45:
        cards.append({
            "level": "warning",
            "title": "Plan Upcoming Oil Service",
            "body": f"Engine oil life is at {state.oil_life_pct:.1f}%. Consider a full-synthetic oil if your routes stay heavy on stop-and-go or heat."
        })

    if state.brake_pad_pct < 25:
        cards.append({
            "level": "error",
            "title": "Brake Pad Inspection Needed (<25% Remaining)",
            "body": f"Brake pads are down to {state.brake_pad_pct:.1f}%. Have rotor thickness and pad life inspected promptly."
        })
    elif city_share >= 0.40 or agg_share >= 0.25:
        cards.append({
            "level": "warning",
            "title": "High Stop-and-Go / Braking Load Detected",
            "body": f"{city_share*100:.0f}% of logged trips are city driving and {agg_share*100:.0f}% are aggressive. Anticipate earlier stops and coasting to extend brake life."
        })

    if state.tire_tread_pct < 25:
        cards.append({
            "level": "error",
            "title": "Tire Tread Low (<25% Remaining)",
            "body": f"Tire tread health is at {state.tire_tread_pct:.1f}%. Check tread depth and wet-weather traction before long trips."
        })
    elif tow_share >= 0.20:
        cards.append({
            "level": "info",
            "title": "Towing / Mountain Load Advisory",
            "body": f"{tow_share*100:.0f}% of your trips involve towing or mountain grades. Verify cold tire pressures and inspect fluid temperatures regularly."
        })

    if not cards:
        cards.append({
            "level": "success",
            "title": "Healthy Wear Trajectory",
            "body": "All tracked components are in a healthy range. Keep logging trips with accurate trip types and conditions to catch shifts early."
        })

    return cards


def filter_last_n_miles(history_df: pd.DataFrame, window_miles: float = 5000.0) -> pd.DataFrame:
    if history_df.empty:
        return history_df
    max_miles = history_df["cumulative_miles"].max()
    cutoff = max(0.0, max_miles - window_miles)
    return history_df[history_df["cumulative_miles"] >= cutoff].copy()


def get_groq_api_key() -> str | None:
    try:
        api_key = st.secrets["groq"]["api_key"]
    except (KeyError, StreamlitSecretNotFoundError):
        return None
    return api_key.strip() or None


st.title("Dynamic Vehicle Component Wear Model")
st.caption("Real-time component health, severity-weighted driving logs, smart advice, and 5,000-mile wear trends.")

if "trips_df" not in st.session_state:
    st.session_state.trips_df = get_default_sample_df()

# --- Sidebar: Data Input & Manual Trip Entry ---
with st.sidebar:
    st.header("1. Load or Log Trips")
    uploaded = st.file_uploader("Upload Trip Log CSV", type=["csv"])
    if uploaded is not None:
        try:
            loaded = pd.read_csv(uploaded)
            required_cols = {"date", "miles", "trip_type", "condition"}
            if required_cols.issubset(set(loaded.columns)):
                st.session_state.trips_df = loaded[list(required_cols)].copy()
                st.success(f"Loaded {len(loaded)} trips.")
            else:
                st.error(f"CSV must include columns: {', '.join(sorted(required_cols))}")
        except Exception as exc:
            st.error(f"Could not parse CSV: {exc}")

    st.divider()
    st.subheader("Add a Single Trip")
    with st.form("add_trip_form", clear_on_submit=True):
        t_date = st.text_input("Date (YYYY-MM-DD)", value="2026-12-01")
        t_miles = st.number_input("Miles Driven", min_value=0.1, max_value=2000.0, value=35.0, step=5.0)
        t_type = st.selectbox("Trip Type", ["city", "highway", "mixed"])
        t_cond = st.selectbox("Driving Condition", ["normal", "aggressive", "towing_mountain", "wet_rough"])
        submitted = st.form_submit_button("Append Trip")
        if submitted:
            new_row = pd.DataFrame([{
                "date": t_date,
                "miles": float(t_miles),
                "trip_type": t_type,
                "condition": t_cond,
            }])
            st.session_state.trips_df = pd.concat([st.session_state.trips_df, new_row], ignore_index=True)
            st.rerun()

    if st.button("Reset to Sample Data"):
        st.session_state.trips_df = get_default_sample_df()
        st.rerun()

    if st.button("Start with No Trips", type="secondary"):
        st.session_state.trips_df = pd.DataFrame(
            columns=["date", "miles", "trip_type", "condition"]
        )
        st.rerun()

    st.divider()
    st.subheader("Optional Vehicle Profile")
    st.caption("No VIN needed. This helps the assistant search for relevant information.")
    if "vehicle_profile" not in st.session_state:
        st.session_state.vehicle_profile = {}
    with st.form("vehicle_profile_form"):
        vehicle_year = st.text_input(
            "Year",
            value=st.session_state.vehicle_profile.get("year", ""),
            max_chars=4,
            placeholder="e.g. 2020",
        )
        vehicle_make = st.text_input(
            "Make",
            value=st.session_state.vehicle_profile.get("make", ""),
            max_chars=40,
            placeholder="e.g. BMW",
        )
        vehicle_model = st.text_input(
            "Model",
            value=st.session_state.vehicle_profile.get("model", ""),
            max_chars=60,
            placeholder="e.g. X5",
        )
        vehicle_trim = st.text_input(
            "Trim (optional)",
            value=st.session_state.vehicle_profile.get("trim", ""),
            max_chars=60,
            placeholder="e.g. sDrive40i",
        )
        if st.form_submit_button("Save Vehicle Profile"):
            st.session_state.vehicle_profile = {
                key: value.strip()
                for key, value in {
                    "year": vehicle_year,
                    "make": vehicle_make,
                    "model": vehicle_model,
                    "trim": vehicle_trim,
                }.items()
                if value.strip()
            }
            st.rerun()

# --- Run Wear Simulation ---
df = st.session_state.trips_df.copy()
df["miles"] = pd.to_numeric(df["miles"], errors="coerce").fillna(0.0)

trip_objs = [
    TripLog(
        date=str(row["date"]),
        miles=float(row["miles"]),
        trip_type=str(row["trip_type"]),
        condition=str(row["condition"]),
    )
    for _, row in df.iterrows()
]

state = simulate_trips(trip_objs)

# --- Top KPI Row ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Engine Oil Life", f"{state.oil_life_pct:.1f}%")
col2.metric("Brake Pad Health", f"{state.brake_pad_pct:.1f}%")
col3.metric("Tire Tread Health", f"{state.tire_tread_pct:.1f}%")
col4.metric("Actual / Effective Miles", f"{state.total_actual_miles:,.0f} / {state.total_effective_miles:,.0f}")

st.progress(max(0.0, min(1.0, state.oil_life_pct / 100.0)), text=f"Oil Life: {state.oil_life_pct:.1f}%")
st.progress(max(0.0, min(1.0, state.brake_pad_pct / 100.0)), text=f"Brake Pads: {state.brake_pad_pct:.1f}%")
st.progress(max(0.0, min(1.0, state.tire_tread_pct / 100.0)), text=f"Tire Tread: {state.tire_tread_pct:.1f}%")

st.divider()

# --- Week 3: 5,000-Mile Trend Chart & Advisory Cards ---
left_col, right_col = st.columns([1.45, 1.0])

with left_col:
    st.subheader("Component Health Trend")
    if state.history:
        hist_df = pd.DataFrame(state.history)
        hist_df["cumulative_miles"] = hist_df["miles"].cumsum()
        chart_window = st.select_slider(
            "Graph zoom range",
            options=[1000, 2500, 5000],
            value=5000,
            format_func=lambda miles: f"Last {miles:,} miles",
        )
        max_miles = float(hist_df["cumulative_miles"].max())
        cutoff = max(0.0, max_miles - chart_window)
        chart_df = filter_last_n_miles(
            hist_df,
            window_miles=float(chart_window),
        ).copy()
        chart_df["Miles driven"] = chart_df["cumulative_miles"] - cutoff
        chart_df = chart_df[[
            "Miles driven",
            "oil_life_pct",
            "brake_pad_pct",
            "tire_tread_pct",
        ]].rename(columns={
            "oil_life_pct": "Engine Oil (%)",
            "brake_pad_pct": "Brake Pads (%)",
            "tire_tread_pct": "Tire Tread (%)",
        })
        chart_df = chart_df.melt(
            id_vars="Miles driven",
            var_name="Component",
            value_name="Health (%)",
        )
        x_max = max(1.0, min(float(chart_window), max_miles))
        trend_chart = (
            alt.Chart(chart_df)
            .mark_line(point=True)
            .encode(
                x=alt.X(
                    "Miles driven:Q",
                    scale=alt.Scale(domain=[0, x_max], nice=False),
                    axis=alt.Axis(title=f"Miles driven (last {chart_window:,} miles)"),
                ),
                y=alt.Y(
                    "Health (%):Q",
                    scale=alt.Scale(domain=[0, 100], nice=False),
                    axis=alt.Axis(title="Component health (%)"),
                ),
                color=alt.Color("Component:N", title="Component"),
            )
        )
        st.altair_chart(
            trend_chart,
            use_container_width=True,
            on_select="ignore",
        )
    else:
        st.info("No trip history available to plot.")

with right_col:
    st.subheader("Smart Driving Advisory Cards")
    advisory_cards = build_advisory_cards(df, state)
    for card in advisory_cards:
        msg = f"**{card['title']}** — {card['body']}"
        if card["level"] == "error":
            st.error(msg)
        elif card["level"] == "warning":
            st.warning(msg)
        elif card["level"] == "success":
            st.success(msg)
        else:
            st.info(msg)

st.divider()

# --- AI Maintenance Chat ---
st.subheader("Ask the AI Maintenance Assistant")
st.caption(
    "Ask about the dashboard estimates or general maintenance concepts. "
    "This is not a vehicle diagnosis."
)

trip_types = df["trip_type"].fillna("").astype(str).str.strip().str.lower()
conditions = df["condition"].fillna("").astype(str).str.strip().str.lower()
summary_context = {
    "trips_logged": len(df),
    "actual_miles": state.total_actual_miles,
    "effective_wear_miles": state.total_effective_miles,
    "component_health_percent": {
        "engine_oil": state.oil_life_pct,
        "brake_pads": state.brake_pad_pct,
        "tire_tread": state.tire_tread_pct,
    },
    "trip_type_percent": {
        trip_type: round(float((trip_types == trip_type).mean() * 100), 1)
        if not df.empty else 0.0
        for trip_type in ("city", "highway", "mixed")
    },
    "condition_percent": {
        condition: round(float((conditions == condition).mean() * 100), 1)
        if not df.empty else 0.0
        for condition in ("normal", "aggressive", "towing_mountain", "wet_rough")
    },
    "existing_advisories": [
        {"title": card["title"], "body": card["body"]}
        for card in advisory_cards
    ],
    "vehicle_profile": st.session_state.get("vehicle_profile", {}),
}
summary_fingerprint = hashlib.sha256(
    json.dumps(summary_context, sort_keys=True).encode("utf-8")
).hexdigest()
groq_api_key = get_groq_api_key()

if not groq_api_key:
    st.info(
        "To enable AI chat, add your key to `.streamlit/secrets.toml` under `[groq]`."
    )

if "maintenance_chat_messages" not in st.session_state:
    st.session_state.maintenance_chat_messages = []
    st.session_state.maintenance_chat_fingerprint = summary_fingerprint
elif st.session_state.maintenance_chat_fingerprint != summary_fingerprint:
    st.session_state.maintenance_chat_messages = []
    st.session_state.maintenance_chat_fingerprint = summary_fingerprint
    st.info("Trip data changed, so the chat has been cleared to use current estimates.")

for message in st.session_state.maintenance_chat_messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            st.caption("Web sources")
            for source in message["sources"]:
                st.link_button(source["title"], source["url"])

if not st.session_state.maintenance_chat_messages:
    st.write("Try asking:")
    suggested_questions = [
        "Why are my brake pads wearing faster?",
        "What does tire tread health mean?",
        "How can I reduce wear from city driving?",
    ]
    suggestion_columns = st.columns(len(suggested_questions))
    for column, question in zip(suggestion_columns, suggested_questions):
        if column.button(
            question,
            key=f"suggest_{question}",
            disabled=not bool(groq_api_key),
        ):
            st.session_state.maintenance_chat_suggestion = question
            st.rerun()

suggested_prompt = st.session_state.pop("maintenance_chat_suggestion", None)
chat_prompt = st.chat_input(
    "Ask about your estimates or vehicle maintenance...",
    key="maintenance_chat_input",
    max_chars=500,
    disabled=not bool(groq_api_key),
)
if suggested_prompt:
    chat_prompt = suggested_prompt

if chat_prompt and groq_api_key:
    pending_conversation = [
        *st.session_state.maintenance_chat_messages,
        {"role": "user", "content": chat_prompt},
    ]
    with st.chat_message("user"):
        st.markdown(chat_prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                chat_response = generate_chat_response(
                    groq_api_key,
                    summary_context,
                    pending_conversation,
                )
                st.markdown(chat_response["answer"])
                if chat_response["sources"]:
                    st.caption("Web sources")
                    for source in chat_response["sources"]:
                        st.link_button(source["title"], source["url"])
                st.session_state.maintenance_chat_messages = [
                    *pending_conversation,
                    {
                        "role": "assistant",
                        "content": chat_response["answer"],
                        "sources": chat_response["sources"],
                    },
                ]
            except RateLimitError:
                st.error(
                    "Groq's current usage limit has been reached. "
                    "Try again later or check your Groq account limits."
                )
            except (GroqError, RuntimeError, ValueError) as exc:
                st.error(f"Could not get an AI response: {exc}")

if st.session_state.maintenance_chat_messages and st.button(
    "Clear Chat",
    key="clear_maintenance_chat",
):
    st.session_state.maintenance_chat_messages = []
    st.rerun()

st.caption("AI responses may be inaccurate. Estimates are illustrative; consult your owner's manual or a qualified mechanic.")

st.divider()

# --- Optional one-shot AI summary ---
with st.expander("Generate a one-time AI summary"):
    st.caption("Summarizes current dashboard estimates and aggregate driving patterns.")
    if st.button("Generate AI Summary", disabled=not bool(groq_api_key)):
        with st.spinner("Generating a summary..."):
            try:
                st.session_state.ai_summary = {
                    "fingerprint": summary_fingerprint,
                    "text": generate_maintenance_summary(groq_api_key, summary_context),
                }
            except RateLimitError:
                st.error(
                    "Groq's current usage limit has been reached. "
                    "Try again later or check your Groq account limits."
                )
            except (GroqError, RuntimeError, ValueError) as exc:
                st.error(f"Could not generate the summary: {exc}")

    saved_summary = st.session_state.get("ai_summary")
    if saved_summary and saved_summary["fingerprint"] == summary_fingerprint:
        st.markdown(saved_summary["text"])

st.divider()

# --- Trip Log Table & CSV Download ---
st.subheader("Logged Trips")
st.dataframe(df, use_container_width=True, hide_index=True)
st.download_button(
    label="Download Current Trip Log CSV",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="vehicle_trips.csv",
    mime="text/csv",
)
import hashlib
import json
from datetime import date

import altair as alt
import pandas as pd
import streamlit as st
from groq import GroqError, RateLimitError
from streamlit.errors import StreamlitSecretNotFoundError
from streamlit_cookies_controller import CookieController

from ai_summary import generate_chat_response, generate_maintenance_summary
from wear_model import (
    COMPONENT_BASELINES_MILES,
    CONDITION_MULTIPLIERS,
    TRIP_MULTIPLIERS,
    TripLog,
    VehicleHealthState,
    WearModelConfig,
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


def get_empty_trip_df() -> pd.DataFrame:
    return pd.DataFrame({
        "date": pd.Series(dtype="str"),
        "miles": pd.Series(dtype="float64"),
        "trip_type": pd.Series(dtype="str"),
        "condition": pd.Series(dtype="str"),
    })


def validate_trip_df(trip_df: pd.DataFrame) -> tuple[pd.DataFrame | None, str | None]:
    required_cols = ["date", "miles", "trip_type", "condition"]
    missing_cols = set(required_cols) - set(trip_df.columns)
    if missing_cols:
        return None, f"Trip data is missing columns: {', '.join(sorted(missing_cols))}"

    clean_df = trip_df[required_cols].copy()
    clean_df["date"] = pd.to_datetime(clean_df["date"], errors="coerce")
    if clean_df["date"].isna().any():
        return None, "Every trip must have a valid date."

    clean_df["miles"] = pd.to_numeric(clean_df["miles"], errors="coerce")
    if (
        clean_df["miles"].isna().any()
        or not clean_df["miles"].map(lambda miles: float("-inf") < miles < float("inf")).all()
        or (clean_df["miles"] < 0).any()
    ):
        return None, "Trip miles must be finite, non-negative numbers."

    clean_df["trip_type"] = clean_df["trip_type"].fillna("").astype(str).str.strip().str.lower()
    clean_df["condition"] = clean_df["condition"].fillna("").astype(str).str.strip().str.lower()
    valid_trip_types = set(TRIP_MULTIPLIERS)
    valid_conditions = set(CONDITION_MULTIPLIERS)
    if not clean_df["trip_type"].isin(valid_trip_types).all():
        return None, f"Trip type must be one of: {', '.join(sorted(valid_trip_types))}."
    if not clean_df["condition"].isin(valid_conditions).all():
        return None, f"Condition must be one of: {', '.join(sorted(valid_conditions))}."

    clean_df["date"] = clean_df["date"].dt.strftime("%Y-%m-%d")
    clean_df["miles"] = clean_df["miles"].astype(float)
    return clean_df, None


def build_advisory_cards(df: pd.DataFrame, state: VehicleHealthState) -> list[dict]:
    cards = []
    if df.empty:
        return [{
            "level": "info",
            "title": "No Trip Data Loaded",
            "body": "Log your first trip in the sidebar to see your vehicle wear estimates."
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
    user_api_key = st.session_state.get("user_groq_api_key", "").strip()
    if user_api_key:
        return user_api_key

    try:
        api_key = st.secrets["groq"]["api_key"]
    except (KeyError, StreamlitSecretNotFoundError):
        return None
    return api_key.strip() or None


def clear_user_groq_api_key() -> None:
    st.session_state.pop("user_groq_api_key", None)


st.title("Dynamic Vehicle Component Wear Model")
st.caption("Real-time component health, severity-weighted driving logs, smart advice, and 5,000-mile wear trends.")

preference_cookies = CookieController(key="roadready_preferences")
if "advanced_mode" not in st.session_state:
    saved_mode = st.context.cookies.get("roadready_mode")
    if saved_mode not in {"simple", "advanced"}:
        saved_mode = preference_cookies.get("roadready_mode")
    st.session_state.advanced_mode = saved_mode == "advanced"
if "trips_df" not in st.session_state:
    st.session_state.trips_df = get_empty_trip_df()
if "trip_editor_revision" not in st.session_state:
    st.session_state.trip_editor_revision = 0


def persist_mode_preference() -> None:
    selected_mode = "advanced" if st.session_state.advanced_mode else "simple"
    preference_cookies.set(
        "roadready_mode",
        selected_mode,
        max_age=60 * 60 * 24 * 365,
    )


model_config = WearModelConfig()

# --- Sidebar: Simple trip logging and optional advanced controls ---
with st.sidebar:
    st.toggle(
        "Advanced mode",
        key="advanced_mode",
        on_change=persist_mode_preference,
        help="Show CSV tools, an editable trip log, and detailed wear-model settings.",
    )
    advanced_mode = st.session_state.advanced_mode
    st.header("Log a Trip")

    if advanced_mode:
        uploaded = st.file_uploader("Import Trip Log CSV", type=["csv"])
        if uploaded is not None:
            upload_hash = hashlib.sha256(uploaded.getvalue()).hexdigest()
            if upload_hash != st.session_state.get("last_imported_csv_hash"):
                try:
                    loaded = pd.read_csv(uploaded)
                except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
                    st.error(f"Could not read the CSV: {exc}")
                else:
                    clean_df, validation_error = validate_trip_df(loaded)
                    if validation_error:
                        st.error(f"Could not import the CSV: {validation_error}")
                    else:
                        st.session_state.trips_df = clean_df
                        st.session_state.last_imported_csv_hash = upload_hash
                        st.session_state.trip_editor_revision += 1
                        st.success(f"Imported {len(clean_df)} trips.")
        else:
            st.session_state.last_imported_csv_hash = None

    with st.form("add_trip_form", clear_on_submit=True):
        trip_date = st.date_input("Date", value=date.today())
        trip_miles = st.number_input(
            "Miles driven",
            min_value=0.1,
            max_value=2000.0,
            value=35.0,
            step=5.0,
        )
        if advanced_mode:
            trip_type = st.selectbox(
                "Trip type",
                ["mixed", "city", "highway"],
                index=0,
            )
            condition = st.selectbox(
                "Driving condition",
                ["normal", "aggressive", "towing_mountain", "wet_rough"],
                index=0,
            )
        submitted = st.form_submit_button("Add trip")
        if submitted:
            new_row = pd.DataFrame([{
                "date": trip_date.isoformat(),
                "miles": float(trip_miles),
                "trip_type": trip_type if advanced_mode else "mixed",
                "condition": condition if advanced_mode else "normal",
            }])
            st.session_state.trips_df = pd.concat(
                [st.session_state.trips_df, new_row],
                ignore_index=True,
            )
            st.session_state.trip_editor_revision += 1
            st.rerun()

    with st.expander("AI features (optional)"):
        st.caption(
            "Enter your Groq API key to use AI chat and summaries. "
            "It is kept only for this app session and is not saved to your browser or repository."
        )
        st.markdown("[Get a Groq API key](https://console.groq.com/keys)")
        with st.form("groq_api_key_form", clear_on_submit=True):
            user_api_key = st.text_input(
                "Groq API key",
                type="password",
                autocomplete="new-password",
            )
            save_api_key = st.form_submit_button("Use key for this session")
            if save_api_key:
                if user_api_key.strip():
                    st.session_state.user_groq_api_key = user_api_key.strip()
                    st.success("Your API key is ready for this session.")
                else:
                    st.error("Enter a Groq API key to enable AI features.")
        if st.session_state.get("user_groq_api_key"):
            st.button(
                "Remove my API key",
                key="remove_user_groq_api_key",
                on_click=clear_user_groq_api_key,
            )

    if advanced_mode:
        with st.expander("Wear-model settings"):
            st.caption(
                "Adjust these illustrative baselines and multipliers to explore "
                "different assumptions. They are not manufacturer specifications."
            )
            baseline_values = {
                "oil": st.number_input(
                    "Oil baseline (miles)",
                    min_value=500.0,
                    max_value=50000.0,
                    value=float(COMPONENT_BASELINES_MILES["oil"]),
                    step=500.0,
                ),
                "brakes": st.number_input(
                    "Brake baseline (miles)",
                    min_value=5000.0,
                    max_value=200000.0,
                    value=float(COMPONENT_BASELINES_MILES["brakes"]),
                    step=1000.0,
                ),
                "tires": st.number_input(
                    "Tire baseline (miles)",
                    min_value=5000.0,
                    max_value=200000.0,
                    value=float(COMPONENT_BASELINES_MILES["tires"]),
                    step=1000.0,
                ),
            }
            trip_multiplier_df = st.data_editor(
                pd.DataFrame(TRIP_MULTIPLIERS).T,
                key="custom_trip_multipliers",
                column_config={
                    component: st.column_config.NumberColumn(
                        component.title(),
                        min_value=0.1,
                        max_value=3.0,
                        step=0.05,
                        format="%.2f",
                    )
                    for component in COMPONENT_BASELINES_MILES
                },
                disabled=False,
                num_rows="fixed",
                hide_index=False,
                width="stretch",
            )
            condition_multiplier_df = st.data_editor(
                pd.DataFrame(CONDITION_MULTIPLIERS).T,
                key="custom_condition_multipliers",
                column_config={
                    component: st.column_config.NumberColumn(
                        component.title(),
                        min_value=0.1,
                        max_value=3.0,
                        step=0.05,
                        format="%.2f",
                    )
                    for component in COMPONENT_BASELINES_MILES
                },
                disabled=False,
                num_rows="fixed",
                hide_index=False,
                width="stretch",
            )
            try:
                model_config = WearModelConfig(
                    component_baselines_miles=baseline_values,
                    trip_multipliers={
                        label: {
                            component: float(row[component])
                            for component in COMPONENT_BASELINES_MILES
                        }
                        for label, row in trip_multiplier_df.iterrows()
                    },
                    condition_multipliers={
                        label: {
                            component: float(row[component])
                            for component in COMPONENT_BASELINES_MILES
                        }
                        for label, row in condition_multiplier_df.iterrows()
                    },
                )
            except (TypeError, ValueError) as exc:
                st.error(f"Invalid wear-model settings: {exc}")
                st.stop()

        if st.button("Reset to Sample Data"):
            st.session_state.trips_df = get_default_sample_df()
            st.session_state.trip_editor_revision += 1
            st.rerun()

        if st.button("Clear All Trips", type="secondary"):
            st.session_state.trips_df = get_empty_trip_df()
            st.session_state.trip_editor_revision += 1
            st.rerun()

    with st.expander("Vehicle profile (optional)"):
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

if advanced_mode:
    st.subheader("Editable Trip Log")
    trip_editor_data = st.session_state.trips_df.copy()
    trip_editor_data["date"] = pd.to_datetime(trip_editor_data["date"], errors="coerce")
    edited_trip_df = st.data_editor(
        trip_editor_data,
        key=f"trip_log_editor_{st.session_state.trip_editor_revision}",
        column_config={
            "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
            "miles": st.column_config.NumberColumn(
                "Miles",
                min_value=0.0,
                max_value=1000000.0,
                step=1.0,
            ),
            "trip_type": st.column_config.SelectboxColumn(
                "Trip type",
                options=sorted(TRIP_MULTIPLIERS),
            ),
            "condition": st.column_config.SelectboxColumn(
                "Condition",
                options=sorted(CONDITION_MULTIPLIERS),
            ),
        },
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
    )
    clean_trip_df, trip_validation_error = validate_trip_df(edited_trip_df)
    if trip_validation_error:
        st.error(f"Trip log is invalid: {trip_validation_error}")
        st.stop()
    st.session_state.trips_df = clean_trip_df

# --- Run Wear Simulation ---
df = st.session_state.trips_df.copy()

trip_objs = [
    TripLog(
        date=str(row["date"]),
        miles=float(row["miles"]),
        trip_type=str(row["trip_type"]),
        condition=str(row["condition"]),
    )
    for _, row in df.iterrows()
]

state = simulate_trips(trip_objs, config=model_config)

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
    "wear_model_assumptions": {
        "component_baselines_miles": model_config.component_baselines_miles,
        "trip_type_multipliers": model_config.trip_multipliers,
        "driving_condition_multipliers": model_config.condition_multipliers,
    },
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
        "To enable AI chat and summaries, enter your Groq API key in the sidebar under "
        "**AI features**, or configure it in `.streamlit/secrets.toml`."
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

# --- Trip History ---
if advanced_mode:
    st.download_button(
        label="Export Trip Log CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="vehicle_trips.csv",
        mime="text/csv",
    )
else:
    st.subheader("Recent Trips")
    if df.empty:
        st.info("Your trip history will appear here after you log a drive.")
    else:
        st.dataframe(df.tail(5), use_container_width=True, hide_index=True)
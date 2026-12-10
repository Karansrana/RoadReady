import base64
import hashlib
import html
import json
from datetime import date
from pathlib import Path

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

st.set_page_config(
    page_title="RoadReady | Vehicle Component Monitor",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        --monitor-bg: #050505;
        --monitor-panel: #0a0a0a;
        --monitor-border: #282828;
        --monitor-muted: #858585;
        --monitor-cyan: #00bfeA;
        --monitor-yellow: #ffd400;
        --monitor-pink: #e6007e;
    }

    .stApp,
    [data-testid="stAppViewContainer"] {
        color: #f4f4f2;
    }

    [data-testid="stAppViewContainer"] {
        background-color: var(--monitor-bg);
        background-image:
            linear-gradient(rgba(5, 5, 5, 0.67), rgba(5, 5, 5, 0.78)),
            var(--monitor-scroll-image);
        background-position: center;
        background-size: cover;
        background-attachment: fixed;
    }

    [data-testid="stHeader"] {
        background: var(--monitor-bg);
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 1800px;
        padding: 1.4rem 1.5rem 4rem;
    }

    [data-testid="stSidebar"] > div:first-child {
        background: #090909;
        border-right: 1px solid var(--monitor-border);
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #f4f4f2;
    }

    [data-testid="stSidebar"] input,
    [data-testid="stSidebar"] textarea,
    [data-testid="stSidebar"] [role="combobox"] {
        background: #171717;
        color: #f4f4f2;
    }

    .monitor-header {
        margin: 0 0 1.1rem;
        padding: 1.6rem 1.5rem 1.3rem;
        border: 1px solid var(--monitor-border);
        background-color: #070707;
        background-image:
            linear-gradient(rgba(5, 5, 5, 0.58), rgba(5, 5, 5, 0.78)),
            var(--monitor-hero-image);
        background-position: center 55%;
        background-size: cover;
        text-align: center;
    }

    .monitor-metadata,
    .monitor-section-heading,
    .monitor-micro-label {
        font-family: "Arial Narrow", "Roboto Condensed", sans-serif;
        font-weight: 750;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }

    .monitor-title {
        display: inline-block;
        background: linear-gradient(100deg, #f7f7f5 15%, #c5f8ff 58%, #00bfea 100%);
        background-clip: text;
        color: transparent;
        font-family: "Bodoni Moda", serif;
        font-size: clamp(2.2rem, 6vw, 4.8rem);
        font-weight: 400;
        letter-spacing: 0.13em;
        line-height: 1;
        text-transform: uppercase;
    }

    .monitor-metadata {
        display: flex;
        flex-wrap: wrap;
        justify-content: center;
        gap: 0.65rem 2rem;
        margin-top: 0.9rem;
        color: #929292;
        font-size: 0.6rem;
    }

    .monitor-metadata b {
        margin-right: 0.35rem;
        color: #f1f1ef;
    }

    .monitor-section-heading {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        margin: 1.15rem 0 0.8rem;
        padding: 0 0 0.55rem;
        border-bottom: 1px solid #252525;
        color: #f4f4f2;
        font-size: 0.78rem;
    }

    .monitor-section-count {
        color: #888;
        font-size: 0.68rem;
    }

    .service-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.75rem;
        margin-bottom: 1.5rem;
    }

    .service-card {
        min-height: 92px;
        padding: 0.75rem 0.9rem;
        border-top: 3px solid #d5d5d5;
        background: #f0f0ef;
        color: #080808;
        clip-path: polygon(0 0, calc(100% - 13px) 0, 100% 13px, 100% 100%, 0 100%);
    }

    .service-card.urgent { border-top-color: var(--monitor-pink); }
    .service-card.watch { border-top-color: var(--monitor-yellow); }
    .service-card.good { border-top-color: var(--monitor-cyan); }

    .service-card .monitor-micro-label {
        padding-bottom: 0.35rem;
        border-bottom: 1px solid #b9b9b9;
        color: #414141;
        font-size: 0.52rem;
    }

    .service-card h3 {
        margin: 0.35rem 0 0.2rem;
        color: #080808 !important;
        font-size: 0.8rem;
        font-weight: 850;
        letter-spacing: 0.035em;
        text-transform: uppercase;
    }

    .service-card p {
        margin: 0;
        color: #454545;
        font-size: 0.59rem;
        text-transform: uppercase;
    }

    .component-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        border-top: 1px solid #2a2a2a;
        border-left: 1px solid #2a2a2a;
    }

    .component-card {
        min-width: 0;
        border-right: 1px solid #2a2a2a;
        border-bottom: 1px solid #2a2a2a;
        background: #080808;
    }

    .component-visual {
        position: relative;
        display: grid;
        min-height: 132px;
        place-items: center;
        overflow: hidden;
        border-bottom: 1px solid #171717;
        background-color: #090909;
        background-image:
            linear-gradient(45deg, #0d0d0d 25%, transparent 25%, transparent 75%, #0d0d0d 75%),
            linear-gradient(45deg, #0d0d0d 25%, transparent 25%, transparent 75%, #0d0d0d 75%);
        background-position: 0 0, 8px 8px;
        background-size: 16px 16px;
    }

    .component-marker {
        position: absolute;
        top: 0.65rem;
        right: 0.7rem;
        width: 9px;
        height: 9px;
        background: var(--component-accent);
    }

    .component-icon {
        width: 62px;
        height: 62px;
        color: var(--component-accent);
        opacity: 0.72;
    }

    .component-axis-label {
        position: absolute;
        bottom: 0.55rem;
        left: 0.5rem;
        color: #777;
        font-size: 0.48rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        writing-mode: vertical-rl;
    }

    .component-info {
        padding: 0.75rem 0.8rem 0.8rem;
    }

    .component-info h3 {
        overflow: hidden;
        margin: 0 0 0.55rem;
        color: #f4f4f2;
        font-size: 0.82rem;
        font-weight: 850;
        letter-spacing: 0.035em;
        text-overflow: ellipsis;
        text-transform: uppercase;
        white-space: nowrap;
    }

    .component-data {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.55rem;
    }

    .component-data span {
        display: block;
        color: #7f7f7f;
        font-size: 0.48rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }

    .component-data strong {
        display: block;
        margin-top: 0.12rem;
        color: #f4f4f2;
        font-size: 0.62rem;
        font-weight: 750;
        text-transform: uppercase;
    }

    .monitor-note {
        margin: -0.3rem 0 0.8rem;
        color: #777;
        font-size: 0.65rem;
    }

    [data-testid="stProgress"] > div > div {
        border-radius: 0;
    }

    [data-testid="stExpander"] {
        border-color: #292929;
        border-radius: 2px;
        background: #090909;
    }

    [data-testid="stButton"] > button,
    [data-testid="stDownloadButton"] > button,
    [data-testid="stFormSubmitButton"] > button {
        border-radius: 2px;
        font-weight: 700;
        text-transform: uppercase;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #292929;
        border-radius: 0;
    }

    h2,
    h3 {
        color: #f4f4f2 !important;
        font-weight: 850;
        letter-spacing: 0.035em;
        text-transform: uppercase;
    }

    .monitor-progress {
        height: 3px;
        margin-top: 0.65rem;
        background: #282828;
    }

    .monitor-progress span {
        display: block;
        height: 100%;
        background: var(--component-accent);
    }

    .monitor-divider {
        height: 1px;
        margin: 1.1rem 0;
        background: #242424;
    }

    .st-key-trip-controls-panel {
        border-color: #292929;
        border-radius: 2px;
        background: #090909;
    }

    .st-key-trip-controls-panel [data-testid="stForm"] {
        padding: 0;
        border: 0;
        background: transparent;
    }

    .trip-entry-heading {
        margin: 0 0 0.8rem;
        padding-bottom: 0.55rem;
        border-bottom: 1px solid #252525;
    }

    .trip-entry-overline {
        margin-bottom: 0.2rem;
        color: var(--monitor-cyan);
        font-size: 0.55rem;
        font-weight: 750;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }

    .trip-entry-title {
        color: #f4f4f2;
        font-size: 0.82rem;
        font-weight: 850;
        letter-spacing: 0.035em;
        text-transform: uppercase;
    }

    [data-testid="stChatInput"] {
        border-color: #393939;
        border-radius: 2px;
        background: #101010;
    }

    [data-testid="stAlert"] {
        border-radius: 2px;
    }

    @media (max-width: 900px) {
        .component-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }

    @media (max-width: 600px) {
        [data-testid="stMainBlockContainer"] {
            padding: 0.8rem 0.75rem 3rem;
        }

        [data-testid="stAppViewContainer"] {
            background-attachment: scroll;
        }

        .monitor-header {
            padding: 1.1rem 0.9rem;
        }

        .service-grid {
            grid-template-columns: 1fr;
        }

        .component-grid {
            grid-template-columns: 1fr 1fr;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

static_assets = Path(__file__).resolve().parent / "static"
hero_image_data = base64.b64encode(
    (static_assets / "roadready-hero.jpg").read_bytes()
).decode("ascii")
scroll_image_data = base64.b64encode(
    (static_assets / "roadready-scroll.jpg").read_bytes()
).decode("ascii")
title_font_data = base64.b64encode(
    (static_assets / "bodoni-moda-regular-latin.woff2").read_bytes()
).decode("ascii")
st.markdown(
    f"""
    <style>
    @font-face {{
        font-family: "Bodoni Moda";
        src: url("data:font/woff2;base64,{title_font_data}") format("woff2");
        font-style: normal;
        font-weight: 400;
        font-display: swap;
    }}
    :root {{
        --monitor-hero-image: url("data:image/jpeg;base64,{hero_image_data}");
        --monitor-scroll-image: url("data:image/jpeg;base64,{scroll_image_data}");
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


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
            "body": "Log your first trip in the panel above to see your vehicle wear estimates."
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

monitor_header_slot = st.empty()
trip_controls_slot = st.empty()
with trip_controls_slot.container(border=True, key="trip-controls-panel"):
    heading_columns = st.columns([3, 1])
    with heading_columns[0]:
        st.markdown(
            """
            <div class="trip-entry-heading">
                <div class="trip-entry-overline">QUICK ENTRY / TRIP LOG</div>
                <div class="trip-entry-title">Log a Trip</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with heading_columns[1]:
        st.toggle(
            "Advanced mode",
            key="advanced_mode",
            on_change=persist_mode_preference,
            help="Show CSV tools, an editable trip log, and detailed wear-model settings.",
        )

    advanced_mode = st.session_state.advanced_mode
    with st.form("add_trip_form", clear_on_submit=True):
        trip_columns = st.columns(2)
        with trip_columns[0]:
            trip_date = st.date_input("Date", value=date.today())
        with trip_columns[1]:
            trip_miles = st.number_input(
                "Miles driven",
                min_value=0.1,
                max_value=2000.0,
                value=35.0,
                step=5.0,
            )
        if advanced_mode:
            detail_columns = st.columns(2)
            with detail_columns[0]:
                trip_type = st.selectbox(
                    "Trip type",
                    ["mixed", "city", "highway"],
                    index=0,
                )
            with detail_columns[1]:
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

    with st.expander("Demo data tools"):
        st.caption(
            "Demo trips are artificial. Loading them replaces the current trip log; "
            "clearing removes all trips from this session."
        )
        demo_columns = st.columns(2)
        with demo_columns[0]:
            if st.button("Load Demo Data"):
                st.session_state.trips_df = get_default_sample_df()
                st.session_state.trip_editor_revision += 1
                st.rerun()
        with demo_columns[1]:
            if st.button("Clear Trip Log", type="secondary"):
                st.session_state.trips_df = get_empty_trip_df()
                st.session_state.trip_editor_revision += 1
                st.rerun()

    if advanced_mode:
        with st.expander("Advanced trip controls", expanded=False):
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

# --- Sidebar: optional AI and vehicle settings ---
with st.sidebar:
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
    with st.expander("Advanced trip log editor", expanded=False):
        trip_editor_data = st.session_state.trips_df.copy()
        trip_editor_data["date"] = pd.to_datetime(
            trip_editor_data["date"],
            errors="coerce",
        )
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

vehicle_profile = st.session_state.get("vehicle_profile", {})
vehicle_name = " ".join(
    str(vehicle_profile.get(part, "")).strip()
    for part in ("year", "make", "model", "trim")
    if str(vehicle_profile.get(part, "")).strip()
)
vehicle_name = html.escape(vehicle_name or "PROFILE NOT SET")
last_trip_date = (
    str(pd.to_datetime(df["date"], errors="coerce").max().date())
    if not df.empty else "NO TRIPS LOGGED"
)

with monitor_header_slot.container():
    st.markdown(
        f"""
        <header class="monitor-header">
            <div class="monitor-title">RoadReady</div>
            <div class="monitor-metadata">
                <span><b>Vehicle:</b> {vehicle_name}</span>
                <span><b>Trips:</b> {len(df):02d}</span>
                <span><b>Actual Miles:</b> {state.total_actual_miles:,.0f}</span>
                <span><b>Last Entry:</b> {html.escape(last_trip_date)}</span>
                <span><b>Updated:</b> {date.today().isoformat()}</span>
            </div>
        </header>
        """,
        unsafe_allow_html=True,
    )

service_items = [
    ("Brake pad inspection", state.brake_pad_pct, 25.0, 40.0),
    ("Engine oil + filter", state.oil_life_pct, 20.0, 45.0),
    ("Tire tread check", state.tire_tread_pct, 25.0, 40.0),
]
service_cards = []
for index, (name, health, urgent_limit, watch_limit) in enumerate(service_items, start=1):
    if health < urgent_limit:
        status_class, status_text = "urgent", "INSPECT SOON"
        detail = f"{health:.1f}% ESTIMATED LIFE REMAINS"
    elif health < watch_limit:
        status_class, status_text = "watch", "PLAN / MONITOR"
        detail = f"{health:.1f}% ESTIMATED LIFE REMAINS"
    else:
        status_class, status_text = "good", "WITHIN RANGE"
        detail = f"{health:.1f}% ESTIMATED LIFE REMAINS"
    service_cards.append(
        f"""
        <article class="service-card {status_class}">
            <div class="monitor-micro-label">{status_text} / SERVICE {index:02d}</div>
            <h3>{name}</h3>
            <p>{detail}</p>
        </article>
        """.replace("\n", "")
    )

st.markdown(
    f"""
    <div class="monitor-section-heading">
        <span>Upcoming Service Reminders</span>
        <span class="monitor-section-count">{len(service_cards):02d}</span>
    </div>
    <div class="monitor-note">
        Estimated from logged trips only; not a maintenance schedule or physical inspection.
    </div>
    <div class="service-grid">{''.join(service_cards)}</div>
    """,
    unsafe_allow_html=True,
)

average_multiplier = (
    state.total_effective_miles / state.total_actual_miles
    if state.total_actual_miles else 1.0
)
component_items = [
    {
        "title": "Engine Oil Quality",
        "value": state.oil_life_pct,
        "left_label": "Life remaining",
        "left_value": f"{state.oil_life_pct:.1f}%",
        "right_label": "Model baseline",
        "right_value": f"{model_config.component_baselines_miles['oil']:,.0f} mi",
        "accent": "#00bfea",
        "axis": "OIL / CONDITION",
        "icon": (
            '<svg class="component-icon" viewBox="0 0 64 64" fill="none" '
            'aria-hidden="true"><path d="M32 7C24 19 14 29 14 41a18 18 0 0 0 36 0C50 29 40 19 32 7Z" '
            'stroke="currentColor" stroke-width="2.5"/><path d="M23 42c0 5 4 9 9 9" '
            'stroke="currentColor" stroke-width="2.5" stroke-linecap="round"/></svg>'
        ),
    },
    {
        "title": "Brake Pad Health",
        "value": state.brake_pad_pct,
        "left_label": "Pad health",
        "left_value": f"{state.brake_pad_pct:.1f}%",
        "right_label": "Actual miles",
        "right_value": f"{state.total_actual_miles:,.0f} mi",
        "accent": "#ffd400",
        "axis": "BRAKING / WEAR",
        "icon": (
            '<svg class="component-icon" viewBox="0 0 64 64" fill="none" '
            'aria-hidden="true"><circle cx="32" cy="32" r="23" stroke="currentColor" '
            'stroke-width="2.5"/><circle cx="32" cy="32" r="12" stroke="currentColor" '
            'stroke-width="2"/><circle cx="32" cy="32" r="3" fill="currentColor"/></svg>'
        ),
    },
    {
        "title": "Tire Tread Health",
        "value": state.tire_tread_pct,
        "left_label": "Tread health",
        "left_value": f"{state.tire_tread_pct:.1f}%",
        "right_label": "Effective miles",
        "right_value": f"{state.total_effective_miles:,.0f} mi",
        "accent": "#00bfea",
        "axis": "TIRES / TRACTION",
        "icon": (
            '<svg class="component-icon" viewBox="0 0 64 64" fill="none" '
            'aria-hidden="true"><circle cx="32" cy="32" r="23" stroke="currentColor" '
            'stroke-width="7"/><circle cx="32" cy="32" r="11" stroke="currentColor" '
            'stroke-width="2"/><path d="M32 9v8m0 30v8M9 32h8m30 0h8M16 16l6 6m20 20 6 6m0-32-6 6m-20 20-6 6" '
            'stroke="currentColor" stroke-width="2"/></svg>'
        ),
    },
    {
        "title": "Driving Profile",
        "value": min(100.0, average_multiplier / 3.0 * 100.0),
        "left_label": "Average wear factor",
        "left_value": f"{average_multiplier:.2f}x",
        "right_label": "Trips logged",
        "right_value": f"{len(df):02d}",
        "accent": "#e6007e",
        "axis": "TRIP / SEVERITY",
        "icon": (
            '<svg class="component-icon" viewBox="0 0 64 64" fill="none" '
            'aria-hidden="true"><path d="M9 49h46M12 43l12-13 9 7 18-21" '
            'stroke="currentColor" stroke-width="2.5" stroke-linecap="square" '
            'stroke-linejoin="miter"/><path d="M42 16h9v9" stroke="currentColor" '
            'stroke-width="2.5"/></svg>'
        ),
    },
]
component_cards = []
for item in component_items:
    progress_width = max(0.0, min(100.0, item["value"]))
    component_cards.append(
        f"""
        <article class="component-card">
            <div class="component-visual" style="--component-accent:{item['accent']}">
                <span class="component-marker"></span>
                {item['icon']}
                <span class="component-axis-label">{item['axis']}</span>
            </div>
            <div class="component-info">
                <h3>{item['title']}</h3>
                <div class="component-data">
                    <div><span>{item['left_label']}</span><strong>{item['left_value']}</strong></div>
                    <div><span>{item['right_label']}</span><strong>{item['right_value']}</strong></div>
                </div>
                <div class="monitor-progress" style="--component-accent:{item['accent']}">
                    <span style="width:{progress_width:.1f}%"></span>
                </div>
            </div>
        </article>
        """.replace("\n", "")
    )

st.markdown(
    f"""
    <div class="monitor-section-heading">
        <span>Component Wear Status</span>
        <span class="monitor-section-count">{len(component_cards):02d} TOTAL</span>
    </div>
    <div class="component-grid">{''.join(component_cards)}</div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="monitor-divider"></div>', unsafe_allow_html=True)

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
                color=alt.Color(
                    "Component:N",
                    title="Component",
                    scale=alt.Scale(
                        domain=["Engine Oil (%)", "Brake Pads (%)", "Tire Tread (%)"],
                        range=["#00bfea", "#ffd400", "#e6007e"],
                    ),
                ),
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
st.markdown(
    '<div class="monitor-section-heading"><span>RoadReady AI Assistant</span></div>',
    unsafe_allow_html=True,
)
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
st.markdown(
    f"""
    <div class="monitor-section-heading">
        <span>Trip Log History</span>
        <span class="monitor-section-count">{len(df):02d} ENTRIES</span>
    </div>
    """,
    unsafe_allow_html=True,
)
if advanced_mode:
    st.download_button(
        label="Export Trip Log CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="vehicle_trips.csv",
        mime="text/csv",
    )

if df.empty:
    st.info("Your trip history will appear here after you log a drive.")
else:
    history_df = df.tail(12).rename(columns={
        "date": "Date",
        "miles": "Miles",
        "trip_type": "Trip type",
        "condition": "Driving condition",
    })
    st.dataframe(history_df, use_container_width=True, hide_index=True)
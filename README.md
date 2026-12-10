# Dynamic Vehicle Component Wear Model

A Python and Streamlit project that estimates real-time wear for engine oil, brake pads, and tire tread from trip mileage and driving conditions.

## Features

- Severity-weighted wear calculations for city, highway, and mixed trips
- Separate multipliers for normal, aggressive, towing/mountain, and wet/rough driving
- Engine oil, brake pad, and tire health percentages
- Simple mode for quick trip logging, with Advanced mode for CSV import/export, editable trip history, and model tuning
- Browser-local preference for remembering whether Advanced mode is enabled
- Smart maintenance advisory cards
- Component health trend chart with bounded 1,000-, 2,500-, and 5,000-mile views
- Groq-powered, session-only AI chat about dashboard estimates and general maintenance
- Optional one-time AI summary

## How It Works

The model starts each component at 100% health and applies a percentage drop for every trip:

`drop = (trip miles x combined severity multiplier / component baseline miles) x 100`

Combined severity is the trip-type multiplier multiplied by the driving-condition multiplier. The result is capped between 0.4x and 3.0x.

| Component | Baseline lifespan |
|---|---:|
| Engine oil | 7,500 standard effective miles |
| Brake pads | 40,000 standard effective miles |
| Tire tread | 50,000 standard effective miles |

These estimates are illustrative rather than manufacturer specifications. Always follow the vehicle manufacturer's maintenance schedule.

Advanced mode lets experienced users change component baselines and trip/condition multipliers. Those custom assumptions feed both the dashboard calculations and AI context; they are still estimates, not manufacturer guidance.

## Run Locally

Requires Python 3.10 or newer.

```powershell
py -3 -m pip install -r requirements.txt
py -3 -m streamlit run app.py
```

Open the local URL printed by Streamlit. The app starts in Simple mode with an empty trip history. Log trips in the dashboard's Trip Log panel; Simple mode assumes mixed driving and normal conditions. Turn on Advanced mode from that same panel to show the detailed controls below.

Advanced mode provides CSV import/export, an editable trip table, detailed trip type and driving-condition entry, and adjustable wear-model assumptions. CSV import and wear-model settings are under Advanced trip controls in the Trip Log panel. Use Demo data tools in the same panel to load artificial trips for a demo or clear the current session's trip log; loading demo data replaces the existing log. The mode preference is stored in a browser cookie on that device; trip data itself remains in the current Streamlit session. You can also use `sample_trips.csv` with the CSV importer.

CSV columns:

```text
date,miles,trip_type,condition
2026-01-03,180,highway,normal
2026-01-05,65,city,aggressive
```

Valid trip types are `city`, `highway`, and `mixed`. Valid conditions are `normal`, `aggressive`, `towing_mountain`, and `wet_rough`.

## Groq AI Assistant

The app includes an AI chat assistant for questions about the current dashboard and general vehicle maintenance concepts. An optional year/make/model/trim profile can help tailor web searches; no VIN is requested. Groq's built-in browser search is available to the assistant for vehicle-specific reported issues and other time-sensitive claims. Answers show links when search sources are returned, and the assistant is instructed to distinguish anecdotal reports from evidence of prevalence.

The assistant uses aggregate trip patterns, component estimates, existing advisories, and the optional vehicle profile as context; it does not send the full trip CSV. Chat history lasts only for the current Streamlit session and is cleared if the dashboard context changes. Only recent conversation messages are sent to Groq with each question. The assistant is informational, not a diagnosis.

Suggested questions are shown in the app. A one-time AI summary is also available in an expander. To use these features, open **AI features** in the sidebar and enter your own [Groq API key](https://console.groq.com/keys); the key is held only in the current Streamlit session and can be removed from the same panel. It is not stored in a browser cookie or written to the repository. When using a hosted copy of the app, enter your key only if you trust that app's operator; AI requests send the key and prompt to Groq. Browser search and AI use are subject to Groq's current availability, usage limits, and terms; if a usage limit is reached, wait and retry or check account limits.

Alternatively, the app owner can provide a default key through `.streamlit/secrets.toml` locally or the hosting provider's secrets settings:

```toml
[groq]
api_key = "your-groq-api-key"
```

Keep this file private; it is excluded by `.gitignore`. A key entered in the app takes precedence over the configured default. Groq is contacted only when you submit a chat question or explicitly request a one-time summary.

## Test

```powershell
py -3 -m pytest
```

## Terminal Mode

```powershell
py -3 wear_model.py
```

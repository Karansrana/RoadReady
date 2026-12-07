# Dynamic Vehicle Component Wear Model

A Python and Streamlit project that estimates real-time wear for engine oil, brake pads, and tire tread from trip mileage and driving conditions.

## Features

- Severity-weighted wear calculations for city, highway, and mixed trips
- Separate multipliers for normal, aggressive, towing/mountain, and wet/rough driving
- Engine oil, brake pad, and tire health percentages
- CSV upload and manual trip entry
- Smart maintenance advisory cards
- Component health trend chart with bounded 1,000-, 2,500-, and 5,000-mile views
- Optional Groq-powered explanation of component estimates and trip patterns
- Downloadable current trip log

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

## Run Locally

Requires Python 3.10 or newer.

```powershell
py -3 -m pip install -r requirements.txt
py -3 -m streamlit run app.py
```

Open the local URL printed by Streamlit. Use `sample_trips.csv` to try the CSV uploader.

CSV columns:

```text
date,miles,trip_type,condition
2026-01-03,180,highway,normal
2026-01-05,65,city,aggressive
```

Valid trip types are `city`, `highway`, and `mixed`. Valid conditions are `normal`, `aggressive`, `towing_mountain`, and `wet_rough`.

## Optional Groq AI Summary

The app can generate a brief explanation based on aggregate trip patterns, component estimates, and existing advisories. It does not send the full trip CSV. The model's output is informational, not a diagnosis.

Create `.streamlit/secrets.toml` locally:

```toml
[groq]
api_key = "your-groq-api-key"
```

Keep this file private; it is excluded by `.gitignore`. For a hosted deployment, configure the same TOML in the host's secrets settings. The AI summary is generated only when you click its button, and API usage may be subject to Groq's current limits and terms.

## Test

```powershell
py -3 -m pytest
```

## Terminal Mode

```powershell
py -3 wear_model.py
```

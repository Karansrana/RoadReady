import json
from typing import Any

from groq import Groq

GROQ_MODEL = "llama-3.3-70b-versatile"


def generate_maintenance_summary(api_key: str, context: dict[str, Any]) -> str:
    if not api_key.strip():
        raise ValueError("A Groq API key is required.")

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a concise vehicle maintenance explainer. Explain only the "
                    "provided app estimates and trip-pattern data. Do not recalculate "
                    "health percentages, invent measurements, diagnose faults, or claim "
                    "that estimated health is a physical inspection. Give a brief "
                    "summary and practical, cautious next steps. State that the model "
                    "is illustrative and advise following the owner's manual or asking "
                    "a qualified mechanic for maintenance decisions."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Summarize this vehicle wear-model data for the driver:\n"
                    f"{json.dumps(context, sort_keys=True)}"
                ),
            },
        ],
        temperature=0.2,
        max_tokens=300,
    )
    summary = response.choices[0].message.content
    if not isinstance(summary, str) or not summary.strip():
        raise RuntimeError("Groq returned an empty summary.")
    return summary.strip()

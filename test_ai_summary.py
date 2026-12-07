from types import SimpleNamespace

import pytest

import ai_summary


def test_generate_summary_sends_context_and_returns_text(monkeypatch):
    captured = {}

    def fake_groq(*, api_key):
        captured["api_key"] = api_key

        def create(**kwargs):
            captured["request"] = kwargs
            message = SimpleNamespace(content="  Summary text.  ")
            choice = SimpleNamespace(message=message)
            return SimpleNamespace(choices=[choice])

        return SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create),
            ),
        )

    monkeypatch.setattr(ai_summary, "Groq", fake_groq)
    context = {"trips_logged": 3, "component_health_percent": {"brake_pads": 98.0}}

    result = ai_summary.generate_maintenance_summary("test-key", context)

    assert result == "Summary text."
    assert captured["api_key"] == "test-key"
    assert captured["request"]["model"] == ai_summary.GROQ_MODEL
    assert '"trips_logged": 3' in captured["request"]["messages"][1]["content"]


def test_generate_summary_rejects_empty_key():
    with pytest.raises(ValueError, match="API key is required"):
        ai_summary.generate_maintenance_summary("  ", {})


def test_generate_summary_rejects_empty_response(monkeypatch):
    def fake_groq(*, api_key):
        message = SimpleNamespace(content=" ")
        choice = SimpleNamespace(message=message)
        return SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kwargs: SimpleNamespace(choices=[choice]),
                ),
            ),
        )

    monkeypatch.setattr(ai_summary, "Groq", fake_groq)

    with pytest.raises(RuntimeError, match="empty summary"):
        ai_summary.generate_maintenance_summary("test-key", {})

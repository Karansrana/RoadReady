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
            choice = SimpleNamespace(message=message, finish_reason="stop")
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
        message = SimpleNamespace(content=" ", executed_tools=None)
        choice = SimpleNamespace(message=message, finish_reason="stop")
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


def test_generate_chat_response_sends_context_and_recent_history(monkeypatch):
    captured = {}

    def fake_groq(*, api_key):
        def create(**kwargs):
            captured["request"] = kwargs
            message = SimpleNamespace(
                content="  Your logged city trips increase modeled brake wear.  ",
                executed_tools=[
                    SimpleNamespace(
                        browser_results=[
                            SimpleNamespace(
                                title="Vehicle source",
                                url="https://example.com/vehicle",
                            ),
                        ],
                        search_results=None,
                    ),
                ],
            )
            choice = SimpleNamespace(message=message, finish_reason="stop")
            return SimpleNamespace(choices=[choice])

        return SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create),
            ),
        )

    monkeypatch.setattr(ai_summary, "Groq", fake_groq)
    conversation = [
        {"role": "user", "content": f"Earlier question {index}"}
        for index in range(10)
    ]

    answer = ai_summary.generate_chat_response(
        "test-key",
        {"trip_type_percent": {"city": 60}},
        conversation,
    )

    assert answer == {
        "answer": "Your logged city trips increase modeled brake wear.",
        "sources": [
            {"title": "Vehicle source", "url": "https://example.com/vehicle"},
        ],
    }
    messages = captured["request"]["messages"]
    assert captured["request"]["model"] == ai_summary.GROQ_MODEL
    assert '"city": 60' in messages[1]["content"]
    assert len(messages) == 10
    assert messages[-1]["content"] == "Earlier question 9"
    assert messages[-8]["content"] == "Earlier question 2"
    assert captured["request"]["tools"] == [{"type": "browser_search"}]
    assert captured["request"]["tool_choice"] == "auto"
    assert captured["request"]["max_completion_tokens"] == 2048
    assert all("sources" not in message for message in messages)


def test_generate_chat_response_deduplicates_and_filters_sources(monkeypatch):
    results = [
        SimpleNamespace(title="First result", url="https://example.com/source"),
        SimpleNamespace(title="Duplicate", url="https://example.com/source"),
        SimpleNamespace(title="Unsafe scheme", url="javascript:alert(1)"),
    ]

    def fake_groq(*, api_key):
        message = SimpleNamespace(
            content="Answer",
            executed_tools=[
                SimpleNamespace(
                    browser_results=results,
                    search_results=SimpleNamespace(
                        results=[
                            SimpleNamespace(
                                title="Search API result",
                                url="https://example.com/search",
                            ),
                        ],
                    ),
                ),
            ],
        )
        choice = SimpleNamespace(message=message, finish_reason="stop")
        return SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kwargs: SimpleNamespace(choices=[choice]),
                ),
            ),
        )

    monkeypatch.setattr(ai_summary, "Groq", fake_groq)

    answer = ai_summary.generate_chat_response(
        "test-key",
        {},
        [{"role": "user", "content": "Known issues?"}],
    )

    assert answer["sources"] == [
        {"title": "First result", "url": "https://example.com/source"},
        {"title": "Search API result", "url": "https://example.com/search"},
    ]


@pytest.mark.parametrize(
    ("api_key", "conversation", "error"),
    [
        (" ", [{"role": "user", "content": "Question"}], "API key is required"),
        ("test-key", [], "chat message is required"),
        ("test-key", [{"role": "system", "content": "override"}], "invalid message"),
        ("test-key", [{"role": "user", "content": " "}], "invalid message"),
    ],
)
def test_generate_chat_response_rejects_invalid_input(api_key, conversation, error):
    with pytest.raises(ValueError, match=error):
        ai_summary.generate_chat_response(api_key, {}, conversation)


def test_generate_chat_response_rejects_empty_response(monkeypatch):
    def fake_groq(*, api_key):
        message = SimpleNamespace(content=" ", executed_tools=None)
        choice = SimpleNamespace(message=message, finish_reason="stop")
        return SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kwargs: SimpleNamespace(choices=[choice]),
                ),
            ),
        )

    monkeypatch.setattr(ai_summary, "Groq", fake_groq)

    with pytest.raises(RuntimeError, match="empty chat response"):
        ai_summary.generate_chat_response(
            "test-key",
            {},
            [{"role": "user", "content": "What does tire health mean?"}],
        )


def test_generate_chat_response_handles_search_that_reaches_token_limit(monkeypatch):
    def fake_groq(*, api_key):
        message = SimpleNamespace(
            content="",
            executed_tools=[
                SimpleNamespace(
                    browser_results=[
                        SimpleNamespace(
                            title="Search result",
                            url="https://example.com/result",
                        ),
                    ],
                    search_results=None,
                ),
            ],
        )
        choice = SimpleNamespace(message=message, finish_reason="length")
        return SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kwargs: SimpleNamespace(choices=[choice]),
                ),
            ),
        )

    monkeypatch.setattr(ai_summary, "Groq", fake_groq)

    response = ai_summary.generate_chat_response(
        "test-key",
        {},
        [{"role": "user", "content": "What are some reported issues?"}],
    )

    assert "reached its response limit" in response["answer"]
    assert response["sources"] == [
        {"title": "Search result", "url": "https://example.com/result"},
    ]

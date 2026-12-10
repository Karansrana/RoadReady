from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_advanced_controls_are_hidden_until_enabled():
    app_path = Path(__file__).with_name("app.py")
    app = AppTest.from_file(str(app_path)).run(timeout=20)

    assert not app.exception
    assert app.toggle[0].label == "Advanced mode"
    assert app.toggle[0].value is False
    assert not app.get("file_uploader")
    assert not app.get("data_editor")
    assert not app.get("download_button")

    app.toggle[0].set_value(True).run(timeout=20)

    assert not app.exception
    assert app.toggle[0].value is True
    assert [widget.label for widget in app.get("file_uploader")] == [
        "Import Trip Log CSV"
    ]
    assert [widget.label for widget in app.selectbox] == [
        "Trip type",
        "Driving condition",
    ]
    assert len(app.get("data_editor")) == 3
    assert [widget.label for widget in app.get("download_button")] == [
        "Export Trip Log CSV"
    ]


def test_trip_form_adds_a_simple_trip():
    app_path = Path(__file__).with_name("app.py")
    app = AppTest.from_file(str(app_path)).run(timeout=20)

    assert not app.exception
    app.number_input[0].set_value(45.0)
    next(
        widget
        for widget in app.get("form_submit_button")
        if widget.label == "Add trip"
    ).click().run(timeout=20)

    assert not app.exception
    trip = app.session_state["trips_df"].iloc[0]
    assert trip["miles"] == 45.0
    assert trip["trip_type"] == "mixed"
    assert trip["condition"] == "normal"


def test_demo_data_can_be_loaded_and_cleared_in_simple_mode():
    app_path = Path(__file__).with_name("app.py")
    app = AppTest.from_file(str(app_path)).run(timeout=20)

    assert not app.exception
    assert not app.toggle[0].value
    next(widget for widget in app.button if widget.label == "Load Demo Data").click()
    app.run(timeout=20)

    assert not app.exception
    demo_trips = app.session_state["trips_df"]
    assert len(demo_trips) >= 40
    assert demo_trips["miles"].sum() >= 5400
    assert set(demo_trips["trip_type"]) <= {"city", "highway", "mixed"}
    assert set(demo_trips["condition"]) <= {
        "normal",
        "aggressive",
        "towing_mountain",
        "wet_rough",
    }

    next(widget for widget in app.button if widget.label == "Clear Trip Log").click()
    app.run(timeout=20)

    assert not app.exception
    assert app.session_state["trips_df"].empty


def test_user_can_set_and_remove_groq_key_for_session():
    app_path = Path(__file__).with_name("app.py")
    app = AppTest.from_file(str(app_path)).run(timeout=20)

    assert not app.exception
    assert [widget.label for widget in app.text_input if widget.label == "Groq API key"]

    api_key_input = next(
        widget for widget in app.text_input if widget.label == "Groq API key"
    )
    api_key_input.set_value("test-groq-key")
    save_button = next(
        widget
        for widget in app.get("form_submit_button")
        if widget.label == "Use key for this session"
    )
    save_button.click().run(timeout=20)

    assert not app.exception
    assert app.session_state["user_groq_api_key"] == "test-groq-key"
    assert any(
        widget.label == "Remove my API key"
        for widget in app.button
    )

    next(
        widget
        for widget in app.button
        if widget.label == "Remove my API key"
    ).click().run(timeout=20)

    assert not app.exception
    assert "user_groq_api_key" not in app.session_state

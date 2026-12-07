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
    assert len(app.get("data_editor")) == 3
    assert [widget.label for widget in app.get("download_button")] == [
        "Export Trip Log CSV"
    ]

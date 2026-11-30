"""Tests for the command-line helpers in agents/_cli.py. Nothing here calls a model."""

import io
import sys

import pytest

from agents import _cli


def test_use_utf8_output_lets_a_cp1252_stream_print_the_sdk_symbols(monkeypatch):
    # What Windows gives a script whose output goes to a file.
    out_bytes, err_bytes = io.BytesIO(), io.BytesIO()
    out = io.TextIOWrapper(out_bytes, encoding="cp1252", newline="\n")
    err = io.TextIOWrapper(err_bytes, encoding="cp1252", newline="\n")
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    with pytest.raises(UnicodeEncodeError):
        print("✅ passed", file=out)

    _cli.use_utf8_output()
    print("✅ passed")
    print("❌ failed", file=sys.stderr)
    out.flush()
    err.flush()

    assert out_bytes.getvalue().decode("utf-8").endswith("✅ passed\n")
    assert err_bytes.getvalue().decode("utf-8") == "❌ failed\n"


def test_get_llm_names_the_missing_settings(monkeypatch):
    for name in _cli.MODEL_PROXY_SETTINGS:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit) as excinfo:
        _cli.get_llm({}, "google/gemini-3.1-flash-lite-preview")
    message = str(excinfo.value)
    assert "google/gemini-3.1-flash-lite-preview" in message
    for name in _cli.MODEL_PROXY_SETTINGS:
        assert name in message


def test_get_llm_points_at_llms_available_when_settings_exist(monkeypatch):
    for name in _cli.MODEL_PROXY_SETTINGS:
        monkeypatch.setenv(name, "set")
    with pytest.raises(SystemExit, match="Add it to LLMS_AVAILABLE"):
        _cli.get_llm({}, "example/model")


def test_get_llm_returns_an_available_model():
    model = object()
    assert _cli.get_llm({"example/model": model}, "example/model") is model

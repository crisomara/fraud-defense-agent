"""Tests for the command-line helpers in agents/_cli.py. Nothing here calls a model."""

import io
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agents import _cli

ROOT = Path(__file__).resolve().parent.parent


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


@pytest.mark.parametrize("module", ["agents.baseline_task", "agents.hardened_task", "scripts.run_comparison"])
def test_entry_points_name_a_missing_llm_default(tmp_path, module):
    # With the proxy settings present, the real SDK reads os.environ["LLM_DEFAULT"] at
    # import time. A stand-in package does the same, so this never depends on a local .env.
    fake_sdk = tmp_path / "kaggle_benchmarks"
    fake_sdk.mkdir()
    (fake_sdk / "__init__.py").write_text('import os\n\nos.environ["LLM_DEFAULT"]\n', encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in _cli.MODEL_PROXY_SETTINGS}
    env.update(
        PYTHONPATH=str(tmp_path),
        MODEL_PROXY_URL="http://127.0.0.1:9",
        MODEL_PROXY_API_KEY="dummy",
        LLMS_AVAILABLE="example/model",
    )

    proc = subprocess.run(
        [sys.executable, "-m", module], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120
    )

    assert proc.returncode == 1
    assert "Missing setting(s): LLM_DEFAULT." in proc.stderr
    assert "Traceback" not in proc.stderr

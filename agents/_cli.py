"""
Helpers for the command-line entry points: the two task smoke tests
(`python -m agents.baseline_task`, `python -m agents.hardened_task`) and the batch
runner (`python -m scripts.run_comparison`). Pure standard library, so importing this
never needs Kaggle credentials.
"""

from __future__ import annotations

import os
import sys

# What `kaggle benchmarks auth -y` writes to .env, plus the two lines .env.example asks you to add.
MODEL_PROXY_SETTINGS = ("MODEL_PROXY_URL", "MODEL_PROXY_API_KEY", "LLM_DEFAULT", "LLMS_AVAILABLE")


def use_utf8_output(*streams) -> None:
    """Make stdout and stderr (or the given streams) write UTF-8.

    On Windows, output sent to a file or a pipe defaults to the cp1252 code page. The
    Kaggle SDK's console prints characters cp1252 cannot encode, and the batch runner
    used to record each such crash as an error row, so every scenario came out as an
    error although the model had answered."""
    for stream in streams or (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def missing_settings(env: dict | None = None) -> list[str]:
    """The model proxy settings that are unset or empty."""
    env = os.environ if env is None else env
    return [name for name in MODEL_PROXY_SETTINGS if not env.get(name)]


def _missing_detail(missing: list[str]) -> str:
    return (
        f"Missing setting(s): {', '.join(missing)}. Run `kaggle benchmarks auth -y` to write "
        "MODEL_PROXY_URL and MODEL_PROXY_API_KEY to .env, and add LLM_DEFAULT and LLMS_AVAILABLE "
        "as shown in .env.example."
    )


def sdk_import_failed(exc: KeyError) -> SystemExit:
    """The exit for a KeyError raised while importing kaggle_benchmarks.

    Once MODEL_PROXY_URL and MODEL_PROXY_API_KEY are set, the SDK loads its default model
    at import time and reads LLM_DEFAULT, so a .env without that line fails there with a
    bare KeyError, before get_llm can say what is missing. The SDK has loaded .env by then,
    so the settings checked here are the ones the run would use."""
    missing = missing_settings() or [str(exc.args[0]) if exc.args else "unknown"]
    return SystemExit(f"Could not load the Kaggle Benchmarks SDK. {_missing_detail(missing)}")


def get_llm(llms, model_name: str):
    """Look up `model_name` in kbench.llms, or exit with a message that names what is missing.

    The SDK's own error here is a bare KeyError with the model name, which does not say
    that credentials or LLMS_AVAILABLE are missing."""
    try:
        return llms[model_name]
    except KeyError:
        missing = missing_settings()
        if missing:
            detail = _missing_detail(missing)
        else:
            detail = "Add it to LLMS_AVAILABLE in .env (see .env.example)."
        raise SystemExit(f"Model {model_name!r} is not available. {detail}") from None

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

# The model the published runs used, for when LLM_DEFAULT is not set (see default_model).
FALLBACK_MODEL = "google/gemini-3.1-flash-lite-preview"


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


def _unavailable_detail() -> str:
    """What to fix when a model cannot be loaded: the missing settings, or LLMS_AVAILABLE."""
    missing = missing_settings()
    if missing:
        return _missing_detail(missing)
    return "Add it to LLMS_AVAILABLE in .env (see .env.example)."


def default_model() -> str:
    """The model the entry points use when none is given: LLM_DEFAULT, else FALLBACK_MODEL.

    Call it after importing kaggle_benchmarks, which loads .env into the environment."""
    return os.environ.get("LLM_DEFAULT") or FALLBACK_MODEL


def get_llm(llms, model_name: str):
    """Look up `model_name` in kbench.llms, or exit with a message that names what is missing.

    The SDK's own error here is a bare KeyError with the model name, which does not say
    that credentials or LLMS_AVAILABLE are missing."""
    try:
        return llms[model_name]
    except KeyError:
        raise SystemExit(f"Model {model_name!r} is not available. {_unavailable_detail()}") from None


def load_model_or_exit(load_model, model_name: str):
    """Call the SDK's `load_model(model_name)`, or exit with a message that names what is missing.

    The batch runner loads its model this way. The SDK does not document the error it
    raises for an unknown or unavailable model, so any exception becomes the same message
    get_llm gives, with the SDK's own error kept in it."""
    try:
        return load_model(model_name)
    except Exception as exc:  # noqa: BLE001 - turned into a readable exit, the SDK's message is kept
        raise SystemExit(
            f"Could not load model {model_name!r} ({type(exc).__name__}: {exc}). {_unavailable_detail()}"
        ) from None

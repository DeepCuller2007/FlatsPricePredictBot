from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


@dataclass(frozen=True)
class Settings:
    telegram_bot_token: str
    yandex_geocoder_api_key: str
    model_path: Path
    artifacts_path: Path
    request_timeout_sec: float = 12.0


def _resolve_path(value: str, default: str) -> Path:
    raw_path = Path(value or default)
    if raw_path.is_absolute():
        return raw_path
    return BASE_DIR / raw_path


def load_settings() -> Settings:
    _load_dotenv(BASE_DIR / ".env")

    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    yandex_key = os.getenv("YANDEX_GEOCODER_API_KEY", "").strip()
    model_path = _resolve_path(os.getenv("MODEL_PATH", ""), "model/second_test_catboost.cbm")
    artifacts_path = _resolve_path(os.getenv("ARTIFACTS_PATH", ""), "model/second_test_artifacts.pkl")

    missing = []
    if not token:
        missing.append("TELEGRAM_BOT_TOKEN")
    if not yandex_key:
        missing.append("YANDEX_GEOCODER_API_KEY")
    if missing:
        raise RuntimeError("Missing required environment variables: " + ", ".join(missing))

    return Settings(
        telegram_bot_token=token,
        yandex_geocoder_api_key=yandex_key,
        model_path=model_path,
        artifacts_path=artifacts_path,
    )

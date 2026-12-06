"""Tiny helper that records what each pipeline step produced (shown in the app's Data page)."""
import json
from datetime import datetime, timezone

from . import config

PATH = config.DATA / "manifest.json"


def update(key: str, info: dict) -> None:
    config.DATA.mkdir(exist_ok=True)
    m = json.loads(PATH.read_text()) if PATH.exists() else {}
    m[key] = {**info, "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    PATH.write_text(json.dumps(m, indent=2, default=str))


def load() -> dict:
    return json.loads(PATH.read_text()) if PATH.exists() else {}

"""Central configuration. All secrets come from environment variables / .env."""
from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    v = os.getenv(name)
    return v if v not in (None, "") else default


def _bool(name: str, default: bool) -> bool:
    return str(_env(name, str(default))).strip().lower() in ("1", "true", "yes", "on")


def _list(name: str, default: str) -> tuple:
    return tuple(m.strip() for m in _env(name, default).split(",") if m.strip())


@dataclass(frozen=True)
class Settings:
    db_path: Path
    hf_token: Optional[str]
    backend: str
    hf_api_base: str
    sightengine_user: Optional[str]
    sightengine_secret: Optional[str]
    sapling_key: Optional[str]
    external_video_frames: int
    text_models: tuple
    image_models: tuple
    torch_threads: int
    max_video_frames: int
    max_video_mb: int
    web3_url: str
    chain_private_key: Optional[str]
    contract_artifact: Path
    admin_email: str
    calibration_path: Path
    admin_password: Optional[str]
    allow_registration: bool


def get_settings() -> Settings:
    """Read settings at call time so tests can override environment variables."""
    db = Path(_env("DB_PATH", "data/fakeguard.db"))
    if not db.is_absolute():
        db = ROOT / db
    backend = _env("DETECTOR_BACKEND", "auto").lower()
    if backend not in ("auto", "local", "api"):
        raise ValueError("DETECTOR_BACKEND must be auto, local or api")
    return Settings(
        db_path=db,
        hf_token=_env("HF_TOKEN"),
        backend=backend,
        hf_api_base=_env("HF_API_BASE", "https://router.huggingface.co/hf-inference/models"),
        sightengine_user=_env("SIGHTENGINE_API_USER"),
        sightengine_secret=_env("SIGHTENGINE_API_SECRET"),
        sapling_key=_env("SAPLING_API_KEY"),
        external_video_frames=int(_env("EXTERNAL_VIDEO_FRAMES", "0")),
        text_models=_list("TEXT_MODELS", "openai-community/roberta-base-openai-detector,"
                                         "Hello-SimpleAI/chatgpt-detector-roberta"),
        image_models=_list("IMAGE_MODELS", "umm-maybe/AI-image-detector,Organika/sdxl-detector"),
        torch_threads=int(_env("TORCH_THREADS", "4")),
        max_video_frames=int(_env("MAX_VIDEO_FRAMES", "12")),
        max_video_mb=int(_env("MAX_VIDEO_MB", "100")),
        web3_url=_env("WEB3_PROVIDER_URL", "http://127.0.0.1:8545"),
        chain_private_key=_env("CHAIN_PRIVATE_KEY"),
        contract_artifact=ROOT / "build" / "ContentRegistry.json",
        admin_email=_env("ADMIN_EMAIL", "admin@fakeguard.local").strip().lower(),
        calibration_path=ROOT / "data" / "calibration.json",
        admin_password=_env("ADMIN_PASSWORD"),
        allow_registration=_bool("ALLOW_REGISTRATION", True),
    )

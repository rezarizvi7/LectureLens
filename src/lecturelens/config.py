"""Settings: config.yaml, overridden by .env and LECTURELENS_* env vars."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

CONFIG_ENV_VAR = "LECTURELENS_CONFIG"
DEFAULT_CONFIG_PATH = Path("config.yaml")


class AudioSettings(BaseModel):
    ffmpeg_bin: str = "ffmpeg"
    sample_rate: int = 16000
    channels: int = 1


class TranscribeSettings(BaseModel):
    model: str = "base.en"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    compute_type: str = "auto"
    cpu_threads: int = 4
    beam_size: int = 1
    language: str | None = "en"
    vad_filter: bool = True
    vad_min_silence_ms: int = 500
    condition_on_previous_text: bool = False
    drop_repeated_segments: bool = True


SHERPA_RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"


class DiarizeSettings(BaseModel):
    enabled: bool = True
    backend: Literal["sherpa", "pyannote"] = "sherpa"
    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None
    # sherpa-onnx (default, token-free)
    sherpa_segmentation_url: str = (
        f"{SHERPA_RELEASES}/speaker-segmentation-models/"
        "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
    )
    sherpa_segmentation_file: str = "sherpa-onnx-pyannote-segmentation-3-0/model.onnx"
    sherpa_embedding_url: str = (
        f"{SHERPA_RELEASES}/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx"
    )
    cluster_threshold: float = 0.5
    min_duration_on: float = 0.3
    min_duration_off: float = 0.5
    num_threads: int = 4
    sherpa_realtime_factor: float = 0.3
    # pyannote (optional extra, needs HF_TOKEN)
    model: str = "pyannote/speaker-diarization-community-1"
    cpu_realtime_factor: float = 1.5


class ChunkSettings(BaseModel):
    min_seconds: float = 45.0
    max_seconds: float = 90.0
    overlap_ratio: float = Field(0.15, ge=0.0, lt=1.0)
    sentence_gap_seconds: float = 2.0


class IndexSettings(BaseModel):
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    query_prompt: str = "Represent this sentence for searching relevant passages: "
    batch_size: int = 16
    db_dirname: str = "lancedb"
    table: str = "chunks"
    candidates: int = 50
    top_k: int = 10
    rrf_k: int = 60


class SlideSettings(BaseModel):
    enabled: bool = True
    sample_fps: float = 1.0
    downscale_width: int = 320
    ssim_threshold: float = 0.90
    min_gap_seconds: float = 5.0
    phash_max_distance: int = 6
    require_stable: bool = True
    crop: tuple[float, float, float, float] | None = None

    @field_validator("crop")
    @classmethod
    def _crop_in_unit_square(cls, v):
        if v is None:
            return v
        x, y, w, h = v
        if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 - x and 0 < h <= 1 - y):
            raise ValueError("crop must be [x, y, w, h] fractions inside the frame")
        return v


class AlertSettings(BaseModel):
    phrases: list[str] = Field(default_factory=list)
    context_seconds: float = 15.0
    merge_seconds: float = 10.0
    llm_provider: str | None = None
    llm_model: str = "claude-opus-5-5"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LECTURELENS_",
        env_nested_delimiter="__",
        env_file=".env",
        env_ignore_empty=True,
        extra="ignore",
    )

    data_dir: Path = Path("data")
    log_level: str = "INFO"
    hf_token: SecretStr | None = Field(default=None, validation_alias="HF_TOKEN")
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")

    audio: AudioSettings = AudioSettings()
    transcribe: TranscribeSettings = TranscribeSettings()
    diarize: DiarizeSettings = DiarizeSettings()
    chunk: ChunkSettings = ChunkSettings()
    index: IndexSettings = IndexSettings()
    slides: SlideSettings = SlideSettings()
    alerts: AlertSettings = AlertSettings()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Precedence: explicit kwargs > env vars > .env > config.yaml > defaults.
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(settings_cls),
        )


def resolve_config_path(config_path: Path | None = None) -> Path:
    if config_path is not None:
        return config_path
    return Path(os.environ.get(CONFIG_ENV_VAR, DEFAULT_CONFIG_PATH))


def load_settings(config_path: Path | None = None, **overrides) -> Settings:
    """Load settings from a YAML file (missing file = defaults) plus env overrides."""
    path = resolve_config_path(config_path)

    class _FileSettings(Settings):
        model_config = SettingsConfigDict(yaml_file=path, yaml_file_encoding="utf-8")

    return _FileSettings(**overrides)

"""Application configuration.

All settings come from environment variables (optionally via a `.env` file at
the repository root). No user-specific absolute path is ever hard-coded: the
defaults are derived from the repository location.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/app/config.py -> backend/app -> backend -> <repo root>
REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime settings for the local object-detection platform."""

    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Storage -------------------------------------------------------
    data_root: Path = Field(default=REPO_ROOT / "data", alias="DATA_ROOT")
    model_root: Path | None = Field(default=None, alias="MODEL_ROOT")
    database_path: Path | None = Field(default=None, alias="DATABASE_PATH")

    # --- Server --------------------------------------------------------
    host: str = Field(default="127.0.0.1", alias="HOST")
    port: int = Field(default=8000, alias="PORT")
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173",
        alias="CORS_ORIGINS",
    )

    # --- Machine learning ---------------------------------------------
    default_model: str = Field(default="yolo11n.pt", alias="DEFAULT_MODEL")
    device: str = Field(default="auto", alias="DEVICE")
    #: Promptable segmentation checkpoint behind Smart Select. SAM 2.1 tiny
    #: (78 MB) encodes an image in ~4 s on a laptop CPU, after which each click
    #: costs ~0.15 s; "mobile_sam.pt" (39 MB) encodes in ~2 s but is less exact.
    #: SMART_BOX_MODEL is the pre-Smart-Select name and is still honoured.
    smart_select_model: str = Field(
        default="sam2.1_t.pt",
        validation_alias=AliasChoices("SMART_SELECT_MODEL", "SMART_BOX_MODEL"),
    )
    #: Device for Smart Select, independent of the training DEVICE so a GPU
    #: busy training can leave segmentation on the CPU.
    smart_select_device: str = Field(default="auto", alias="SMART_SELECT_DEVICE")
    #: Load the model in the background at startup so the first click is fast.
    #: Only loads weights already on disk; it never triggers a download.
    smart_select_preload: bool = Field(default=True, alias="SMART_SELECT_PRELOAD")
    #: Download a missing checkpoint on first use. Disable for strictly
    #: air-gapped machines, where `app.cli smart-select download` is run once.
    smart_select_allow_download: bool = Field(
        default=True, alias="SMART_SELECT_ALLOW_DOWNLOAD"
    )
    #: Image embeddings kept in memory, so returning to a recent image skips
    #: the expensive encoder pass (~15-40 MB each).
    smart_select_cache_size: int = Field(
        default=3, ge=1, le=32, alias="SMART_SELECT_CACHE_SIZE"
    )
    pretrained_weights_dir: Path | None = Field(
        default=None, alias="PRETRAINED_WEIGHTS_DIR"
    )

    # --- Behaviour -----------------------------------------------------
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    thumbnail_size: int = Field(default=256, alias="THUMBNAIL_SIZE")
    #: Directories the API is allowed to read images from. Empty means "any
    #: readable directory on this machine" (the app is local-only by design).
    allowed_import_roots: str = Field(default="", alias="ALLOWED_IMPORT_ROOTS")

    @field_validator("device", "smart_select_device")
    @classmethod
    def _validate_device(cls, value: str) -> str:
        allowed = {"auto", "cpu", "cuda", "mps"}
        normalised = value.strip().lower()
        if normalised not in allowed and not normalised.startswith("cuda:"):
            raise ValueError(f"DEVICE must be one of {sorted(allowed)} or 'cuda:N'")
        return normalised

    # --- Derived paths -------------------------------------------------
    @property
    def projects_dir(self) -> Path:
        return self.data_root / "projects"

    @property
    def datasets_dir(self) -> Path:
        return self.data_root / "datasets"

    @property
    def models_dir(self) -> Path:
        return self.model_root or (self.data_root / "models")

    @property
    def predictions_dir(self) -> Path:
        return self.data_root / "predictions"

    @property
    def logs_dir(self) -> Path:
        return self.data_root / "logs"

    @property
    def weights_dir(self) -> Path:
        """Cache directory for downloaded pretrained YOLO checkpoints."""
        return self.pretrained_weights_dir or (self.data_root / "weights")

    @property
    def db_path(self) -> Path:
        return self.database_path or (self.data_root / "app.db")

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def import_root_list(self) -> list[Path]:
        return [
            Path(p.strip()).expanduser().resolve()
            for p in self.allowed_import_roots.split(",")
            if p.strip()
        ]

    def ensure_directories(self) -> None:
        """Create every directory the application writes to."""
        for directory in (
            self.data_root,
            self.projects_dir,
            self.datasets_dir,
            self.models_dir,
            self.predictions_dir,
            self.logs_dir,
            self.weights_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return the cached application settings singleton."""
    return Settings()  # type: ignore[call-arg]

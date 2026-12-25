"""Environment-driven configuration for JRiver Artist Curator."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw is not None and raw.strip() != "" else default


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw is not None and raw.strip() != "" else default


def _get_list(name: str, default: list[str]) -> list[str]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass
class Config:
    # Paths
    output_dir: Path = field(default_factory=lambda: Path(os.getenv("OUTPUT_DIR", "/output")))
    music_dir: Path | None = field(
        default_factory=lambda: Path(os.environ["MUSIC_DIR"])
        if os.getenv("MUSIC_DIR", "").strip()
        else None
    )
    state_db: Path = field(
        default_factory=lambda: Path(os.getenv("STATE_DB", "/state/curator.db"))
    )

    # Music / Artist curation toggle (set false for video-only mode)
    enable_music_curation: bool = field(
        default_factory=lambda: _get_bool("ENABLE_MUSIC_CURATION", True)
    )
    # Artist discovery: "jriver", "folder", or "both"
    artist_source: str = field(
        default_factory=lambda: os.getenv("ARTIST_SOURCE", "jriver").strip().lower()
    )
    ignore_artists: list[str] = field(
        default_factory=lambda: _get_list(
            "IGNORE_ARTISTS",
            [
                "Various Artists",
                "(Multiple Artists)",
                "Unknown Artist",
                "Soundtrack",
                "VA",
                "",
            ],
        )
    )

    # JRiver MCWS
    jriver_url: str = field(
        default_factory=lambda: os.getenv("JRIVER_URL", "http://jriver:52199").rstrip("/")
    )
    # Optional separate MCWS URL for "Now Playing" (e.g. your Theater View client IP if playback runs there)
    jriver_playback_url: str = field(
        default_factory=lambda: (
            os.getenv("JRIVER_PLAYBACK_URL")
            or os.getenv("JRIVER_URL")
            or "http://jriver:52199"
        ).rstrip("/")
    )
    jriver_username: str = field(default_factory=lambda: os.getenv("JRIVER_USERNAME", ""))
    jriver_password: str = field(default_factory=lambda: os.getenv("JRIVER_PASSWORD", ""))
    jriver_artist_field: str = field(
        default_factory=lambda: os.getenv("JRIVER_ARTIST_FIELD", "Album Artist")
    )
    jriver_filter: str = field(
        default_factory=lambda: os.getenv("JRIVER_FILTER", "[Media Type]=Audio")
    )
    jriver_trigger_import: bool = field(
        default_factory=lambda: _get_bool("JRIVER_TRIGGER_IMPORT", False)
    )
    jriver_import_path: str = field(
        default_factory=lambda: os.getenv("JRIVER_IMPORT_PATH", "")
    )

    # JRiver Rich Data auto-zip + MCWS linking (MC 36 Theater View slideshow)
    enable_rich_data_sync: bool = field(
        default_factory=lambda: _get_bool("ENABLE_RICH_DATA_SYNC", False)
    )
    rich_data_zip_name: str = field(
        default_factory=lambda: os.getenv("RICH_DATA_ZIP_NAME", "artist_images.zip")
    )
    jriver_rich_data_base_path: str = field(
        default_factory=lambda: (
            os.getenv("JRIVER_RICH_DATA_BASE_PATH")
            or os.getenv("JRIVER_IMPORT_PATH")
            or "/mnt/media/ArtistImages"
        ).rstrip("/\\")
    )
    rich_data_overwrite_existing: bool = field(
        default_factory=lambda: _get_bool("RICH_DATA_OVERWRITE_EXISTING", False)
    )

    # Image source APIs
    fanart_api_key: str = field(default_factory=lambda: os.getenv("FANART_API_KEY", ""))
    fanart_client_key: str = field(default_factory=lambda: os.getenv("FANART_CLIENT_KEY", ""))
    audiodb_api_key: str = field(default_factory=lambda: os.getenv("AUDIODB_API_KEY", "2"))
    enable_wikimedia: bool = field(default_factory=lambda: _get_bool("ENABLE_WIKIMEDIA", True))
    discogs_token: str = field(default_factory=lambda: os.getenv("DISCOGS_TOKEN", ""))
    enable_deezer: bool = field(default_factory=lambda: _get_bool("ENABLE_DEEZER", True))
    genius_access_token: str = field(
        default_factory=lambda: os.getenv("GENIUS_ACCESS_TOKEN", "")
    )
    enable_bandcamp: bool = field(default_factory=lambda: _get_bool("ENABLE_BANDCAMP", True))
    enable_openverse: bool = field(default_factory=lambda: _get_bool("ENABLE_OPENVERSE", True))
    openverse_client_id: str = field(
        default_factory=lambda: os.getenv("OPENVERSE_CLIENT_ID", "")
    )
    openverse_client_secret: str = field(
        default_factory=lambda: os.getenv("OPENVERSE_CLIENT_SECRET", "")
    )
    searxng_url: str = field(
        default_factory=lambda: os.getenv("SEARXNG_URL", "").rstrip("/")
    )
    # Only query keyword-search fallbacks (Openverse / SearXNG) when structured sources yield fewer than this many candidates
    keyword_fallback_threshold: int = field(
        default_factory=lambda: _get_int("KEYWORD_FALLBACK_THRESHOLD", 5)
    )
    musicbrainz_user_agent: str = field(
        default_factory=lambda: os.getenv(
            "MUSICBRAINZ_USER_AGENT",
            "jriver-artist-curator/0.1 (self-hosted-media-server)",
        )
    )

    # Quality & technical filters
    target_images_per_artist: int = field(
        default_factory=lambda: _get_int("TARGET_IMAGES_PER_ARTIST", 30)
    )
    max_candidates_to_inspect: int = field(
        default_factory=lambda: _get_int("MAX_CANDIDATES_TO_INSPECT", 50)
    )
    min_width: int = field(default_factory=lambda: _get_int("MIN_WIDTH", 1280))
    min_height: int = field(default_factory=lambda: _get_int("MIN_HEIGHT", 720))
    max_output_width: int = field(default_factory=lambda: _get_int("MAX_OUTPUT_WIDTH", 3840))
    min_aspect_ratio: float = field(default_factory=lambda: _get_float("MIN_ASPECT_RATIO", 1.25))
    max_aspect_ratio: float = field(default_factory=lambda: _get_float("MAX_ASPECT_RATIO", 2.40))
    # Relaxed thresholds used ONLY for sparse/obscure artists (< fallback_min_images strict hits)
    fallback_min_images: int = field(default_factory=lambda: _get_int("FALLBACK_MIN_IMAGES", 3))
    fallback_min_width: int = field(default_factory=lambda: _get_int("FALLBACK_MIN_WIDTH", 800))
    fallback_min_height: int = field(default_factory=lambda: _get_int("FALLBACK_MIN_HEIGHT", 500))
    fallback_min_aspect_ratio: float = field(
        default_factory=lambda: _get_float("FALLBACK_MIN_ASPECT_RATIO", 0.95)
    )
    jpeg_quality: int = field(default_factory=lambda: _get_int("JPEG_QUALITY", 92))
    phash_max_distance: int = field(default_factory=lambda: _get_int("PHASH_MAX_DISTANCE", 8))
    embed_metadata_tags: bool = field(
        default_factory=lambda: _get_bool("EMBED_METADATA_TAGS", True)
    )

    # Local Ollama VLM curation
    enable_ai_curation: bool = field(
        default_factory=lambda: _get_bool("ENABLE_AI_CURATION", True)
    )
    ollama_host: str = field(
        default_factory=lambda: os.getenv("OLLAMA_HOST", "http://host.docker.internal:11434").rstrip(
            "/"
        )
    )
    ollama_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "qwen2.5vl:7b")
    )
    ollama_timeout_seconds: int = field(
        default_factory=lambda: _get_int("OLLAMA_TIMEOUT_SECONDS", 180)
    )
    ollama_keep_alive: str = field(default_factory=lambda: os.getenv("OLLAMA_KEEP_ALIVE", "5m"))
    min_ai_quality_score: int = field(default_factory=lambda: _get_int("MIN_AI_QUALITY_SCORE", 6))
    ollama_music_prompt_extra: str = field(
        default_factory=lambda: os.getenv("OLLAMA_MUSIC_PROMPT_EXTRA", "").strip()
    )
    ollama_video_prompt_extra: str = field(
        default_factory=lambda: os.getenv("OLLAMA_VIDEO_PROMPT_EXTRA", "").strip()
    )

    # Built-in Web Review UI
    enable_web_ui: bool = field(default_factory=lambda: _get_bool("ENABLE_WEB_UI", True))
    web_ui_host: str = field(default_factory=lambda: os.getenv("WEB_UI_HOST", "0.0.0.0"))
    web_ui_port: int = field(default_factory=lambda: _get_int("WEB_UI_PORT", 8787))

    # Optional Web UI Authentication ("auto", "none", "local", "oidc", or "both")
    web_ui_auth_mode: str = field(
        default_factory=lambda: os.getenv("WEB_UI_AUTH_MODE", "auto").strip().lower()
    )
    web_ui_username: str = field(default_factory=lambda: os.getenv("WEB_UI_USERNAME", ""))
    web_ui_password: str = field(default_factory=lambda: os.getenv("WEB_UI_PASSWORD", ""))
    web_ui_session_secret: str = field(
        default_factory=lambda: os.getenv("WEB_UI_SESSION_SECRET", "")
    )
    web_ui_session_hours: int = field(
        default_factory=lambda: _get_int("WEB_UI_SESSION_HOURS", 168)
    )
    oidc_issuer_url: str = field(
        default_factory=lambda: os.getenv("OIDC_ISSUER_URL", "").rstrip("/")
    )
    oidc_client_id: str = field(default_factory=lambda: os.getenv("OIDC_CLIENT_ID", ""))
    oidc_client_secret: str = field(default_factory=lambda: os.getenv("OIDC_CLIENT_SECRET", ""))
    oidc_redirect_uri: str = field(default_factory=lambda: os.getenv("OIDC_REDIRECT_URI", ""))
    oidc_scopes: str = field(
        default_factory=lambda: os.getenv("OIDC_SCOPES", "openid profile email")
    )
    oidc_provider_name: str = field(
        default_factory=lambda: os.getenv("OIDC_PROVIDER_NAME", "SSO")
    )
    oidc_allowed_emails: list[str] = field(
        default_factory=lambda: _get_list("OIDC_ALLOWED_EMAILS", [])
    )
    oidc_allowed_groups: list[str] = field(
        default_factory=lambda: _get_list("OIDC_ALLOWED_GROUPS", [])
    )

    # Optional Video Support (Movies, TV Shows, Music Videos)
    enable_video_curation: bool = field(
        default_factory=lambda: _get_bool("ENABLE_VIDEO_CURATION", False)
    )
    enable_movies: bool = field(default_factory=lambda: _get_bool("ENABLE_MOVIES", True))
    enable_tv_shows: bool = field(default_factory=lambda: _get_bool("ENABLE_TV_SHOWS", True))
    enable_music_videos: bool = field(
        default_factory=lambda: _get_bool("ENABLE_MUSIC_VIDEOS", True)
    )
    tmdb_api_key: str = field(default_factory=lambda: os.getenv("TMDB_API_KEY", ""))
    target_images_per_video: int = field(
        default_factory=lambda: _get_int("TARGET_IMAGES_PER_VIDEO", 15)
    )
    video_movies_subdir: str = field(
        default_factory=lambda: os.getenv("VIDEO_MOVIES_SUBDIR", "_movies").strip("/\\")
    )
    video_tv_subdir: str = field(
        default_factory=lambda: os.getenv("VIDEO_TV_SUBDIR", "_tv").strip("/\\")
    )
    movie_zip_name: str = field(
        default_factory=lambda: os.getenv("MOVIE_ZIP_NAME", "movie_images.zip")
    )
    tv_zip_name: str = field(
        default_factory=lambda: os.getenv("TV_ZIP_NAME", "series_images.zip")
    )
    jriver_movie_filter: str = field(
        default_factory=lambda: os.getenv(
            "JRIVER_MOVIE_FILTER", "[Media Type]=Video [Media Sub Type]=Movie"
        )
    )
    jriver_tv_filter: str = field(
        default_factory=lambda: os.getenv(
            "JRIVER_TV_FILTER", "[Media Type]=Video [Media Sub Type]=TV Show"
        )
    )
    jriver_music_video_filter: str = field(
        default_factory=lambda: os.getenv(
            "JRIVER_MUSIC_VIDEO_FILTER", "[Media Type]=Video [Media Sub Type]=Music Video"
        )
    )

    # Scheduling / networking
    recheck_days: int = field(default_factory=lambda: _get_int("RECHECK_DAYS", 30))
    schedule_interval_hours: float = field(
        default_factory=lambda: _get_float("SCHEDULE_INTERVAL_HOURS", 24.0)
    )
    request_timeout_seconds: int = field(
        default_factory=lambda: _get_int("REQUEST_TIMEOUT_SECONDS", 25)
    )
    max_download_mb: int = field(default_factory=lambda: _get_int("MAX_DOWNLOAD_MB", 25))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper())

    @classmethod
    def from_env(cls) -> "Config":
        return cls()

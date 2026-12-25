"""Non-secret runtime settings overlay stored in SQLite on top of .env defaults."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from typing import Any

from .config import Config
from .db import StateDB

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SettingSpec:
    key: str          # Config attribute name
    env_var: str      # Corresponding .env variable
    kind: str         # "bool", "int", "float", "str", "text", "list"
    group: str        # UI grouping
    label: str
    description: str
    min_value: float | None = None
    max_value: float | None = None


EDITABLE_SETTINGS: tuple[SettingSpec, ...] = (
    # --- Media & Discovery ---
    SettingSpec(
        "enable_music_curation",
        "ENABLE_MUSIC_CURATION",
        "bool",
        "media",
        "Enable Music / Artist Curation",
        "Uncheck alongside Video Curation enabled for a video-only setup.",
    ),
    SettingSpec(
        "enable_video_curation",
        "ENABLE_VIDEO_CURATION",
        "bool",
        "media",
        "Enable Video Curation",
        "Curate backdrops for Movies, TV Shows, and Music Videos.",
    ),
    SettingSpec(
        "enable_movies",
        "ENABLE_MOVIES",
        "bool",
        "media",
        "Include Movies",
        "Discover and curate movie backdrops under _movies/.",
    ),
    SettingSpec(
        "enable_tv_shows",
        "ENABLE_TV_SHOWS",
        "bool",
        "media",
        "Include TV Shows",
        "Discover and curate TV series backdrops under _tv/.",
    ),
    SettingSpec(
        "enable_music_videos",
        "ENABLE_MUSIC_VIDEOS",
        "bool",
        "media",
        "Link Music Videos to Artist Zips",
        "Reuse matching music artist_images.zip on Music Video files.",
    ),
    SettingSpec(
        "enable_rich_data_sync",
        "ENABLE_RICH_DATA_SYNC",
        "bool",
        "media",
        "Auto-Sync JRiver MC 36 Rich Data",
        "Package folders into zips and link via MCWS (requires JRiver credentials in .env).",
    ),
    SettingSpec(
        "rich_data_overwrite_existing",
        "RICH_DATA_OVERWRITE_EXISTING",
        "bool",
        "media",
        "Overwrite Existing Rich Data Links",
        "Keep off to preserve existing album-booklet Rich Data zips.",
    ),
    SettingSpec(
        "ignore_artists",
        "IGNORE_ARTISTS",
        "list",
        "media",
        "Ignored Artists (comma-separated)",
        "Artist names skipped during discovery.",
    ),
    SettingSpec(
        "jriver_artist_field",
        "JRIVER_ARTIST_FIELD",
        "str",
        "media",
        "JRiver Artist Field",
        "MCWS field queried for music artists (usually Album Artist).",
    ),
    SettingSpec(
        "jriver_filter",
        "JRIVER_FILTER",
        "str",
        "media",
        "JRiver Music Filter",
        "MCWS Files filter for audio discovery.",
    ),
    SettingSpec(
        "jriver_movie_filter",
        "JRIVER_MOVIE_FILTER",
        "str",
        "media",
        "JRiver Movie Filter",
        "MCWS query for movie discovery.",
    ),
    SettingSpec(
        "jriver_tv_filter",
        "JRIVER_TV_FILTER",
        "str",
        "media",
        "JRiver TV Show Filter",
        "MCWS query for TV episode/series discovery.",
    ),
    SettingSpec(
        "jriver_music_video_filter",
        "JRIVER_MUSIC_VIDEO_FILTER",
        "str",
        "media",
        "JRiver Music Video Filter",
        "MCWS query for music video discovery.",
    ),
    # --- Local AI Vision Curation & Prompts ---
    SettingSpec(
        "enable_ai_curation",
        "ENABLE_AI_CURATION",
        "bool",
        "ai",
        "Enable Local Ollama Vision Curation",
        "Use a local Ollama vision model to reject watermarks, flyers, and poor crops.",
    ),
    SettingSpec(
        "ollama_model",
        "OLLAMA_MODEL",
        "str",
        "ai",
        "Ollama Vision Model",
        "Model tag installed on your Ollama server (e.g. gemma4:E4B, gemma3:4b).",
    ),
    SettingSpec(
        "min_ai_quality_score",
        "MIN_AI_QUALITY_SCORE",
        "int",
        "ai",
        "Minimum AI Quality Score (1–10)",
        "Reject images scoring below this threshold.",
        min_value=1,
        max_value=10,
    ),
    SettingSpec(
        "ollama_timeout_seconds",
        "OLLAMA_TIMEOUT_SECONDS",
        "int",
        "ai",
        "Ollama Request Timeout (seconds)",
        "Per-image vision call timeout (include headroom for cold model loads).",
        min_value=15,
        max_value=900,
    ),
    SettingSpec(
        "ollama_keep_alive",
        "OLLAMA_KEEP_ALIVE",
        "str",
        "ai",
        "Ollama Keep-Alive",
        "How long Ollama keeps the model warm in VRAM (e.g. 5m, 2m, 0).",
    ),
    SettingSpec(
        "ollama_music_prompt_extra",
        "OLLAMA_MUSIC_PROMPT_EXTRA",
        "text",
        "ai",
        "Extra Music Prompt Rules",
        "Optional preferences appended to the music vision prompt (JSON output schema is preserved automatically).",
    ),
    SettingSpec(
        "ollama_video_prompt_extra",
        "OLLAMA_VIDEO_PROMPT_EXTRA",
        "text",
        "ai",
        "Extra Video Prompt Rules",
        "Optional preferences appended to the movie/TV vision prompt (JSON output schema is preserved automatically).",
    ),
    # --- Targets & Quality Filters ---
    SettingSpec(
        "target_images_per_artist",
        "TARGET_IMAGES_PER_ARTIST",
        "int",
        "quality",
        "Target Images per Artist",
        "Maximum curated images saved per music artist.",
        min_value=1,
        max_value=100,
    ),
    SettingSpec(
        "target_images_per_video",
        "TARGET_IMAGES_PER_VIDEO",
        "int",
        "quality",
        "Target Backdrops per Movie / TV Show",
        "Maximum curated backdrops saved per movie or TV series.",
        min_value=1,
        max_value=100,
    ),
    SettingSpec(
        "max_candidates_to_inspect",
        "MAX_CANDIDATES_TO_INSPECT",
        "int",
        "quality",
        "Max Candidates Inspected per Item",
        "Upper bound on candidate downloads/AI evaluations per item.",
        min_value=1,
        max_value=200,
    ),
    SettingSpec(
        "min_width",
        "MIN_WIDTH",
        "int",
        "quality",
        "Minimum Width (px)",
        "Strict HD minimum width for primary widescreen backdrops.",
        min_value=320,
        max_value=7680,
    ),
    SettingSpec(
        "min_height",
        "MIN_HEIGHT",
        "int",
        "quality",
        "Minimum Height (px)",
        "Strict HD minimum height for primary widescreen backdrops.",
        min_value=240,
        max_value=4320,
    ),
    SettingSpec(
        "max_output_width",
        "MAX_OUTPUT_WIDTH",
        "int",
        "quality",
        "Max Saved Width (px)",
        "Oversized images are downscaled to this width (default 3840 / 4K).",
        min_value=640,
        max_value=7680,
    ),
    SettingSpec(
        "min_aspect_ratio",
        "MIN_ASPECT_RATIO",
        "float",
        "quality",
        "Min Aspect Ratio (W/H)",
        "Rejects portrait/square photos in strict widescreen mode.",
        min_value=0.5,
        max_value=3.0,
    ),
    SettingSpec(
        "max_aspect_ratio",
        "MAX_ASPECT_RATIO",
        "float",
        "quality",
        "Max Aspect Ratio (W/H)",
        "Rejects ultra-thin banners above this ratio.",
        min_value=1.0,
        max_value=4.0,
    ),
    SettingSpec(
        "fallback_min_images",
        "FALLBACK_MIN_IMAGES",
        "int",
        "quality",
        "Sparse-Artist Fallback Threshold",
        "Use relaxed square/portrait thresholds when an artist has fewer than this many strict HD hits.",
        min_value=0,
        max_value=50,
    ),
    SettingSpec(
        "phash_max_distance",
        "PHASH_MAX_DISTANCE",
        "int",
        "quality",
        "pHash Duplicate Distance",
        "Higher values treat more similar images as duplicates (0–32).",
        min_value=0,
        max_value=32,
    ),
    SettingSpec(
        "jpeg_quality",
        "JPEG_QUALITY",
        "int",
        "quality",
        "Saved JPEG Quality",
        "Output JPEG compression quality (50–100).",
        min_value=50,
        max_value=100,
    ),
    SettingSpec(
        "embed_metadata_tags",
        "EMBED_METADATA_TAGS",
        "bool",
        "quality",
        "Embed EXIF / IPTC / XMP Metadata",
        "Write Artist/Title tags into saved JPEGs via ExifTool.",
    ),
    # --- Sources & Schedule ---
    SettingSpec(
        "enable_wikimedia",
        "ENABLE_WIKIMEDIA",
        "bool",
        "sources",
        "Enable Wikimedia / Wikipedia",
        "High-res concert & press photography (no API key required).",
    ),
    SettingSpec(
        "enable_deezer",
        "ENABLE_DEEZER",
        "bool",
        "sources",
        "Enable Deezer Fallback",
        "1000×1000 artist portraits for sparse artists (no API key required).",
    ),
    SettingSpec(
        "enable_bandcamp",
        "ENABLE_BANDCAMP",
        "bool",
        "sources",
        "Enable Bandcamp",
        "Official artist headers/photos linked from MusicBrainz.",
    ),
    SettingSpec(
        "enable_openverse",
        "ENABLE_OPENVERSE",
        "bool",
        "sources",
        "Enable Openverse (CC / Flickr)",
        "Creative Commons concert photography fallback.",
    ),
    SettingSpec(
        "keyword_fallback_threshold",
        "KEYWORD_FALLBACK_THRESHOLD",
        "int",
        "sources",
        "Keyword Fallback Threshold",
        "Query Openverse / SearXNG only when structured sources yield fewer than this many candidates.",
        min_value=0,
        max_value=50,
    ),
    SettingSpec(
        "recheck_days",
        "RECHECK_DAYS",
        "int",
        "sources",
        "Recheck Interval (days)",
        "Skip incomplete items until this many days have passed since last check.",
        min_value=0,
        max_value=365,
    ),
    SettingSpec(
        "schedule_interval_hours",
        "SCHEDULE_INTERVAL_HOURS",
        "float",
        "sources",
        "Daemon Schedule Interval (hours)",
        "Hours between automatic background passes (applies on next sleep cycle).",
        min_value=0.25,
        max_value=720.0,
    ),
)

EDITABLE_BY_KEY: dict[str, SettingSpec] = {spec.key: spec for spec in EDITABLE_SETTINGS}


def _coerce_value(spec: SettingSpec, raw: Any) -> Any:
    if spec.kind == "bool":
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, (int, float)):
            return bool(raw)
        if isinstance(raw, str):
            low = raw.strip().lower()
            if low in {"1", "true", "yes", "on"}:
                return True
            if low in {"0", "false", "no", "off", ""}:
                return False
        raise ValueError(f"{spec.label}: invalid boolean value")

    if spec.kind == "int":
        try:
            val = int(round(float(raw)))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{spec.label}: must be an integer") from exc
        if spec.min_value is not None and val < spec.min_value:
            raise ValueError(f"{spec.label}: must be >= {int(spec.min_value)}")
        if spec.max_value is not None and val > spec.max_value:
            raise ValueError(f"{spec.label}: must be <= {int(spec.max_value)}")
        return val

    if spec.kind == "float":
        try:
            val = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{spec.label}: must be a number") from exc
        if spec.min_value is not None and val < spec.min_value:
            raise ValueError(f"{spec.label}: must be >= {spec.min_value}")
        if spec.max_value is not None and val > spec.max_value:
            raise ValueError(f"{spec.label}: must be <= {spec.max_value}")
        return round(val, 4)

    if spec.kind == "list":
        if isinstance(raw, list):
            return [str(item).strip() for item in raw if str(item).strip()]
        if isinstance(raw, str):
            return [item.strip() for item in raw.split(",") if item.strip()]
        raise ValueError(f"{spec.label}: expected comma-separated list")

    # "str" or "text"
    return str(raw if raw is not None else "").strip()


def _normalize_for_compare(spec: SettingSpec, val: Any) -> Any:
    if spec.kind == "list":
        return [str(x).strip() for x in (val or []) if str(x).strip()]
    if spec.kind in {"str", "text"}:
        return str(val or "").strip()
    return val


def load_effective_config(base_config: Config) -> Config:
    """Return a copy of base_config with any SQLite runtime overrides applied."""
    try:
        db = StateDB(base_config.state_db)
        try:
            raw_overrides = db.get_settings()
        finally:
            db.close()
    except Exception as exc:
        logger.debug("Could not load SQLite settings overrides: %s", exc)
        return base_config

    if not raw_overrides:
        return base_config

    patch: dict[str, Any] = {}
    for key, encoded in raw_overrides.items():
        spec = EDITABLE_BY_KEY.get(key)
        if spec is None:
            continue
        try:
            decoded = json.loads(encoded)
            patch[key] = _coerce_value(spec, decoded)
        except Exception as exc:
            logger.warning("Ignoring invalid stored setting '%s': %s", key, exc)
    return replace(base_config, **patch) if patch else base_config


def get_settings_payload(base_config: Config) -> dict[str, Any]:
    """Return effective settings, .env defaults, override flags, and schema for the Web UI."""
    db = StateDB(base_config.state_db)
    try:
        raw_overrides = db.get_settings()
    finally:
        db.close()

    effective = load_effective_config(base_config)
    fields_out: list[dict[str, Any]] = []
    for spec in EDITABLE_SETTINGS:
        default_val = _normalize_for_compare(spec, getattr(base_config, spec.key))
        current_val = _normalize_for_compare(spec, getattr(effective, spec.key))
        fields_out.append(
            {
                "key": spec.key,
                "env_var": spec.env_var,
                "kind": spec.kind,
                "group": spec.group,
                "label": spec.label,
                "description": spec.description,
                "min": spec.min_value,
                "max": spec.max_value,
                "value": current_val,
                "default": default_val,
                "overridden": spec.key in raw_overrides,
            }
        )

    return {
        "fields": fields_out,
        "override_count": sum(1 for f in fields_out if f["overridden"]),
        "env_status": {
            "jriver_url": base_config.jriver_url,
            "ollama_host": base_config.ollama_host,
            "fanart_configured": bool(base_config.fanart_api_key.strip()),
            "tmdb_configured": bool(base_config.tmdb_api_key.strip()),
            "discogs_configured": bool(base_config.discogs_token.strip()),
            "genius_configured": bool(base_config.genius_access_token.strip()),
            "searxng_configured": bool(base_config.searxng_url.strip()),
            "jriver_auth_configured": bool(base_config.jriver_username.strip()),
        },
    }


def save_settings_overrides(base_config: Config, values: dict[str, Any]) -> dict[str, Any]:
    """Validate and persist UI overrides in SQLite (clearing keys that match .env defaults)."""
    updates: dict[str, str | None] = {}
    for key, raw_val in values.items():
        spec = EDITABLE_BY_KEY.get(key)
        if spec is None:
            continue
        coerced = _coerce_value(spec, raw_val)
        default_val = _normalize_for_compare(spec, getattr(base_config, spec.key))
        if _normalize_for_compare(spec, coerced) == default_val:
            updates[key] = None
        else:
            updates[key] = json.dumps(coerced)

    if updates:
        db = StateDB(base_config.state_db)
        try:
            db.set_settings(updates)
        finally:
            db.close()

    return get_settings_payload(base_config)


def reset_settings_overrides(
    base_config: Config, keys: list[str] | None = None
) -> dict[str, Any]:
    """Remove stored overrides (all or selected keys) so .env defaults apply again."""
    safe_keys = [k for k in keys if k in EDITABLE_BY_KEY] if keys is not None else None
    db = StateDB(base_config.state_db)
    try:
        db.clear_settings(safe_keys)
    finally:
        db.close()
    return get_settings_payload(base_config)

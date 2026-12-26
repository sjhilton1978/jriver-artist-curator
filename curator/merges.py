"""Rich Data merge resolution, combined zip building, cascade rebuilds, and auto-suggestions."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from .config import Config
from .db import StateDB
from .image_ops import (
    build_artist_rich_data_zip,
    list_artist_image_files,
    sanitize_folder_name,
)

logger = logging.getLogger(__name__)

_COLLAB_SPLIT_RE = re.compile(
    r"\s*(?:,|;|/|\+|&|\bfeat\.?\b|\bft\.?\b|\bfeaturing\b|\bwith\b|\band\b|\bvs\.?\b|\bx\b)\s*",
    re.IGNORECASE,
)
_VIDEO_EXTRA_RE = re.compile(
    r"\s*(?:\([^)]*(?:extra|bonus|featurette|behind|deleted|live|disc|part)[^)]*\)|-\s*live\b.*|live\s+at\b.*)\s*$",
    re.IGNORECASE,
)
_YEAR_SUFFIX_RE = re.compile(r"\s*\(\d{4}\)\s*$")


def resolve_item_paths(
    config: Config, item_name: str, media_kind: str = "music"
) -> tuple[Path, str, str, str]:
    """Return (dir_path, folder_rel, zip_name, db_key) for music, movie, or tv."""
    folder_name = sanitize_folder_name(item_name)
    if media_kind == "movie":
        subdir = config.video_movies_subdir
        return (
            config.output_dir / subdir / folder_name,
            f"{subdir}/{folder_name}",
            config.movie_zip_name,
            f"movie:{item_name}",
        )
    if media_kind == "tv":
        subdir = config.video_tv_subdir
        return (
            config.output_dir / subdir / folder_name,
            f"{subdir}/{folder_name}",
            config.tv_zip_name,
            f"tv:{item_name}",
        )
    return (
        config.output_dir / folder_name,
        folder_name,
        config.rich_data_zip_name,
        item_name,
    )


def get_resolved_merge_sources(
    config: Config, db: StateDB, item_name: str, media_kind: str = "music"
) -> list[dict[str, Any]]:
    """Return configured merge sources with resolved paths and current on-disk image counts."""
    raw = db.get_merge_sources(media_kind, item_name)
    resolved: list[dict[str, Any]] = []
    for entry in raw:
        s_kind = entry["media_kind"]
        s_name = entry["name"]
        s_dir, s_rel, _, _ = resolve_item_paths(config, s_name, s_kind)
        files = list_artist_image_files(s_dir)
        resolved.append(
            {
                "media_kind": s_kind,
                "name": s_name,
                "dir": s_dir,
                "folder_rel": s_rel,
                "count": len(files),
            }
        )
    return resolved


def count_item_effective_images(
    config: Config, db: StateDB, item_name: str, media_kind: str = "music"
) -> tuple[int, int]:
    """Return (direct_count, merged_count) of images available for an item."""
    item_dir, _, _, _ = resolve_item_paths(config, item_name, media_kind)
    direct = len(list_artist_image_files(item_dir))
    merged = sum(
        src["count"] for src in get_resolved_merge_sources(config, db, item_name, media_kind)
    )
    return direct, merged


def build_item_rich_data_zip(
    config: Config,
    db: StateDB,
    item_name: str,
    media_kind: str = "music",
    *,
    allow_empty: bool = False,
) -> tuple[Path | None, bool, int]:
    """Build or update an item's Rich Data zip combining direct images + all merged sources.

    Returns (zip_path_or_none, was_updated, total_image_count).
    """
    item_dir, _, zip_name, _ = resolve_item_paths(config, item_name, media_kind)
    direct_count = len(list_artist_image_files(item_dir))
    sources = get_resolved_merge_sources(config, db, item_name, media_kind)
    extra_sources = [(f"{s['media_kind']}_{s['name']}", s["dir"]) for s in sources]
    total_count = direct_count + sum(s["count"] for s in sources)

    zip_path, was_updated = build_artist_rich_data_zip(
        item_dir,
        zip_name,
        allow_empty=allow_empty,
        extra_sources=extra_sources,
    )
    return zip_path, was_updated, total_count


def rebuild_dependent_zips(
    config: Config, db: StateDB, source_name: str, source_kind: str = "music"
) -> int:
    """Rebuild Rich Data zips for any items that merge from (source_kind, source_name)."""
    dependents = db.get_merge_dependents(source_kind, source_name)
    rebuilt = 0
    for dep in dependents:
        t_kind = dep["media_kind"]
        t_name = dep["name"]
        t_dir, _, t_zip, _ = resolve_item_paths(config, t_name, t_kind)
        had_zip = (t_dir / t_zip).exists()
        _, updated, total = build_item_rich_data_zip(
            config, db, t_name, t_kind, allow_empty=had_zip
        )
        if updated:
            rebuilt += 1
            logger.info(
                "[%s:%s] Rebuilt merged Rich Data zip after update to %s:%s (%d total image(s))",
                t_kind,
                t_name,
                source_kind,
                source_name,
                total,
            )
    return rebuilt


def suggest_merges_for_item(
    item_name: str,
    media_kind: str,
    all_items: list[dict[str, Any]],
    *,
    existing_merges: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Suggest likely merge sources for collaborations, DVD extras, or concert films."""
    existing_keys = {
        (m["media_kind"], m["name"].strip().lower()) for m in (existing_merges or [])
    }
    self_key = (media_kind, item_name.strip().lower())

    by_kind_lower: dict[tuple[str, str], dict[str, Any]] = {}
    by_base_lower: dict[tuple[str, str], dict[str, Any]] = {}
    for item in all_items:
        k = str(item.get("media_kind") or "music")
        n = str(item.get("name") or "").strip()
        if not n:
            continue
        by_kind_lower[(k, n.lower())] = item
        base = _YEAR_SUFFIX_RE.sub("", n).strip().lower()
        if base:
            prev = by_base_lower.get((k, base))
            if prev is None or int(item.get("count") or 0) > int(prev.get("count") or 0):
                by_base_lower[(k, base)] = item

    suggestions: list[dict[str, Any]] = []
    seen_sugg: set[tuple[str, str]] = set()

    def _add(item: dict[str, Any]) -> None:
        k = str(item.get("media_kind") or "music")
        n = str(item.get("name") or "").strip()
        key = (k, n.lower())
        if key == self_key or key in existing_keys or key in seen_sugg:
            return
        seen_sugg.add(key)
        suggestions.append(
            {
                "media_kind": k,
                "name": n,
                "count": int(item.get("count") or 0),
            }
        )

    if media_kind == "music":
        # Split collaboration names like "Julien Baker, Torres" or "Artist A feat. Artist B"
        parts = [p.strip() for p in _COLLAB_SPLIT_RE.split(item_name) if p.strip()]
        if len(parts) >= 2:
            for part in parts:
                match = by_kind_lower.get(("music", part.lower()))
                if match is not None:
                    _add(match)
    else:
        # Movie/TV: strip "(DVD Extra)", "- Live", "Live At ...", etc. and look for base movie or music artist
        stripped = _VIDEO_EXTRA_RE.sub("", _YEAR_SUFFIX_RE.sub("", item_name)).strip()
        if stripped and stripped.lower() != item_name.strip().lower():
            # Matching movie/TV with base title (e.g. "A Hard Day's Night (DVD Extra)" -> "A Hard Day's Night")
            base_match = by_base_lower.get((media_kind, stripped.lower()))
            if base_match is not None:
                _add(base_match)
            # Matching music artist (e.g. "Black Rebel Motorcycle Club - Live" -> music artist)
            artist_match = by_kind_lower.get(("music", stripped.lower()))
            if artist_match is not None:
                _add(artist_match)
        # Also match if a music artist name (len >= 4) appears as a prefix followed by space/dash
        name_low = item_name.strip().lower()
        for (k, n_low), item in by_kind_lower.items():
            if k != "music" or len(n_low) < 4:
                continue
            if name_low.startswith(n_low + " ") or name_low.startswith(n_low + " -"):
                _add(item)

    suggestions.sort(key=lambda s: (-s["count"], s["media_kind"], s["name"].lower()))
    return suggestions

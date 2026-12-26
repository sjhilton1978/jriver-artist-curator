"""Lightweight zero-dependency Web Review UI for flagging & permanently blocking bad images."""

from __future__ import annotations

import io
import json
import logging
import mimetypes
import threading
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlencode, urlparse

from PIL import Image, ImageDraw

from .ai_curator import OllamaCurator
from .config import Config
from .db import StateDB
from .image_ops import (
    compute_file_phash,
    list_artist_image_files,
    sanitize_folder_name,
)
from .jobs import JobManager
from .jriver import JRiverClient
from .merges import (
    build_item_rich_data_zip,
    get_resolved_merge_sources,
    rebuild_dependent_zips,
    resolve_item_paths,
    suggest_merges_for_item,
)
from .pipeline import CurationPipeline
from .settings_store import (
    get_settings_payload,
    load_effective_config,
    reset_settings_overrides,
    save_settings_overrides,
)
from .web_auth import AuthManager, SessionInfo, sanitize_next_path

logger = logging.getLogger(__name__)


def _resolve_media_dir(
    config: Config, item_name: str, media_kind: str = "music"
) -> tuple[Path, str, str, str]:
    """Return (dir_path, folder_rel, zip_name, db_key) for music, movie, or tv."""
    return resolve_item_paths(config, item_name, media_kind)


def reject_artist_image(
    config: Config,
    artist_name: str,
    filename: str,
    *,
    reason: str = "user_rejected",
    media_kind: str = "music",
) -> dict:
    """Blocklist (URL + pHash), delete image from disk, and immediately rebuild Rich Data zip."""
    if not filename or Path(filename).name != filename or filename.startswith("."):
        raise ValueError("Invalid filename")

    raw_dir, folder_rel, zip_name, db_key = _resolve_media_dir(config, artist_name, media_kind)
    item_dir = raw_dir.resolve()
    root_dir = config.output_dir.resolve()
    if root_dir not in item_dir.parents:
        raise ValueError("Invalid media directory")

    target_file = (item_dir / filename).resolve()
    if target_file.parent != item_dir or not target_file.is_file():
        raise FileNotFoundError(f"Image not found: {folder_rel}/{filename}")

    db = StateDB(config.state_db)
    try:
        cand_map = (
            db.get_video_candidates_by_filename(db_key)
            if media_kind in {"movie", "tv"}
            else db.get_artist_candidates_by_filename(artist_name)
        )
        meta = cand_map.get(filename, {})
        url = meta.get("url")
        phash = meta.get("phash") or compute_file_phash(target_file)

        block_id = db.add_to_blocklist(
            db_key,
            url=url,
            phash=phash,
            filename=filename,
            reason=reason or "user_rejected",
        )
        target_file.unlink()

        remaining_files = list_artist_image_files(item_dir)
        remaining_count = len(remaining_files)
        if media_kind in {"movie", "tv"}:
            rec = db.get_video_item(db_key)
            db.upsert_video_item(
                item_key=db_key,
                media_kind=media_kind,
                title=rec.title if rec else artist_name,
                year=rec.year if rec else None,
                folder_rel=folder_rel,
                saved_count=remaining_count,
                mark_checked=False,
            )
        else:
            db.upsert_artist(
                artist_name,
                sanitize_folder_name(artist_name),
                saved_count=remaining_count,
                mark_checked=False,
            )
        zip_path = item_dir / zip_name
        zip_updated = False
        if zip_path.exists() or config.enable_rich_data_sync:
            _, zip_updated, _ = build_item_rich_data_zip(
                config, db, artist_name, media_kind, allow_empty=zip_path.exists()
            )
        dependents_rebuilt = rebuild_dependent_zips(config, db, artist_name, media_kind)
    finally:
        db.close()

    logger.info(
        "[%s] User rejected & blocklisted %s (id=%d, phash=%s, remaining=%d, zip_updated=%s, dependents_rebuilt=%d)",
        db_key,
        filename,
        block_id,
        phash,
        remaining_count,
        zip_updated,
        dependents_rebuilt,
    )
    return {
        "ok": True,
        "artist": artist_name,
        "media_kind": media_kind,
        "filename": filename,
        "blocklist_id": block_id,
        "remaining": remaining_count,
        "zip_updated": zip_updated,
        "dependents_rebuilt": dependents_rebuilt,
    }


def _list_all_artists(config: Config) -> list[dict]:
    db = StateDB(config.state_db)
    try:
        db_records = db.list_artists()
        video_records = db.list_video_items()
        all_merges = db.list_all_merges()
    finally:
        db.close()

    items: dict[tuple[str, str], dict] = {}
    for rec in db_records:
        artist_dir = config.output_dir / rec.folder_name
        files = list_artist_image_files(artist_dir)
        items[("music", rec.folder_name)] = {
            "name": rec.name,
            "media_kind": "music",
            "folder": rec.folder_name,
            "count": len(files),
            "has_zip": (artist_dir / config.rich_data_zip_name).is_file(),
        }

    if config.output_dir.exists():
        for entry in config.output_dir.iterdir():
            if not entry.is_dir() or entry.name.startswith(".") or entry.name.startswith("_"):
                continue
            if ("music", entry.name) not in items:
                files = list_artist_image_files(entry)
                items[("music", entry.name)] = {
                    "name": entry.name,
                    "media_kind": "music",
                    "folder": entry.name,
                    "count": len(files),
                    "has_zip": (entry / config.rich_data_zip_name).is_file(),
                }

    for vrec in video_records:
        item_dir = config.output_dir / vrec.folder_rel
        files = list_artist_image_files(item_dir)
        zip_name = config.movie_zip_name if vrec.media_kind == "movie" else config.tv_zip_name
        display = f"{vrec.title} ({vrec.year})" if vrec.media_kind == "movie" and vrec.year else vrec.title
        items[(vrec.media_kind, vrec.folder_rel)] = {
            "name": display,
            "media_kind": vrec.media_kind,
            "folder": vrec.folder_rel,
            "count": len(files),
            "has_zip": (item_dir / zip_name).is_file(),
        }

    for kind, subdir, zip_name in (
        ("movie", config.video_movies_subdir, config.movie_zip_name),
        ("tv", config.video_tv_subdir, config.tv_zip_name),
    ):
        base = config.output_dir / subdir
        if base.exists() and base.is_dir():
            for entry in base.iterdir():
                if not entry.is_dir() or entry.name.startswith("."):
                    continue
                folder_rel = f"{subdir}/{entry.name}"
                if (kind, folder_rel) not in items:
                    files = list_artist_image_files(entry)
                    items[(kind, folder_rel)] = {
                        "name": entry.name,
                        "media_kind": kind,
                        "folder": folder_rel,
                        "count": len(files),
                        "has_zip": (entry / zip_name).is_file(),
                    }

    result_list = sorted(items.values(), key=lambda item: (item["media_kind"], item["name"].lower()))
    count_by_key = {
        (item["media_kind"], item["name"].lower()): item["count"] for item in result_list
    }
    for item in result_list:
        sources = all_merges.get((item["media_kind"], item["name"]), [])
        item["merged_sources"] = len(sources)
        item["merged_images"] = sum(
            count_by_key.get((s["media_kind"], s["name"].lower()), 0) for s in sources
        )
    return result_list


def _encode_media_url(folder_rel: str, filename: str) -> str:
    encoded_rel = "/".join(quote(part, safe="") for part in (*Path(folder_rel).parts, filename))
    return f"/media/{encoded_rel}"


def _list_artist_images(config: Config, artist_name: str, media_kind: str = "music") -> dict:
    item_dir, folder_rel, zip_name, db_key = _resolve_media_dir(config, artist_name, media_kind)
    files = list_artist_image_files(item_dir)

    db = StateDB(config.state_db)
    try:
        cand_map = (
            db.get_video_candidates_by_filename(db_key)
            if media_kind in {"movie", "tv"}
            else db.get_artist_candidates_by_filename(artist_name)
        )
        merge_sources = get_resolved_merge_sources(config, db, artist_name, media_kind)
    finally:
        db.close()

    images: list[dict] = []
    for path in files:
        meta = cand_map.get(path.name, {})
        images.append(
            {
                "filename": path.name,
                "url": _encode_media_url(folder_rel, path.name),
                "source": meta.get("source") or _infer_source_from_name(path.name),
                "width": meta.get("width"),
                "height": meta.get("height"),
                "ai_score": meta.get("ai_score"),
                "reason": meta.get("reason") or "",
                "size_kb": round(path.stat().st_size / 1024),
            }
        )

    merges_out: list[dict] = []
    merged_images: list[dict] = []
    for src in merge_sources:
        merges_out.append(
            {
                "media_kind": src["media_kind"],
                "name": src["name"],
                "count": src["count"],
            }
        )
        for sp in list_artist_image_files(src["dir"]):
            merged_images.append(
                {
                    "filename": sp.name,
                    "url": _encode_media_url(src["folder_rel"], sp.name),
                    "from_name": src["name"],
                    "from_kind": src["media_kind"],
                    "size_kb": round(sp.stat().st_size / 1024),
                }
            )

    all_items = _list_all_artists(config)
    suggestions = suggest_merges_for_item(
        artist_name, media_kind, all_items, existing_merges=merges_out
    )

    return {
        "artist": artist_name,
        "media_kind": media_kind,
        "folder": folder_rel,
        "count": len(images),
        "merged_count": len(merged_images),
        "has_zip": (item_dir / zip_name).is_file(),
        "images": images,
        "merges": merges_out,
        "merged_images": merged_images,
        "suggestions": suggestions,
    }


def _infer_source_from_name(filename: str) -> str:
    stem = Path(filename).stem
    parts = stem.split("_", 1)
    return parts[1] if len(parts) == 2 else "local"


_FAVICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#1c2233"/>
      <stop offset="100%" stop-color="#0d1017"/>
    </linearGradient>
    <linearGradient id="frame" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#6ea4ff"/>
      <stop offset="100%" stop-color="#3b78f2"/>
    </linearGradient>
  </defs>
  <rect x="2" y="2" width="60" height="60" rx="14" fill="url(#bg)" stroke="#2c354c" stroke-width="2"/>
  <rect x="10" y="15" width="44" height="34" rx="6" fill="#131926" stroke="url(#frame)" stroke-width="3.5"/>
  <polygon points="27,23 42,32 27,41" fill="#eef4ff"/>
</svg>
"""


def _render_icon_image(size: int) -> Image.Image:
    """Render the Framed Slideshow + Play Triangle icon supersampled at 4x for crisp edges."""
    scale = 4
    s = size * scale
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded dark-slate tile with subtle border
    pad = round(s * 0.03)
    draw.rounded_rectangle(
        [pad, pad, s - pad - 1, s - pad - 1],
        radius=round(s * 0.22),
        fill=(22, 27, 40, 255),
        outline=(46, 56, 80, 255),
        width=max(2, round(s * 0.03)),
    )

    # Electric-blue 16:9 gallery frame
    fx1, fy1 = round(s * 0.155), round(s * 0.235)
    fx2, fy2 = round(s * 0.845), round(s * 0.765)
    draw.rounded_rectangle(
        [fx1, fy1, fx2, fy2],
        radius=round(s * 0.095),
        fill=(18, 24, 38, 255),
        outline=(76, 141, 255, 255),
        width=max(3, round(s * 0.055)),
    )

    # Optically centered crisp play triangle
    tri = [
        (round(s * 0.42), round(s * 0.36)),
        (round(s * 0.66), round(s * 0.50)),
        (round(s * 0.42), round(s * 0.64)),
    ]
    draw.polygon(tri, fill=(238, 244, 255, 255))

    return img.resize((size, size), Image.Resampling.LANCZOS)


@lru_cache(maxsize=4)
def _favicon_png_bytes(size: int) -> bytes:
    buf = io.BytesIO()
    _render_icon_image(size).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


@lru_cache(maxsize=1)
def _favicon_ico_bytes() -> bytes:
    buf = io.BytesIO()
    _render_icon_image(64).save(buf, format="ICO", sizes=[(16, 16), (32, 32), (48, 48)])
    return buf.getvalue()


_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<meta name="theme-color" content="#0f1117" />
<meta name="apple-mobile-web-app-title" content="JRiver Backdrops" />
<link rel="icon" type="image/svg+xml" href="/favicon.svg" />
<link rel="icon" type="image/png" sizes="32x32" href="/favicon-32.png" />
<link rel="shortcut icon" href="/favicon.ico" />
<link rel="apple-touch-icon" sizes="180x180" href="/apple-touch-icon.png" />
<title>JRiver Backdrop Curator</title>
<style>
  :root {
    --bg: #0f1117; --panel: #171a22; --card: #1d212c; --border: #2a3040;
    --text: #eef1f7; --muted: #93a0b8; --accent: #4c8dff; --danger: #e5484d;
    --danger-hover: #f2555a; --ok: #30a46c;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: var(--bg); color: var(--text); display: flex; flex-direction: column; height: 100vh; }
  header { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between;
           padding: 12px 16px; background: var(--panel); border-bottom: 1px solid var(--border); }
  header h1 { margin: 0; font-size: 16px; font-weight: 600; letter-spacing: 0.2px;
              display: flex; align-items: center; gap: 8px; }
  header h1 img { width: 22px; height: 22px; border-radius: 5px; display: block; }
  header .tagline { font-size: 12px; font-weight: 400; color: var(--muted); }
  @media (max-width: 600px) { header .tagline { display: none; } }
  .top-actions { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  button { background: var(--card); color: var(--text); border: 1px solid var(--border);
           border-radius: 8px; padding: 7px 12px; font-size: 13px; cursor: pointer; font-weight: 500; }
  button:hover { border-color: var(--accent); }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  button.danger { background: var(--danger); border-color: var(--danger); color: #fff; }
  button.danger:hover { background: var(--danger-hover); }
  button.danger-outline { background: transparent; border-color: rgba(229, 72, 77, 0.55); color: #ff8e92; }
  button.danger-outline:hover { background: rgba(229, 72, 77, 0.16); border-color: var(--danger); color: #fff; }
  button.active { border-color: var(--accent); color: var(--accent); }
  .layout { display: flex; flex: 1; min-height: 0; }
  aside { width: 290px; min-width: 240px; background: var(--panel); border-right: 1px solid var(--border);
          display: flex; flex-direction: column; }
  .sidebar-controls { padding: 10px; border-bottom: 1px solid var(--border); display: flex; flex-direction: column; gap: 8px; }
  input[type="search"] { width: 100%; padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border);
                         background: var(--bg); color: var(--text); font-size: 13px; }
  .filter-row { display: flex; gap: 6px; flex-wrap: wrap; }
  .filter-row button { flex: 1; padding: 5px 8px; font-size: 12px; }
  #artistList { list-style: none; margin: 0; padding: 6px; overflow-y: auto; flex: 1; }
  #artistList li { display: flex; justify-content: space-between; align-items: center; padding: 8px 10px;
                   border-radius: 7px; cursor: pointer; font-size: 13px; gap: 8px; }
  #artistList li:hover { background: var(--card); }
  #artistList li.selected { background: rgba(76, 141, 255, 0.18); color: #fff; font-weight: 600; }
  .badge { font-size: 11px; padding: 2px 7px; border-radius: 999px; background: var(--bg); color: var(--muted); }
  .badge.zero { color: #f59e0b; }
  main { flex: 1; overflow-y: auto; padding: 16px; }
  .main-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
               gap: 10px; margin-bottom: 14px; }
  .main-head h2 { margin: 0; font-size: 20px; }
  .sub { color: var(--muted); font-size: 13px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)); gap: 14px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; overflow: hidden;
          display: flex; flex-direction: column; }
  .thumb-wrap { position: relative; aspect-ratio: 16 / 9; background: #090b10; overflow: hidden; cursor: zoom-in; }
  .thumb-wrap img { width: 100%; height: 100%; object-fit: contain; display: block; }
  .card-body { padding: 10px 12px; display: flex; flex-direction: column; gap: 8px; }
  .meta-row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; font-size: 12px; color: var(--muted); }
  .pill { background: var(--bg); border: 1px solid var(--border); padding: 2px 7px; border-radius: 6px; font-size: 11px; color: var(--text); }
  .reason { font-size: 12px; color: var(--muted); line-height: 1.35; }
  .card-foot { display: flex; justify-content: space-between; align-items: center; margin-top: 2px; }
  .fname { font-size: 11px; color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 150px; }
  #toast { position: fixed; bottom: 18px; right: 18px; background: var(--card); border: 1px solid var(--accent);
           padding: 10px 14px; border-radius: 8px; font-size: 13px; display: none; z-index: 90; box-shadow: 0 8px 24px rgba(0,0,0,0.4); }
  #lightbox { position: fixed; inset: 0; background: rgba(0,0,0,0.9); display: none; align-items: center;
              justify-content: center; z-index: 100; padding: 20px; cursor: zoom-out; }
  #lightbox img { max-width: 96vw; max-height: 92vh; object-fit: contain; border-radius: 6px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 500; }
  #jobBanner { display: none; background: #141b2d; border-bottom: 1px solid #2b4474; padding: 8px 16px;
               font-size: 13px; }
  .job-bar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }
  .job-left { display: flex; align-items: center; gap: 9px; min-width: 0; flex: 1; }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--accent); flex-shrink: 0; }
  .dot.pulse { animation: pulse 1.3s ease-in-out infinite; }
  .dot.ok { background: var(--ok); }
  .dot.err { background: var(--danger); }
  @keyframes pulse { 0%, 100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.4; transform: scale(0.8); } }
  .job-log-line { color: var(--muted); font-size: 12px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .log-box { margin-top: 8px; background: #090b10; border: 1px solid var(--border); border-radius: 8px;
             padding: 10px; max-height: 220px; overflow-y: auto; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
             font-size: 11.5px; line-height: 1.45; color: #c7d2e8; white-space: pre-wrap; word-break: break-word; }
  .panel-card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; margin-bottom: 14px; }
  .panel-card h3 { margin: 0 0 10px 0; font-size: 15px; font-weight: 600; display: flex; align-items: center; gap: 8px; }
  .run-row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  .run-row select, .field-ctrl input[type="text"], .field-ctrl input[type="number"], .field-ctrl textarea {
    background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 7px;
    padding: 7px 10px; font-size: 13px; font-family: inherit;
  }
  .field-ctrl input[type="text"], .field-ctrl textarea { width: 100%; }
  .field-ctrl input[type="number"] { width: 130px; }
  .field-ctrl textarea { resize: vertical; min-height: 66px; line-height: 1.4; }
  .settings-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(310px, 1fr)); gap: 12px; }
  .setting-item { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
                  display: flex; flex-direction: column; gap: 6px; }
  .setting-item.wide { grid-column: 1 / -1; }
  .setting-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .setting-label { font-size: 13px; font-weight: 600; }
  .setting-desc { font-size: 11.5px; color: var(--muted); line-height: 1.35; }
  .tag-ovr { font-size: 10px; padding: 1px 6px; border-radius: 999px; background: rgba(76,141,255,0.2);
             color: #8ab6ff; border: 1px solid rgba(76,141,255,0.45); }
  .tag-env { font-size: 10px; padding: 1px 6px; border-radius: 6px; background: var(--bg); color: var(--muted);
             font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .chk-row { display: inline-flex; align-items: center; gap: 7px; font-size: 13px; cursor: pointer; }
  .chk-row input[type="checkbox"] { width: 16px; height: 16px; accent-color: var(--accent); cursor: pointer; }
  .env-pills { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
  .env-pill { font-size: 11.5px; padding: 3px 8px; border-radius: 6px; background: var(--bg);
              border: 1px solid var(--border); color: var(--muted); }
  .env-pill.on { border-color: rgba(48,164,108,0.5); color: #7ce3b0; }
  .model-chips { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 4px; }
  .model-chip { font-size: 11px; padding: 2px 7px; border-radius: 6px; background: var(--bg);
                border: 1px solid var(--border); color: var(--muted); cursor: pointer; }
  .model-chip:hover { border-color: var(--accent); color: var(--text); }
  .merge-banner { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
                  gap: 10px; background: rgba(76, 141, 255, 0.10); border: 1px solid rgba(76, 141, 255, 0.35);
                  border-radius: 9px; padding: 10px 12px; margin-bottom: 14px; font-size: 13px; }
  .merge-chips { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .merge-chip { display: inline-flex; align-items: center; gap: 6px; background: var(--card);
                border: 1px solid var(--border); border-radius: 999px; padding: 3px 10px; font-size: 12px; }
  .merge-chip .jump { cursor: pointer; color: #9ec0ff; }
  .merge-chip .jump:hover { text-decoration: underline; }
  .merge-chip .rm { background: none; border: none; color: var(--muted); padding: 0 2px; font-size: 13px; cursor: pointer; }
  .merge-chip .rm:hover { color: var(--danger); }
  .suggest-banner { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
                    gap: 10px; background: rgba(48, 164, 108, 0.11); border: 1px solid rgba(48, 164, 108, 0.38);
                    border-radius: 9px; padding: 10px 12px; margin-bottom: 14px; font-size: 13px; }
  .merge-picker { background: var(--panel); border: 1px solid var(--accent); border-radius: 10px;
                  padding: 14px; margin-bottom: 16px; }
  .merge-picker-list { max-height: 250px; overflow-y: auto; border: 1px solid var(--border);
                       border-radius: 8px; background: var(--bg); margin: 10px 0; padding: 6px; }
  .merge-opt { display: flex; align-items: center; justify-content: space-between; gap: 8px;
               padding: 6px 8px; border-radius: 6px; font-size: 13px; cursor: pointer; }
  .merge-opt:hover { background: var(--card); }
  .section-title { margin: 20px 0 10px 0; font-size: 15px; font-weight: 600; color: var(--muted); }
  .badge.merged { color: #8ab6ff; border: 1px solid rgba(76, 141, 255, 0.35); }
  @media (max-width: 780px) {
    .layout { flex-direction: column; }
    aside { width: 100%; max-height: 36vh; border-right: none; border-bottom: 1px solid var(--border); }
  }
</style>
</head>
<body>
<header>
  <h1><img src="/favicon.svg" alt="" />JRiver Backdrop Curator <span class="tagline">· Theater View Slideshow Reviewer</span></h1>
  <div class="top-actions">
    <button id="nowPlayingBtn" class="primary">▶ Now Playing</button>
    <button id="settingsTabBtn">⚙ Settings &amp; Run</button>
    <button id="blocklistTabBtn">Blocklist</button>
    <button id="refreshBtn">↻ Refresh</button>
    <span id="userBadge" class="sub" style="display:none"></span>
    <a id="logoutBtn" href="/logout" style="display:none;text-decoration:none"><button type="button">Sign out</button></a>
  </div>
</header>
<div id="jobBanner">
  <div class="job-bar">
    <div class="job-left">
      <span id="jobDot" class="dot"></span>
      <strong id="jobTitle">Idle</strong>
      <span id="jobMeta" class="sub"></span>
      <span id="jobLastLog" class="job-log-line"></span>
    </div>
    <div style="display:flex;gap:6px">
      <button id="toggleLogsBtn" type="button" style="padding:4px 9px;font-size:12px">Logs</button>
      <button id="dismissBannerBtn" type="button" style="padding:4px 9px;font-size:12px;display:none">✕</button>
    </div>
  </div>
  <pre id="jobLogBox" class="log-box" style="display:none"></pre>
</div>
<div class="layout">
  <aside>
    <div class="sidebar-controls">
      <div class="filter-row" id="kindRow" style="display:none">
        <button data-kind="music" class="active">Music</button>
        <button data-kind="movie">Movies</button>
        <button data-kind="tv">TV</button>
      </div>
      <input id="searchBox" type="search" placeholder="Filter titles / artists..." />
      <div class="filter-row" id="countRow">
        <button data-filter="all" class="active">All</button>
        <button data-filter="sparse">&lt; 5</button>
        <button data-filter="zero">0</button>
      </div>
    </div>
    <ul id="artistList"></ul>
  </aside>
  <main id="mainPane">
    <div class="sub">Select an artist on the left, or click <strong>▶ Now Playing</strong> to jump straight to Theater View.</div>
  </main>
</div>
<div id="toast"></div>
<div id="lightbox" onclick="this.style.display='none'"><img id="lightboxImg" alt="Preview" /></div>
<script>
let allArtists = [];
let activeKind = "music";
let activeFilter = "all";
let selectedArtist = null;
let selectedKind = "music";

function toast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.display = "block";
  clearTimeout(el._t);
  el._t = setTimeout(() => { el.style.display = "none"; }, 3200);
}

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\\"":"&quot;","'":"&#39;"}[c]));
}

async function apiFetch(url, opts) {
  const res = await fetch(url, opts);
  if (res.status === 401) {
    window.location.href = "/login?next=" + encodeURIComponent(window.location.pathname);
    throw new Error("Authentication required");
  }
  return res;
}

async function loadAuthInfo() {
  try {
    const res = await fetch("/api/auth/me");
    if (!res.ok) return;
    const info = await res.json();
    if (info.auth_enabled && info.user) {
      const badge = document.getElementById("userBadge");
      badge.textContent = info.user;
      badge.style.display = "inline";
      document.getElementById("logoutBtn").style.display = "inline-block";
    }
  } catch (_e) {}
}

async function loadArtists() {
  const res = await apiFetch("/api/artists");
  allArtists = await res.json();
  if (allArtists.length && !allArtists.some(a => (a.media_kind || "music") === activeKind)) {
    activeKind = allArtists[0].media_kind || "music";
    selectedKind = activeKind;
    document.querySelectorAll("#kindRow button").forEach(b => b.classList.toggle("active", b.dataset.kind === activeKind));
  }
  renderSidebar();
}

function renderSidebar() {
  const kindsPresent = new Set(allArtists.map(a => a.media_kind || "music"));
  const showKindRow = kindsPresent.size > 1 || kindsPresent.has("movie") || kindsPresent.has("tv");
  document.getElementById("kindRow").style.display = showKindRow ? "flex" : "none";
  const q = document.getElementById("searchBox").value.trim().toLowerCase();
  const ul = document.getElementById("artistList");
  const filtered = allArtists.filter(a => {
    if ((a.media_kind || "music") !== activeKind) return false;
    if (q && !a.name.toLowerCase().includes(q)) return false;
    const total = a.count + (a.merged_images || 0);
    if (activeFilter === "sparse") return total > 0 && total < 5;
    if (activeFilter === "zero") return total === 0;
    return true;
  });
  ul.innerHTML = filtered.map(a => {
    const mergedImg = a.merged_images || 0;
    const isMerged = (a.merged_sources || 0) > 0;
    const total = a.count + mergedImg;
    const badgeText = isMerged ? `${a.count}+${mergedImg} ⇄` : `${a.count}`;
    const badgeCls = total === 0 ? "zero" : (isMerged ? "merged" : "");
    return `
      <li class="${a.name === selectedArtist && (a.media_kind || "music") === selectedKind ? "selected" : ""}" data-artist="${esc(a.name)}" data-kind="${esc(a.media_kind || "music")}">
        <span>${esc(a.name)}</span>
        <span class="badge ${badgeCls}">${badgeText}</span>
      </li>
    `;
  }).join("");
  ul.querySelectorAll("li").forEach(li => {
    li.onclick = () => selectArtist(li.dataset.artist, li.dataset.kind);
  });
}

function kindLabel(k) {
  return k === "movie" ? "Movie" : (k === "tv" ? "TV" : "Music");
}

async function saveMerges(targetName, targetKind, sources) {
  toast("Updating merged Rich Data...");
  const res = await apiFetch("/api/merges", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({target_name: targetName, target_kind: targetKind, sources}),
  });
  const out = await res.json();
  if (!res.ok || !out.ok) {
    toast("Merge update failed: " + (out.error || res.status));
    return;
  }
  const bits = [`${out.total_images} image(s) in Rich Data`];
  if (out.mcws_synced) bits.push(`linked ${out.mcws_linked} track(s) in JRiver`);
  else if (out.mcws_error) bits.push(`MCWS note: ${out.mcws_error}`);
  toast("Saved merge: " + bits.join(" · "));
  await loadArtists();
  selectArtist(targetName, targetKind);
}

function openMergePicker(data) {
  const host = document.getElementById("mergePickerHost");
  if (!host) return;
  if (host.innerHTML.trim()) {
    host.innerHTML = "";
    return;
  }
  const targetName = data.artist;
  const targetKind = data.media_kind || "music";
  const selectedKeys = new Set((data.merges || []).map(m => `${m.media_kind}::${m.name.toLowerCase()}`));
  let pickerKind = "all";

  host.innerHTML = `
    <div class="merge-picker">
      <div class="setting-head" style="margin-bottom:8px">
        <strong>Merge Rich Data into ${esc(targetName)}</strong>
        <span class="sub">Selected items' images are bundled into this item's Rich Data zip automatically.</span>
      </div>
      <div class="run-row">
        <input id="mergeSearch" type="search" placeholder="Search music artists, movies, or TV shows..." style="flex:1;min-width:200px" />
        <div class="filter-row" id="mergeKindRow" style="flex:0 0 auto">
          <button type="button" data-mk="all" class="active">All</button>
          <button type="button" data-mk="music">Music</button>
          <button type="button" data-mk="movie">Movies</button>
          <button type="button" data-mk="tv">TV</button>
        </div>
      </div>
      <div id="mergePickerList" class="merge-picker-list"></div>
      <div style="display:flex;gap:8px;justify-content:flex-end">
        <button type="button" id="cancelMergeBtn">Cancel</button>
        <button type="button" id="saveMergeBtn" class="primary">Save &amp; Sync Rich Data</button>
      </div>
    </div>`;

  function renderPickerList() {
    const q = document.getElementById("mergeSearch").value.trim().toLowerCase();
    const listEl = document.getElementById("mergePickerList");
    const candidates = allArtists
      .filter(a => {
        const ak = a.media_kind || "music";
        if (ak === targetKind && a.name.toLowerCase() === targetName.toLowerCase()) return false;
        if (pickerKind !== "all" && ak !== pickerKind) return false;
        if (q && !a.name.toLowerCase().includes(q)) return false;
        return true;
      })
      .sort((a, b) => {
        const ka = `${a.media_kind || "music"}::${a.name.toLowerCase()}`;
        const kb = `${b.media_kind || "music"}::${b.name.toLowerCase()}`;
        const sa = selectedKeys.has(ka) ? 0 : 1;
        const sb = selectedKeys.has(kb) ? 0 : 1;
        if (sa !== sb) return sa - sb;
        return a.name.localeCompare(b.name);
      });

    listEl.innerHTML = candidates.slice(0, 250).map(a => {
      const ak = a.media_kind || "music";
      const k = `${ak}::${a.name.toLowerCase()}`;
      const checked = selectedKeys.has(k) ? "checked" : "";
      return `
        <label class="merge-opt">
          <span class="chk-row">
            <input type="checkbox" data-mname="${esc(a.name)}" data-mkind="${esc(ak)}" ${checked} />
            <span class="pill">${esc(kindLabel(ak))}</span>
            <span>${esc(a.name)}</span>
          </span>
          <span class="badge ${a.count === 0 ? "zero" : ""}">${a.count}</span>
        </label>`;
    }).join("") || `<div class="sub" style="padding:8px">No matching items.</div>`;

    listEl.querySelectorAll('input[type="checkbox"]').forEach(cb => {
      cb.onchange = () => {
        const k = `${cb.dataset.mkind}::${cb.dataset.mname.toLowerCase()}`;
        if (cb.checked) selectedKeys.add(k);
        else selectedKeys.delete(k);
      };
    });
  }

  document.getElementById("mergeSearch").addEventListener("input", renderPickerList);
  host.querySelectorAll("#mergeKindRow button").forEach(b => {
    b.onclick = () => {
      host.querySelectorAll("#mergeKindRow button").forEach(x => x.classList.remove("active"));
      b.classList.add("active");
      pickerKind = b.dataset.mk;
      renderPickerList();
    };
  });
  document.getElementById("cancelMergeBtn").onclick = () => { host.innerHTML = ""; };
  document.getElementById("saveMergeBtn").onclick = () => {
    const byKey = new Map(allArtists.map(a => [`${a.media_kind || "music"}::${a.name.toLowerCase()}`, {name: a.name, media_kind: a.media_kind || "music"}]));
    for (const m of (data.merges || [])) {
      const mk = `${m.media_kind}::${m.name.toLowerCase()}`;
      if (!byKey.has(mk)) byKey.set(mk, {name: m.name, media_kind: m.media_kind});
    }
    const sources = [];
    for (const k of selectedKeys) {
      if (byKey.has(k)) sources.push(byKey.get(k));
    }
    saveMerges(targetName, targetKind, sources);
  };
  renderPickerList();
}

async function selectArtist(name, kind = "music") {
  selectedArtist = name;
  selectedKind = kind;
  activeKind = kind;
  document.querySelectorAll("#kindRow button").forEach(b => b.classList.toggle("active", b.dataset.kind === kind));
  renderSidebar();
  const pane = document.getElementById("mainPane");
  pane.innerHTML = `<div class="sub">Loading ${esc(name)}...</div>`;
  const res = await apiFetch("/api/artists/" + encodeURIComponent(name) + "/images?kind=" + encodeURIComponent(kind));
  const data = await res.json();
  const itemKind = data.media_kind || kind;
  const recurateBtn = `<button class="recurate-btn" data-artist="${esc(data.artist)}" data-kind="${esc(itemKind)}">↻ Re-curate</button>`;
  const mergeBtn = `<button class="merge-btn">⇄ Merge Rich Data${data.merges?.length ? ` (${data.merges.length})` : ""}</button>`;
  const resetBtn = data.images.length
    ? `<button class="danger-outline reset-recurate-btn" data-artist="${esc(data.artist)}" data-kind="${esc(itemKind)}" data-count="${data.count}">⟲ Reset &amp; Re-curate</button>`
    : "";

  const countDesc = data.merged_count
    ? `${data.count} direct + ${data.merged_count} merged image(s)`
    : `${data.count} image(s)`;

  const suggestHtml = (data.suggestions && data.suggestions.length)
    ? `<div class="suggest-banner">
         <div><strong>Suggested Rich Data merge:</strong> ${data.suggestions.map(s => `${esc(s.name)} <span class="sub">(${esc(kindLabel(s.media_kind))}, ${s.count})</span>`).join(", ")}</div>
         <button id="applySuggestBtn" class="primary">Apply Suggestion</button>
       </div>`
    : "";

  const mergesHtml = (data.merges && data.merges.length)
    ? `<div class="merge-banner">
         <div class="merge-chips">
           <span class="sub">Merged from:</span>
           ${data.merges.map(m => `
             <span class="merge-chip">
               <span class="pill">${esc(kindLabel(m.media_kind))}</span>
               <span class="jump" data-jname="${esc(m.name)}" data-jkind="${esc(m.media_kind)}">${esc(m.name)} (${m.count})</span>
               <button type="button" class="rm" title="Remove merge" data-rname="${esc(m.name)}" data-rkind="${esc(m.media_kind)}">×</button>
             </span>
           `).join("")}
         </div>
       </div>`
    : "";

  const directGrid = data.images.length
    ? `<div class="grid">
        ${data.images.map((img, idx) => `
          <div class="card" id="card-${idx}">
            <div class="thumb-wrap" data-url="${esc(img.url)}">
              <img loading="lazy" src="${esc(img.url)}?t=${Date.now()}" alt="${esc(img.filename)}" />
            </div>
            <div class="card-body">
              <div class="meta-row">
                <span class="pill">${esc(img.source)}</span>
                ${img.ai_score ? `<span class="pill">AI ${img.ai_score}/10</span>` : ""}
                ${img.width && img.height ? `<span>${img.width}×${img.height}</span>` : ""}
                <span>${img.size_kb} KB</span>
              </div>
              ${img.reason ? `<div class="reason">${esc(img.reason)}</div>` : ""}
              <div class="card-foot">
                <span class="fname" title="${esc(img.filename)}">${esc(img.filename)}</span>
                <button class="danger reject-btn" data-card="card-${idx}" data-kind="${esc(itemKind)}" data-artist="${esc(data.artist)}" data-filename="${esc(img.filename)}">Reject &amp; Block</button>
              </div>
            </div>
          </div>
        `).join("")}
      </div>`
    : (data.merged_images?.length
        ? `<div class="sub">No direct images saved for this item — using ${data.merged_images.length} merged image(s) below in Rich Data.</div>`
        : `<div class="sub">No images on disk for this item yet. Click <strong>↻ Re-curate</strong> or <strong>⇄ Merge Rich Data</strong> to combine from existing items.</div>`);

  const mergedGrid = (data.merged_images && data.merged_images.length)
    ? `<div class="section-title">Included via Rich Data Merge (${data.merged_images.length})</div>
       <div class="grid">
         ${data.merged_images.map(img => `
           <div class="card">
             <div class="thumb-wrap" data-url="${esc(img.url)}">
               <img loading="lazy" src="${esc(img.url)}?t=${Date.now()}" alt="${esc(img.filename)}" />
             </div>
             <div class="card-body">
               <div class="meta-row">
                 <span class="pill">${esc(kindLabel(img.from_kind))}</span>
                 <span>${img.size_kb} KB</span>
               </div>
               <div class="card-foot">
                 <span class="fname" title="${esc(img.filename)}">${esc(img.filename)}</span>
                 <button type="button" class="jump-source-btn" data-jname="${esc(img.from_name)}" data-jkind="${esc(img.from_kind)}">From: ${esc(img.from_name)}</button>
               </div>
             </div>
           </div>
         `).join("")}
       </div>`
    : "";

  pane.innerHTML = `
    <div class="main-head">
      <div>
        <h2>${esc(data.artist)}</h2>
        <span class="sub">${countDesc} ${data.has_zip ? "• Rich Data zip ready" : ""}</span>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">${recurateBtn}${mergeBtn}${resetBtn}</div>
    </div>
    <div id="mergePickerHost"></div>
    ${suggestHtml}
    ${mergesHtml}
    ${directGrid}
    ${mergedGrid}`;

  pane.querySelectorAll(".thumb-wrap").forEach(el => {
    el.onclick = () => openLightbox(el.dataset.url);
  });
  pane.querySelectorAll(".reject-btn").forEach(btn => {
    btn.onclick = () => rejectImage(btn.dataset.artist, btn.dataset.filename, btn.dataset.card, btn.dataset.kind);
  });
  pane.querySelectorAll(".jump, .jump-source-btn").forEach(el => {
    el.onclick = () => selectArtist(el.dataset.jname, el.dataset.jkind);
  });
  pane.querySelectorAll(".merge-chip .rm").forEach(btn => {
    btn.onclick = () => {
      const remaining = (data.merges || []).filter(
        m => !(m.media_kind === btn.dataset.rkind && m.name.toLowerCase() === btn.dataset.rname.toLowerCase())
      );
      saveMerges(data.artist, itemKind, remaining);
    };
  });
  const applyBtn = document.getElementById("applySuggestBtn");
  if (applyBtn) {
    applyBtn.onclick = () => {
      const combined = [...(data.merges || []), ...(data.suggestions || [])].map(s => ({
        name: s.name,
        media_kind: s.media_kind,
      }));
      saveMerges(data.artist, itemKind, combined);
    };
  }
  const mBtn = pane.querySelector(".merge-btn");
  if (mBtn) mBtn.onclick = () => openMergePicker(data);
  const rcBtn = pane.querySelector(".recurate-btn");
  if (rcBtn) rcBtn.onclick = () => triggerRecurate(rcBtn.dataset.artist, rcBtn.dataset.kind, false);
  const rstBtn = pane.querySelector(".reset-recurate-btn");
  if (rstBtn) {
    rstBtn.onclick = () => {
      const cnt = rstBtn.dataset.count || "all";
      if (!confirm(`Delete all ${cnt} saved image(s) for ${rstBtn.dataset.artist} and run a fresh search?\\n\\nPreviously blocklisted images will remain permanently blocked.`)) return;
      triggerRecurate(rstBtn.dataset.artist, rstBtn.dataset.kind, true);
    };
  }
}

function openLightbox(url) {
  document.getElementById("lightboxImg").src = url;
  document.getElementById("lightbox").style.display = "flex";
}

async function rejectImage(artist, filename, cardId, kind = "music") {
  const card = document.getElementById(cardId);
  if (card) card.style.opacity = "0.4";
  const res = await apiFetch("/api/reject", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({artist, filename, media_kind: kind}),
  });
  const data = await res.json();
  if (!res.ok || !data.ok) {
    if (card) card.style.opacity = "1";
    toast("Reject failed: " + (data.error || res.status));
    return;
  }
  if (card) card.remove();
  const entry = allArtists.find(a => a.name === artist && (a.media_kind || "music") === kind);
  if (entry) entry.count = data.remaining;
  renderSidebar();
  toast(`Blocked ${filename}${data.zip_updated ? " & updated Rich Data zip" : ""}`);
}

async function jumpNowPlaying() {
  toast("Checking JRiver Now Playing...");
  const res = await apiFetch("/api/now-playing");
  const data = await res.json();
  if (!data.playing || !data.artist) {
    toast("Nothing playing right now (or set JRIVER_PLAYBACK_URL in .env if playing on another client).");
    return;
  }
  const kind = data.media_kind || "music";
  const match = allArtists.find(a => a.name.toLowerCase() === data.artist.toLowerCase() && (a.media_kind || "music") === kind);
  toast(`Now Playing: ${data.artist}${data.track && data.track !== data.artist ? " — " + data.track : ""}`);
  selectArtist(match ? match.name : data.artist, kind);
}

async function showBlocklist() {
  selectedArtist = null;
  renderSidebar();
  const res = await apiFetch("/api/blocklist");
  const rows = await res.json();
  const pane = document.getElementById("mainPane");
  if (!rows.length) {
    pane.innerHTML = `<div class="main-head"><h2>Permanent Blocklist</h2></div><div class="sub">No rejected images yet.</div>`;
    return;
  }
  pane.innerHTML = `
    <div class="main-head"><h2>Permanent Blocklist (${rows.length})</h2><span class="sub">Blocked by URL and pHash (immune to --force)</span></div>
    <table>
      <thead><tr><th>Artist</th><th>File</th><th>pHash</th><th>Blocked At</th><th></th></tr></thead>
      <tbody>
        ${rows.map(r => `
          <tr id="blk-${r.id}">
            <td>${esc(r.artist_name)}</td>
            <td>${esc(r.filename || "")}</td>
            <td><code>${esc(r.phash || "")}</code></td>
            <td>${esc((r.blocked_at || "").slice(0, 19).replace("T", " "))}</td>
            <td><button onclick="unblock(${r.id})">Unblock</button></td>
          </tr>
        `).join("")}
      </tbody>
    </table>`;
}

async function unblock(id) {
  const res = await apiFetch("/api/blocklist/" + id, {method: "DELETE"});
  if (res.ok) {
    const tr = document.getElementById("blk-" + id);
    if (tr) tr.remove();
    toast("Removed from blocklist");
  }
}

let lastJobRunning = false;
let lastCompletedJobId = 0;
let jobPollTimer = null;
let logsExpanded = false;
let dismissedJobId = 0;

function renderJobBanner(job) {
  const banner = document.getElementById("jobBanner");
  const dot = document.getElementById("jobDot");
  const title = document.getElementById("jobTitle");
  const meta = document.getElementById("jobMeta");
  const lastLog = document.getElementById("jobLastLog");
  const logBox = document.getElementById("jobLogBox");
  const dismissBtn = document.getElementById("dismissBannerBtn");

  if (!job || !job.job_id || (!job.running && dismissedJobId === job.job_id)) {
    banner.style.display = "none";
    return;
  }
  banner.style.display = "block";
  dot.className = "dot " + (job.running ? "pulse" : (job.error ? "err" : "ok"));
  title.textContent = job.running ? (job.description || "Running...") : (job.error ? `Failed: ${job.description}` : `Done: ${job.description}`);
  const parts = [];
  if (job.elapsed_seconds != null) parts.push(`${job.elapsed_seconds}s`);
  if (!job.running && job.result) {
    parts.push(`saved=${job.result.images_saved ?? 0}`);
    if (job.result.rich_data_zips_updated) parts.push(`zips=${job.result.rich_data_zips_updated}`);
  }
  if (job.error) parts.push(job.error);
  meta.textContent = parts.join(" · ");
  const logs = job.logs || [];
  lastLog.textContent = logs.length ? logs[logs.length - 1] : "";
  logBox.textContent = logs.join("\\n");
  logBox.style.display = logsExpanded ? "block" : "none";
  if (logsExpanded) logBox.scrollTop = logBox.scrollHeight;
  dismissBtn.style.display = job.running ? "none" : "inline-block";
  dismissBtn.onclick = () => { dismissedJobId = job.job_id; banner.style.display = "none"; };
}

async function pollJobStatus() {
  try {
    const res = await apiFetch("/api/jobs/status");
    const job = await res.json();
    renderJobBanner(job);
    const justFinished = lastJobRunning && !job.running && job.job_id && job.job_id !== lastCompletedJobId;
    lastJobRunning = Boolean(job.running);
    if (justFinished) {
      lastCompletedJobId = job.job_id;
      toast(job.error ? `Job failed: ${job.error}` : `Finished: ${job.description} (saved ${job.result?.images_saved ?? 0})`);
      await loadArtists();
      if (selectedArtist) selectArtist(selectedArtist, selectedKind);
    }
    clearTimeout(jobPollTimer);
    jobPollTimer = setTimeout(pollJobStatus, job.running ? 2000 : 15000);
  } catch (_e) {
    clearTimeout(jobPollTimer);
    jobPollTimer = setTimeout(pollJobStatus, 15000);
  }
}

async function triggerJob(payload) {
  const res = await apiFetch("/api/jobs/run", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok || !data.ok) {
    toast(data.error || "Could not start job");
    if (data.job) renderJobBanner(data.job);
    return;
  }
  dismissedJobId = 0;
  lastJobRunning = true;
  renderJobBanner(data.job);
  toast(`Started: ${data.job.description}`);
  clearTimeout(jobPollTimer);
  jobPollTimer = setTimeout(pollJobStatus, 1500);
}

function triggerRecurate(artist, kind, reset = false) {
  triggerJob({action: "recurate", artist, media_kind: kind, force: true, reset});
}

const GROUP_TITLES = {
  media: "Media Discovery & Rich Data Sync",
  ai: "Local Ollama Vision Curation & Prompts",
  quality: "Targets & Image Quality Thresholds",
  sources: "Free Sources & Schedule",
};

function renderFieldInput(f, ollamaModels) {
  if (f.kind === "bool") {
    return `<label class="chk-row"><input type="checkbox" data-key="${esc(f.key)}" data-kind="bool" ${f.value ? "checked" : ""} /> Enabled</label>`;
  }
  if (f.kind === "text") {
    return `<textarea data-key="${esc(f.key)}" data-kind="text" placeholder="Optional extra guidance...">${esc(f.value || "")}</textarea>`;
  }
  if (f.kind === "int" || f.kind === "float") {
    const step = f.kind === "float" ? "0.05" : "1";
    const minAttr = f.min != null ? `min="${f.min}"` : "";
    const maxAttr = f.max != null ? `max="${f.max}"` : "";
    return `<input type="number" step="${step}" ${minAttr} ${maxAttr} data-key="${esc(f.key)}" data-kind="${f.kind}" value="${esc(f.value)}" />`;
  }
  if (f.kind === "list") {
    const joined = Array.isArray(f.value) ? f.value.join(", ") : (f.value || "");
    return `<input type="text" data-key="${esc(f.key)}" data-kind="list" value="${esc(joined)}" />`;
  }
  if (f.key === "ollama_model") {
    const chips = (ollamaModels || []).map(m =>
      `<span class="model-chip" data-model="${esc(m)}">${esc(m)}</span>`
    ).join("");
    return `<input type="text" list="ollamaModelsList" data-key="${esc(f.key)}" data-kind="str" value="${esc(f.value || "")}" />
      <datalist id="ollamaModelsList">${(ollamaModels || []).map(m => `<option value="${esc(m)}"></option>`).join("")}</datalist>
      ${chips ? `<div class="model-chips">${chips}</div>` : ""}`;
  }
  return `<input type="text" data-key="${esc(f.key)}" data-kind="str" value="${esc(f.value || "")}" />`;
}

async function showSettings() {
  selectedArtist = null;
  renderSidebar();
  const pane = document.getElementById("mainPane");
  pane.innerHTML = `<div class="sub">Loading settings...</div>`;

  const [setRes, olRes] = await Promise.all([
    apiFetch("/api/settings"),
    apiFetch("/api/ollama/models").catch(() => null),
  ]);
  const data = await setRes.json();
  let ollamaModels = [];
  if (olRes && olRes.ok) {
    const ol = await olRes.json();
    ollamaModels = ol.models || [];
  }

  const groups = ["media", "ai", "quality", "sources"];
  const env = data.env_status || {};
  const statusPills = [
    ["JRiver", env.jriver_url, true],
    ["Ollama", env.ollama_host, true],
    ["Fanart.tv key", env.fanart_configured ? "configured" : "not set", env.fanart_configured],
    ["TMDb key", env.tmdb_configured ? "configured" : "not set", env.tmdb_configured],
    ["Discogs", env.discogs_configured ? "configured" : "not set", env.discogs_configured],
    ["Genius", env.genius_configured ? "configured" : "not set", env.genius_configured],
    ["SearXNG", env.searxng_configured ? "configured" : "not set", env.searxng_configured],
    ["JRiver Auth", env.jriver_auth_configured ? "configured" : "not set", env.jriver_auth_configured],
  ];

  const cardsHtml = groups.map(g => {
    const items = (data.fields || []).filter(f => f.group === g);
    return `
      <div class="panel-card">
        <h3>${esc(GROUP_TITLES[g] || g)}</h3>
        <div class="settings-grid">
          ${items.map(f => `
            <div class="setting-item ${f.kind === "text" || f.kind === "list" ? "wide" : ""}">
              <div class="setting-head">
                <span class="setting-label">${esc(f.label)}</span>
                <span style="display:flex;gap:5px;align-items:center">
                  ${f.overridden ? `<span class="tag-ovr">UI override</span>` : ""}
                  <span class="tag-env">${esc(f.env_var)}</span>
                </span>
              </div>
              <div class="setting-desc">${esc(f.description)}</div>
              <div class="field-ctrl">${renderFieldInput(f, ollamaModels)}</div>
            </div>
          `).join("")}
        </div>
      </div>`;
  }).join("");

  pane.innerHTML = `
    <div class="main-head">
      <div>
        <h2>Settings &amp; Manual Runs</h2>
        <span class="sub">Overrides save to SQLite (${data.override_count || 0} active) and apply immediately on the next run.</span>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        <button id="saveSettingsTopBtn" class="primary">Save Settings</button>
        <button id="resetSettingsBtn">Reset to .env Defaults</button>
      </div>
    </div>

    <div class="panel-card">
      <h3>Manual Actions</h3>
      <div class="run-row">
        <select id="runMediaSel">
          <option value="all">Configured default (all enabled)</option>
          <option value="music">Music only</option>
          <option value="video">Video only (Movies + TV + Music Videos)</option>
          <option value="movies">Movies only</option>
          <option value="tv">TV Shows only</option>
          <option value="music-videos">Music Videos only</option>
        </select>
        <label class="chk-row"><input type="checkbox" id="runMissingChk" /> Missing only (0 images)</label>
        <label class="chk-row"><input type="checkbox" id="runForceChk" /> Force recheck</label>
        <button id="runNowBtn" class="primary">▶ Run Curation Now</button>
        <button id="syncRichDataBtn">⇄ Sync Rich Data Now</button>
      </div>
    </div>

    <form id="settingsForm">${cardsHtml}</form>

    <div class="panel-card">
      <h3>Environment-Managed Settings (.env)</h3>
      <div class="sub">Paths, container ports, API keys, and Web UI / OIDC authentication stay in <code>.env</code> for security.</div>
      <div class="env-pills">
        ${statusPills.map(([k, v, on]) => `<span class="env-pill ${on ? "on" : ""}">${esc(k)}: ${esc(v)}</span>`).join("")}
      </div>
    </div>

    <div style="display:flex;gap:8px;margin-bottom:24px">
      <button id="saveSettingsBotBtn" class="primary">Save Settings</button>
    </div>`;

  pane.querySelectorAll(".model-chip").forEach(chip => {
    chip.onclick = () => {
      const inp = pane.querySelector('input[data-key="ollama_model"]');
      if (inp) inp.value = chip.dataset.model;
    };
  });

  document.getElementById("runNowBtn").onclick = () => {
    triggerJob({
      action: "run",
      media: document.getElementById("runMediaSel").value,
      missing_only: document.getElementById("runMissingChk").checked,
      force: document.getElementById("runForceChk").checked,
    });
  };
  document.getElementById("syncRichDataBtn").onclick = () => {
    triggerJob({
      action: "sync_rich_data",
      media: document.getElementById("runMediaSel").value,
    });
  };

  async function saveAllSettings() {
    const values = {};
    pane.querySelectorAll("#settingsForm [data-key]").forEach(el => {
      const key = el.dataset.key;
      const kind = el.dataset.kind;
      if (kind === "bool") values[key] = el.checked;
      else values[key] = el.value;
    });
    const res = await apiFetch("/api/settings", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({values}),
    });
    const out = await res.json();
    if (!res.ok || !out.ok) {
      toast("Save failed: " + (out.error || res.status));
      return;
    }
    toast("Settings saved");
    showSettings();
  }

  document.getElementById("saveSettingsTopBtn").onclick = saveAllSettings;
  document.getElementById("saveSettingsBotBtn").onclick = saveAllSettings;
  document.getElementById("resetSettingsBtn").onclick = async () => {
    if (!confirm("Reset all Web UI overrides back to your .env defaults?")) return;
    const res = await apiFetch("/api/settings/reset", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({}),
    });
    if (res.ok) {
      toast("Reset all settings to .env defaults");
      showSettings();
    }
  };
}

document.getElementById("searchBox").addEventListener("input", renderSidebar);
document.querySelectorAll("#kindRow button").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll("#kindRow button").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    activeKind = btn.dataset.kind;
    renderSidebar();
  };
});
document.querySelectorAll("#countRow button").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll("#countRow button").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    activeFilter = btn.dataset.filter;
    renderSidebar();
  };
});
document.getElementById("nowPlayingBtn").onclick = jumpNowPlaying;
document.getElementById("settingsTabBtn").onclick = showSettings;
document.getElementById("blocklistTabBtn").onclick = showBlocklist;
document.getElementById("refreshBtn").onclick = () => {
  loadArtists().then(() => { if (selectedArtist) selectArtist(selectedArtist, selectedKind); });
};
document.getElementById("toggleLogsBtn").onclick = () => {
  logsExpanded = !logsExpanded;
  const logBox = document.getElementById("jobLogBox");
  logBox.style.display = logsExpanded ? "block" : "none";
  if (logsExpanded) logBox.scrollTop = logBox.scrollHeight;
};

loadAuthInfo();
loadArtists();
pollJobStatus();
</script>
</body>
</html>
"""


def _make_handler(config: Config, auth: AuthManager, jobs: JobManager):
    jriver = JRiverClient(config)

    class ReviewHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            logger.debug("web_ui %s - %s", self.address_string(), format % args)

        def _is_https(self) -> bool:
            proto = (self.headers.get("X-Forwarded-Proto") or "").split(",")[0].strip().lower()
            if proto == "https":
                return True
            return config.oidc_redirect_uri.strip().lower().startswith("https://")

        def _current_session(self) -> SessionInfo | None:
            return auth.get_session_from_cookie_header(self.headers.get("Cookie"))

        def _send_redirect(self, location: str, *, set_cookie: str | None = None) -> None:
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", location)
            self.send_header("Cache-Control", "no-store")
            if set_cookie:
                self.send_header("Set-Cookie", set_cookie)
            self.end_headers()

        def _send_json(self, payload: object, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html_text: str, status: int = HTTPStatus.OK) -> None:
            raw = html_text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(
            self, raw: bytes, content_type: str, *, cache_control: str = "public, max-age=86400"
        ) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", cache_control)
            self.end_headers()
            self.wfile.write(raw)

        def _require_auth(self, *, is_api: bool) -> SessionInfo | None:
            if not auth.enabled:
                return SessionInfo(user="", method="none", exp=0)
            session = self._current_session()
            if session is not None:
                return session
            if is_api:
                self._send_json(
                    {"ok": False, "error": "Authentication required"},
                    status=HTTPStatus.UNAUTHORIZED,
                )
            else:
                next_q = urlencode({"next": sanitize_next_path(self.path)})
                self._send_redirect(f"/login?{next_q}")
            return None

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            params = parse_qs(parsed.query)
            try:
                # Always-public icons
                if path == "/favicon.svg":
                    self._send_bytes(_FAVICON_SVG.encode("utf-8"), "image/svg+xml; charset=utf-8")
                    return

                if path == "/favicon.ico":
                    self._send_bytes(_favicon_ico_bytes(), "image/x-icon")
                    return

                if path == "/favicon-32.png":
                    self._send_bytes(_favicon_png_bytes(32), "image/png")
                    return

                if path == "/apple-touch-icon.png":
                    self._send_bytes(_favicon_png_bytes(180), "image/png")
                    return

                # Auth routes
                if path == "/login":
                    if not auth.enabled or self._current_session() is not None:
                        self._send_redirect(sanitize_next_path((params.get("next") or ["/"])[0]))
                        return
                    next_path = sanitize_next_path((params.get("next") or ["/"])[0])
                    err = (params.get("error") or [""])[0]
                    self._send_html(auth.render_login_page(error=err, next_path=next_path))
                    return

                if path == "/auth/oidc/login":
                    if not auth.oidc_enabled:
                        self._send_redirect("/login")
                        return
                    next_path = sanitize_next_path((params.get("next") or ["/"])[0])
                    redirect_uri = auth.resolve_redirect_uri(
                        self.headers.get("Host", ""), is_https=self._is_https()
                    )
                    try:
                        auth_url = auth.start_oidc_login(redirect_uri, next_path=next_path)
                        self._send_redirect(auth_url)
                    except Exception as exc:
                        logger.warning("OIDC login initiation failed: %s", exc)
                        self._send_html(
                            auth.render_login_page(
                                error=f"OIDC sign-in failed to start: {exc}",
                                next_path=next_path,
                            ),
                            status=HTTPStatus.BAD_GATEWAY,
                        )
                    return

                if path == "/auth/callback":
                    if not auth.oidc_enabled:
                        self._send_redirect("/login")
                        return
                    oidc_err = (params.get("error_description") or params.get("error") or [""])[0]
                    if oidc_err:
                        self._send_html(
                            auth.render_login_page(error=f"OIDC error: {oidc_err}"),
                            status=HTTPStatus.UNAUTHORIZED,
                        )
                        return
                    code = (params.get("code") or [""])[0]
                    state = (params.get("state") or [""])[0]
                    if not code or not state:
                        self._send_html(
                            auth.render_login_page(error="Missing OIDC code or state parameter."),
                            status=HTTPStatus.BAD_REQUEST,
                        )
                        return
                    redirect_uri = auth.resolve_redirect_uri(
                        self.headers.get("Host", ""), is_https=self._is_https()
                    )
                    try:
                        session, next_path = auth.complete_oidc_callback(code, state, redirect_uri)
                        token = auth.create_session_token(session.user, session.method)
                        cookie = auth.build_set_cookie_header(token, secure=self._is_https())
                        logger.info("Web UI OIDC login succeeded for '%s'", session.user)
                        self._send_redirect(next_path, set_cookie=cookie)
                    except PermissionError as exc:
                        logger.warning("Web UI OIDC login denied: %s", exc)
                        self._send_html(
                            auth.render_login_page(error=str(exc)),
                            status=HTTPStatus.FORBIDDEN,
                        )
                    except Exception as exc:
                        logger.warning("Web UI OIDC callback failed: %s", exc)
                        self._send_html(
                            auth.render_login_page(error=f"OIDC authentication failed: {exc}"),
                            status=HTTPStatus.UNAUTHORIZED,
                        )
                    return

                if path == "/logout":
                    clear_cookie = auth.build_clear_cookie_header(secure=self._is_https())
                    self._send_redirect("/login" if auth.enabled else "/", set_cookie=clear_cookie)
                    return

                # Protected main page
                if path == "/" or path == "/index.html":
                    if self._require_auth(is_api=False) is None:
                        return
                    self._send_html(_HTML_PAGE)
                    return

                # Protected API & media routes
                session = self._require_auth(is_api=True)
                if session is None:
                    return

                if path == "/api/auth/me":
                    self._send_json(
                        {
                            "auth_enabled": auth.enabled,
                            "user": session.user,
                            "method": session.method,
                        }
                    )
                    return

                if path == "/api/artists":
                    self._send_json(_list_all_artists(config))
                    return

                if path == "/api/now-playing":
                    info = jriver.get_now_playing()
                    if info:
                        self._send_json({"playing": True, **info})
                    else:
                        self._send_json({"playing": False})
                    return

                if path == "/api/blocklist":
                    db = StateDB(config.state_db)
                    try:
                        self._send_json(db.list_blocklist())
                    finally:
                        db.close()
                    return

                if path == "/api/settings":
                    self._send_json(get_settings_payload(config))
                    return

                if path == "/api/ollama/models":
                    effective = load_effective_config(config)
                    try:
                        found, models = OllamaCurator(effective).check_health()
                        self._send_json(
                            {
                                "ok": True,
                                "found": found,
                                "configured": effective.ollama_model,
                                "models": models,
                            }
                        )
                    except Exception as exc:
                        self._send_json(
                            {
                                "ok": False,
                                "found": False,
                                "configured": effective.ollama_model,
                                "models": [],
                                "error": str(exc),
                            }
                        )
                    return

                if path == "/api/jobs/status":
                    self._send_json(jobs.status())
                    return

                if path.startswith("/api/artists/") and path.endswith("/images"):
                    raw_artist = path[len("/api/artists/") : -len("/images")]
                    artist_name = unquote(raw_artist)
                    kind = (params.get("kind") or ["music"])[0]
                    if kind not in {"music", "movie", "tv"}:
                        kind = "music"
                    self._send_json(_list_artist_images(config, artist_name, media_kind=kind))
                    return

                if path.startswith("/media/"):
                    rel = unquote(path[len("/media/") :])
                    parts = Path(rel).parts
                    if len(parts) not in {2, 3} or any(p in {".", ".."} for p in parts):
                        self.send_error(HTTPStatus.NOT_FOUND)
                        return
                    target = (config.output_dir / Path(*parts)).resolve()
                    root = config.output_dir.resolve()
                    if root not in target.parents or not target.is_file():
                        self.send_error(HTTPStatus.NOT_FOUND)
                        return
                    ctype, _ = mimetypes.guess_type(str(target))
                    data = target.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", ctype or "application/octet-stream")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    self.wfile.write(data)
                    return

                self.send_error(HTTPStatus.NOT_FOUND)
            except Exception as exc:
                logger.exception("Web UI GET error for %s", path)
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/login":
                if not auth.local_enabled:
                    self._send_redirect("/login")
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length).decode("utf-8", errors="replace") if length else ""
                form = parse_qs(raw_body)
                username = (form.get("username") or [""])[0]
                password = (form.get("password") or [""])[0]
                next_path = sanitize_next_path((form.get("next") or ["/"])[0])
                session = auth.authenticate_local(username, password)
                if session is None:
                    logger.warning("Web UI failed local login attempt for username='%s'", username)
                    self._send_html(
                        auth.render_login_page(
                            error="Invalid username or password.",
                            next_path=next_path,
                        ),
                        status=HTTPStatus.UNAUTHORIZED,
                    )
                    return
                token = auth.create_session_token(session.user, session.method)
                cookie = auth.build_set_cookie_header(token, secure=self._is_https())
                logger.info("Web UI local login succeeded for '%s'", session.user)
                self._send_redirect(next_path, set_cookie=cookie)
                return

            if path == "/logout":
                clear_cookie = auth.build_clear_cookie_header(secure=self._is_https())
                self._send_redirect("/login" if auth.enabled else "/", set_cookie=clear_cookie)
                return

            if self._require_auth(is_api=True) is None:
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            except Exception:
                self._send_json({"ok": False, "error": "Invalid JSON body"}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/settings":
                try:
                    raw_values = body.get("values") if isinstance(body.get("values"), dict) else body
                    payload = save_settings_overrides(config, raw_values)
                    self._send_json({"ok": True, **payload})
                except ValueError as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                except Exception as exc:
                    logger.exception("Web UI POST /api/settings error")
                    self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            if path == "/api/settings/reset":
                try:
                    keys = body.get("keys")
                    if keys is not None and not isinstance(keys, list):
                        raise ValueError("keys must be a list")
                    payload = reset_settings_overrides(config, keys)
                    self._send_json({"ok": True, **payload})
                except ValueError as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                except Exception as exc:
                    logger.exception("Web UI POST /api/settings/reset error")
                    self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            if path == "/api/merges":
                try:
                    target_name = str(body.get("target_name") or "").strip()
                    target_kind = str(body.get("target_kind") or "music").strip().lower()
                    raw_sources = body.get("sources")
                    if not target_name or target_kind not in {"music", "movie", "tv"}:
                        self._send_json(
                            {"ok": False, "error": "target_name and valid target_kind are required"},
                            status=HTTPStatus.BAD_REQUEST,
                        )
                        return
                    if not isinstance(raw_sources, list):
                        self._send_json(
                            {"ok": False, "error": "sources must be a list"},
                            status=HTTPStatus.BAD_REQUEST,
                        )
                        return
                    pairs: list[tuple[str, str]] = []
                    for s in raw_sources:
                        if isinstance(s, dict):
                            pairs.append(
                                (str(s.get("media_kind") or "music"), str(s.get("name") or ""))
                            )
                    db = StateDB(config.state_db)
                    try:
                        saved_merges = db.set_merge_sources(target_kind, target_name, pairs)
                    finally:
                        db.close()

                    effective = load_effective_config(config)
                    pipeline = CurationPipeline(effective)
                    try:
                        sync_info = pipeline.sync_single_item_rich_data(
                            target_name, media_kind=target_kind
                        )
                    finally:
                        pipeline.close()
                    self._send_json({"ok": True, "merges": saved_merges, **sync_info})
                except Exception as exc:
                    logger.exception("Web UI POST /api/merges error")
                    self._send_json(
                        {"ok": False, "error": str(exc)},
                        status=HTTPStatus.INTERNAL_SERVER_ERROR,
                    )
                return

            if path == "/api/jobs/run":
                action = str(body.get("action") or "run").strip().lower()
                media = str(body.get("media") or "all").strip().lower()
                if media not in {"all", "music", "video", "movies", "tv", "music-videos"}:
                    self._send_json({"ok": False, "error": "Invalid media option"}, status=HTTPStatus.BAD_REQUEST)
                    return

                if action == "run":
                    started, snap = jobs.trigger_run(
                        media=media,
                        missing_only=bool(body.get("missing_only", False)),
                        force=bool(body.get("force", False)),
                    )
                elif action == "sync_rich_data":
                    started, snap = jobs.trigger_sync_rich_data(media=media)
                elif action == "recurate":
                    artist = str(body.get("artist") or "").strip()
                    media_kind = str(body.get("media_kind") or "music").strip().lower()
                    if media_kind not in {"music", "movie", "tv"}:
                        media_kind = "music"
                    if not artist:
                        self._send_json(
                            {"ok": False, "error": "artist is required for recurate"},
                            status=HTTPStatus.BAD_REQUEST,
                        )
                        return
                    started, snap = jobs.trigger_recurate_item(
                        artist,
                        media_kind=media_kind,
                        force=bool(body.get("force", True)),
                        reset=bool(body.get("reset", False)),
                    )
                else:
                    self._send_json({"ok": False, "error": f"Unknown action: {action}"}, status=HTTPStatus.BAD_REQUEST)
                    return

                if not started:
                    self._send_json(
                        {"ok": False, "error": "Another job is already running.", "job": snap},
                        status=HTTPStatus.CONFLICT,
                    )
                    return
                self._send_json({"ok": True, "job": snap}, status=HTTPStatus.ACCEPTED)
                return

            if path != "/api/reject":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                artist = str(body.get("artist") or "").strip()
                filename = str(body.get("filename") or "").strip()
                reason = str(body.get("reason") or "user_rejected").strip()
                media_kind = str(body.get("media_kind") or "music").strip().lower()
                if media_kind not in {"music", "movie", "tv"}:
                    media_kind = "music"
                if not artist or not filename:
                    self._send_json(
                        {"ok": False, "error": "artist and filename are required"},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return
                res = reject_artist_image(
                    load_effective_config(config), artist, filename, reason=reason, media_kind=media_kind
                )
                self._send_json(res)
            except FileNotFoundError as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                logger.exception("Web UI POST /api/reject error")
                self._send_json(
                    {"ok": False, "error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR
                )

        def do_DELETE(self) -> None:  # noqa: N802
            if self._require_auth(is_api=True) is None:
                return
            path = urlparse(self.path).path
            if not path.startswith("/api/blocklist/"):
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            raw_id = path[len("/api/blocklist/") :]
            if not raw_id.isdigit():
                self._send_json({"ok": False, "error": "Invalid id"}, status=HTTPStatus.BAD_REQUEST)
                return
            db = StateDB(config.state_db)
            try:
                removed = db.remove_from_blocklist(int(raw_id))
            finally:
                db.close()
            self._send_json({"ok": removed})

    return ReviewHandler


def start_web_ui_background(
    config: Config, *, job_manager: JobManager | None = None
) -> ThreadingHTTPServer:
    """Start the Web Review UI server in a background daemon thread."""
    auth = AuthManager(config)
    jobs = job_manager if job_manager is not None else JobManager(config)
    server = ThreadingHTTPServer(
        (config.web_ui_host, config.web_ui_port), _make_handler(config, auth, jobs)
    )
    thread = threading.Thread(target=server.serve_forever, name="web-ui", daemon=True)
    thread.start()
    logger.info(
        "Web Review UI listening on http://%s:%d (auth=%s)",
        config.web_ui_host,
        config.web_ui_port,
        auth.describe_mode(),
    )
    return server

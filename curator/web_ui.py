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
from urllib.parse import parse_qs, unquote, urlencode, urlparse

from PIL import Image, ImageDraw

from .config import Config
from .db import StateDB
from .image_ops import (
    build_artist_rich_data_zip,
    compute_file_phash,
    list_artist_image_files,
    sanitize_folder_name,
)
from .jriver import JRiverClient
from .web_auth import AuthManager, SessionInfo, sanitize_next_path

logger = logging.getLogger(__name__)


def _resolve_media_dir(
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
    finally:
        db.close()

    zip_path = item_dir / zip_name
    zip_updated = False
    if zip_path.exists() or config.enable_rich_data_sync:
        _, zip_updated = build_artist_rich_data_zip(
            item_dir, zip_name, allow_empty=zip_path.exists()
        )

    logger.info(
        "[%s] User rejected & blocklisted %s (id=%d, phash=%s, remaining=%d, zip_updated=%s)",
        db_key,
        filename,
        block_id,
        phash,
        remaining_count,
        zip_updated,
    )
    return {
        "ok": True,
        "artist": artist_name,
        "media_kind": media_kind,
        "filename": filename,
        "blocklist_id": block_id,
        "remaining": remaining_count,
        "zip_updated": zip_updated,
    }


def _list_all_artists(config: Config) -> list[dict]:
    db = StateDB(config.state_db)
    try:
        db_records = db.list_artists()
        video_records = db.list_video_items()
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

    return sorted(items.values(), key=lambda item: (item["media_kind"], item["name"].lower()))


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
    finally:
        db.close()

    images: list[dict] = []
    for path in files:
        meta = cand_map.get(path.name, {})
        images.append(
            {
                "filename": path.name,
                "url": f"/media/{folder_rel}/{path.name}",
                "source": meta.get("source") or _infer_source_from_name(path.name),
                "width": meta.get("width"),
                "height": meta.get("height"),
                "ai_score": meta.get("ai_score"),
                "reason": meta.get("reason") or "",
                "size_kb": round(path.stat().st_size / 1024),
            }
        )

    return {
        "artist": artist_name,
        "media_kind": media_kind,
        "folder": folder_rel,
        "count": len(images),
        "has_zip": (item_dir / zip_name).is_file(),
        "images": images,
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
    <button id="blocklistTabBtn">Blocklist</button>
    <button id="refreshBtn">↻ Refresh</button>
    <span id="userBadge" class="sub" style="display:none"></span>
    <a id="logoutBtn" href="/logout" style="display:none;text-decoration:none"><button type="button">Sign out</button></a>
  </div>
</header>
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
  renderSidebar();
}

function renderSidebar() {
  const hasVideo = allArtists.some(a => a.media_kind !== "music");
  document.getElementById("kindRow").style.display = hasVideo ? "flex" : "none";
  const q = document.getElementById("searchBox").value.trim().toLowerCase();
  const ul = document.getElementById("artistList");
  const filtered = allArtists.filter(a => {
    if ((a.media_kind || "music") !== activeKind) return false;
    if (q && !a.name.toLowerCase().includes(q)) return false;
    if (activeFilter === "sparse") return a.count > 0 && a.count < 5;
    if (activeFilter === "zero") return a.count === 0;
    return true;
  });
  ul.innerHTML = filtered.map(a => `
    <li class="${a.name === selectedArtist && (a.media_kind || "music") === selectedKind ? "selected" : ""}" data-artist="${esc(a.name)}" data-kind="${esc(a.media_kind || "music")}">
      <span>${esc(a.name)}</span>
      <span class="badge ${a.count === 0 ? "zero" : ""}">${a.count}</span>
    </li>
  `).join("");
  ul.querySelectorAll("li").forEach(li => {
    li.onclick = () => selectArtist(li.dataset.artist, li.dataset.kind);
  });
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
  if (!data.images.length) {
    pane.innerHTML = `
      <div class="main-head"><h2>${esc(data.artist)}</h2><span class="sub">0 images saved</span></div>
      <div class="sub">No images on disk for this artist yet.</div>`;
    return;
  }
  pane.innerHTML = `
    <div class="main-head">
      <h2>${esc(data.artist)}</h2>
      <span class="sub">${data.count} image(s) ${data.has_zip ? "• Rich Data zip ready" : ""}</span>
    </div>
    <div class="grid">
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
              <button class="danger reject-btn" data-card="card-${idx}" data-kind="${esc(data.media_kind || "music")}" data-artist="${esc(data.artist)}" data-filename="${esc(img.filename)}">Reject &amp; Block</button>
            </div>
          </div>
        </div>
      `).join("")}
    </div>`;
  pane.querySelectorAll(".thumb-wrap").forEach(el => {
    el.onclick = () => openLightbox(el.dataset.url);
  });
  pane.querySelectorAll(".reject-btn").forEach(btn => {
    btn.onclick = () => rejectImage(btn.dataset.artist, btn.dataset.filename, btn.dataset.card, btn.dataset.kind);
  });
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
document.getElementById("blocklistTabBtn").onclick = showBlocklist;
document.getElementById("refreshBtn").onclick = () => {
  loadArtists().then(() => { if (selectedArtist) selectArtist(selectedArtist, selectedKind); });
};

loadAuthInfo();
loadArtists();
</script>
</body>
</html>
"""


def _make_handler(config: Config, auth: AuthManager):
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

            if path != "/api/reject":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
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
                    config, artist, filename, reason=reason, media_kind=media_kind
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


def start_web_ui_background(config: Config) -> ThreadingHTTPServer:
    """Start the Web Review UI server in a background daemon thread."""
    auth = AuthManager(config)
    server = ThreadingHTTPServer(
        (config.web_ui_host, config.web_ui_port), _make_handler(config, auth)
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

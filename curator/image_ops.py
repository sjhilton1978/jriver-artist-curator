"""Image download, technical filtering, perceptual deduplication, and metadata tagging."""

from __future__ import annotations

import base64
import io
import logging
import re
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path

import imagehash
import requests
from PIL import Image, ImageOps

from .config import Config

logger = logging.getLogger(__name__)

_INVALID_PATH_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_MULTI_SPACE = re.compile(r"\s+")
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass
class InspectedImage:
    image: Image.Image
    width: int
    height: int
    phash: str


def sanitize_folder_name(artist_name: str) -> str:
    """Create a filesystem- and SMB-safe folder name for TrueNAS/Linux/Windows."""
    cleaned = _INVALID_PATH_CHARS.sub("_", artist_name).strip()
    cleaned = _MULTI_SPACE.sub(" ", cleaned).rstrip(". ")
    return cleaned or "Unknown Artist"


def download_image_bytes(url: str, session: requests.Session, config: Config) -> bytes:
    """Download image bytes with a hard size cap to protect memory."""
    max_bytes = config.max_download_mb * 1024 * 1024
    with session.get(url, stream=True, timeout=config.request_timeout_seconds) as resp:
        resp.raise_for_status()
        content_len = resp.headers.get("Content-Length")
        if content_len and content_len.isdigit() and int(content_len) > max_bytes:
            raise ValueError(f"Image exceeds max download limit ({int(content_len)} bytes)")
        chunks: list[bytes] = []
        total = 0
        for chunk in resp.iter_content(chunk_size=65536):
            if not chunk:
                continue
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"Image stream exceeded max download limit ({max_bytes} bytes)")
            chunks.append(chunk)
        return b"".join(chunks)


def inspect_image(
    raw_bytes: bytes, config: Config, *, relaxed: bool = False
) -> tuple[InspectedImage | None, str]:
    """Decode and validate dimensions/aspect ratio. Returns (InspectedImage, rejection_reason)."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            img = ImageOps.exif_transpose(opened)
            img = img.convert("RGB")
    except Exception as exc:
        return None, f"unreadable image: {exc}"

    min_w = config.fallback_min_width if relaxed else config.min_width
    min_h = config.fallback_min_height if relaxed else config.min_height
    min_ar = config.fallback_min_aspect_ratio if relaxed else config.min_aspect_ratio

    width, height = img.size
    if width < min_w or height < min_h:
        return None, f"below min resolution ({width}x{height} < {min_w}x{min_h})"

    aspect = width / height if height else 0.0
    if aspect < min_ar:
        return None, f"too narrow/portrait (aspect {aspect:.2f} < {min_ar:.2f})"
    if aspect > config.max_aspect_ratio:
        return None, f"too wide/banner (aspect {aspect:.2f} > {config.max_aspect_ratio:.2f})"

    phash_str = str(imagehash.phash(img))
    return InspectedImage(image=img, width=width, height=height, phash=phash_str), ""


def is_duplicate_phash(
    candidate_phash: str, existing_phashes: list[str], max_distance: int
) -> bool:
    cand_hash = imagehash.hex_to_hash(candidate_phash)
    for existing in existing_phashes:
        try:
            if cand_hash - imagehash.hex_to_hash(existing) <= max_distance:
                return True
        except Exception:
            continue
    return False


def list_artist_image_files(artist_dir: Path) -> list[Path]:
    """Return sorted image file paths in artist_dir without decoding them."""
    if not artist_dir.exists() or not artist_dir.is_dir():
        return []
    return sorted(
        p for p in artist_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    )


def scan_existing_artist_images(artist_dir: Path) -> tuple[list[Path], list[str]]:
    """Return existing image paths and their perceptual hashes in artist_dir."""
    files = list_artist_image_files(artist_dir)
    if not files:
        return [], []
    phashes: list[str] = []
    for path in files:
        try:
            with Image.open(path) as img:
                phashes.append(str(imagehash.phash(img.convert("RGB"))))
        except Exception as exc:
            logger.debug("Could not hash existing image %s: %s", path, exc)
    return files, phashes


def make_vlm_preview_base64(img: Image.Image, max_dim: int = 1024) -> str:
    """Create a compact JPEG base64 preview for fast, low-VRAM Ollama vision inference."""
    preview = img.copy()
    preview.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    preview.save(buf, format="JPEG", quality=82, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def next_image_path(artist_dir: Path, source: str) -> Path:
    """Pick the next sequential filename (01_<source>.jpg, 02_<source>.jpg, ...)."""
    artist_dir.mkdir(parents=True, exist_ok=True)
    safe_src = re.sub(r"[^a-z0-9]+", "", source.lower()) or "img"
    existing_nums: list[int] = []
    for p in artist_dir.iterdir():
        if p.is_file():
            m = re.match(r"^(\d+)", p.name)
            if m:
                existing_nums.append(int(m.group(1)))
    next_idx = (max(existing_nums) + 1) if existing_nums else 1
    return artist_dir / f"{next_idx:02d}_{safe_src}.jpg"


def embed_artist_metadata(jpeg_path: Path, artist_name: str, source: str) -> None:
    """Embed EXIF Artist, IPTC By-line/Keywords, and XMP dc:creator via exiftool."""
    exiftool = shutil.which("exiftool")
    if not exiftool:
        logger.debug("exiftool not found; skipping EXIF/IPTC/XMP tagging for %s", jpeg_path)
        return
    cmd = [
        exiftool,
        "-overwrite_original",
        "-q",
        "-charset",
        "utf8",
        f"-EXIF:Artist={artist_name}",
        f"-IPTC:By-line={artist_name}",
        f"-IPTC:Keywords={artist_name}",
        f"-XMP-dc:Creator={artist_name}",
        f"-XMP-dc:Subject={artist_name}",
        f"-XMP-dc:Source={source}",
        str(jpeg_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        logger.warning("exiftool tagging failed for %s: %s", jpeg_path, res.stderr.strip())


def save_curated_jpeg(
    img: Image.Image, dest_path: Path, artist_name: str, source: str, config: Config
) -> tuple[int, int]:
    """Normalize resolution (cap at max_output_width), save JPEG, and embed artist tags."""
    out_img = img
    if out_img.width > config.max_output_width:
        scale = config.max_output_width / out_img.width
        new_size = (config.max_output_width, max(1, round(out_img.height * scale)))
        out_img = out_img.resize(new_size, Image.Resampling.LANCZOS)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".tmp.jpg")
    out_img.save(
        tmp_path,
        format="JPEG",
        quality=config.jpeg_quality,
        optimize=True,
        progressive=True,
    )
    if config.embed_metadata_tags:
        embed_artist_metadata(tmp_path, artist_name=artist_name, source=source)
    tmp_path.replace(dest_path)
    return out_img.size


def build_artist_rich_data_zip(
    artist_dir: Path,
    zip_name: str,
    *,
    allow_empty: bool = False,
    extra_sources: list[tuple[str, Path]] | None = None,
) -> tuple[Path | None, bool]:
    """Create or update an uncompressed (ZIP_STORED) archive of images in artist_dir
    plus any optional merged source directories.

    Returns (zip_path_or_none, was_updated). Skips rewriting if existing zip already matches
    the exact set of archive filenames and byte sizes on disk.
    """
    entries: list[tuple[str, Path]] = []
    if artist_dir.exists() and artist_dir.is_dir():
        for p in list_artist_image_files(artist_dir):
            entries.append((p.name, p))

    used_names = {arc for arc, _ in entries}
    for label, src_dir in extra_sources or []:
        if not src_dir.exists() or not src_dir.is_dir():
            continue
        slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")[:36] or "src"
        for p in list_artist_image_files(src_dir):
            arc = f"merged_{slug}_{p.name}"
            if arc in used_names:
                idx = 2
                stem, suf = Path(arc).stem, Path(arc).suffix
                while f"{stem}_{idx}{suf}" in used_names:
                    idx += 1
                arc = f"{stem}_{idx}{suf}"
            used_names.add(arc)
            entries.append((arc, p))

    if not entries and not allow_empty:
        return None, False

    artist_dir.mkdir(parents=True, exist_ok=True)
    zip_path = artist_dir / zip_name
    desired_manifest = [(arc, p.stat().st_size) for arc, p in entries]

    if zip_path.exists():
        try:
            with zipfile.ZipFile(zip_path, "r") as existing:
                current_manifest = sorted(
                    (info.filename, info.file_size) for info in existing.infolist()
                )
            if current_manifest == sorted(desired_manifest):
                return zip_path, False
        except zipfile.BadZipFile:
            logger.warning("Existing zip %s is corrupt; rebuilding.", zip_path)

    tmp_zip = artist_dir / f".{zip_name}.tmp"
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for arc, img_path in entries:
            zf.write(img_path, arcname=arc)
    tmp_zip.replace(zip_path)
    return zip_path, True


def compute_file_phash(image_path: Path) -> str | None:
    """Compute perceptual hash for a single image file on disk."""
    try:
        with Image.open(image_path) as img:
            return str(imagehash.phash(img.convert("RGB")))
    except Exception as exc:
        logger.debug("Could not hash %s: %s", image_path, exc)
        return None


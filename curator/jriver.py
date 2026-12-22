"""JRiver MCWS API client and filesystem artist discovery."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import requests

from .config import Config

logger = logging.getLogger(__name__)


@dataclass
class RichDataSyncResult:
    artist_name: str
    zip_key: str | None = None
    tracks_total: int = 0
    tracks_updated: int = 0
    tracks_already_linked: int = 0
    tracks_skipped_existing: int = 0


def _escape_mcws_value(value: str) -> str:
    """Escape double quotes for JRiver search expression literals."""
    return value.replace('"', '""')


def join_jriver_path(base_path: str, *parts: str) -> str:
    """Join JRiver server paths using '\\' for Windows/UNC base paths and '/' for POSIX."""
    is_windows = "\\" in base_path or (len(base_path) >= 2 and base_path[1] == ":")
    sep = "\\" if is_windows else "/"
    cleaned = [base_path.rstrip("/\\")] + [p.strip("/\\") for p in parts if p]
    return sep.join(cleaned)


def _normalize_jriver_path(path: str) -> str:
    """Normalize slash direction (and case on Windows paths) for filename comparison."""
    is_windows = "\\" in path or (len(path) >= 2 and path[1] == ":")
    norm = path.replace("\\", "/")
    return norm.lower() if is_windows else norm


def parse_mcws_mpl_items(xml_text: str) -> list[dict[str, str]]:
    """Parse JRiver `<MPL><Item><Field Name="...">...</Field></Item></MPL>` responses."""
    root = ET.fromstring(xml_text)
    if root.tag == "Response":
        status = root.attrib.get("Status", "")
        if status and status != "OK":
            info = root.attrib.get("Information", "")
            raise RuntimeError(f"JRiver MCWS error ({status}): {info}")
    items: list[dict[str, str]] = []
    for item in root.findall("Item"):
        fields: dict[str, str] = {}
        for field_el in item.findall("Field"):
            name = field_el.attrib.get("Name")
            if name is not None:
                fields[name] = (field_el.text or "").strip()
        if fields:
            items.append(fields)
    return items


def parse_mcws_values_xml(xml_text: str) -> list[str]:
    """Parse MCWS Library/Values XML (supports both <Item>val</Item> and <Item><Field>val</Field></Item>)."""
    root = ET.fromstring(xml_text)
    status = root.attrib.get("Status", "")
    if status and status != "OK":
        raise RuntimeError(f"JRiver MCWS returned non-OK status: {status!r}")
    values: list[str] = []
    for item in root.findall("Item"):
        if item.text and item.text.strip():
            values.append(item.text.strip())
            continue
        for field in item.findall("Field"):
            if field.text and field.text.strip():
                values.append(field.text.strip())
                break
    return values


class JRiverClient:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.session = requests.Session()
        if config.jriver_username:
            self.session.auth = (config.jriver_username, config.jriver_password)

    def ping(self) -> dict[str, str]:
        url = f"{self.config.jriver_url}/MCWS/v1/Alive"
        resp = self.session.get(url, timeout=self.config.request_timeout_seconds)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        info: dict[str, str] = {"Status": root.attrib.get("Status", "UNKNOWN")}
        for item in root.findall("Item"):
            name = item.attrib.get("Name")
            if name and item.text is not None:
                info[name] = item.text.strip()
        return info

    def fetch_artists(self) -> list[str]:
        url = f"{self.config.jriver_url}/MCWS/v1/Library/Values"
        params = {"Field": self.config.jriver_artist_field}
        if self.config.jriver_filter:
            params["Files"] = self.config.jriver_filter
        logger.info(
            "Querying JRiver MCWS %s for field '%s'...",
            self.config.jriver_url,
            self.config.jriver_artist_field,
        )
        resp = self.session.get(url, params=params, timeout=self.config.request_timeout_seconds)
        resp.raise_for_status()
        artists = parse_mcws_values_xml(resp.text)
        if not artists:
            logger.warning(
                "JRiver MCWS returned 0 artists. Raw response snippet: %s",
                resp.text[:500].replace("\n", " "),
            )
        else:
            logger.info("JRiver MCWS returned %d raw artist values.", len(artists))
        return artists

    def trigger_import(self, path: str, *, block: bool = False) -> bool:
        if not path:
            return False
        url = f"{self.config.jriver_url}/MCWS/v1/Library/Import"
        params = {"Path": path, "Block": "1" if block else "0"}
        try:
            resp = self.session.get(url, params=params, timeout=max(60, self.config.request_timeout_seconds))
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
            ok = root.attrib.get("Status") == "OK"
            if ok:
                logger.info("Triggered JRiver library import for path: %s", path)
            else:
                logger.warning(
                    "JRiver import returned status=%s info=%s",
                    root.attrib.get("Status"),
                    root.attrib.get("Information", ""),
                )
            return ok
        except Exception as exc:
            logger.warning("Failed to trigger JRiver import for %s: %s", path, exc)
            return False

    def find_file_key_by_filename(self, jriver_path: str) -> str | None:
        url = f"{self.config.jriver_url}/MCWS/v1/Files/Search"
        escaped = _escape_mcws_value(jriver_path)
        params = {
            "Query": f'[Filename]="{escaped}"',
            "Fields": "Key,Filename",
        }
        resp = self.session.get(url, params=params, timeout=self.config.request_timeout_seconds)
        resp.raise_for_status()
        expected = _normalize_jriver_path(jriver_path)
        for item in parse_mcws_mpl_items(resp.text):
            if _normalize_jriver_path(item.get("Filename", "")) == expected and item.get("Key"):
                return item["Key"]
        return None

    def ensure_rich_data_zip_imported(self, jriver_zip_path: str) -> str | None:
        """Ensure the Rich Data .zip is imported into JRiver and return its integer Key."""
        key = self.find_file_key_by_filename(jriver_zip_path)
        if key:
            return key
        if not self.trigger_import(jriver_zip_path, block=True):
            return None
        return self.find_file_key_by_filename(jriver_zip_path)

    def find_artist_audio_tracks(self, artist_name: str) -> list[dict[str, str]]:
        """Return audio tracks matching artist_name with Key, Name, and Rich Data."""
        url = f"{self.config.jriver_url}/MCWS/v1/Files/Search"
        escaped = _escape_mcws_value(artist_name)
        query = f'[{self.config.jriver_artist_field}]="{escaped}"'
        if self.config.jriver_filter:
            query = f"{query} {self.config.jriver_filter}"
        params = {
            "Query": query,
            "Fields": "Key,Name,Rich Data",
        }
        resp = self.session.get(url, params=params, timeout=self.config.request_timeout_seconds)
        resp.raise_for_status()
        return parse_mcws_mpl_items(resp.text)

    def set_file_info(self, file_key: str, field_name: str, value: str) -> None:
        url = f"{self.config.jriver_url}/MCWS/v1/File/SetInfo"
        params = {
            "File": file_key,
            "Field": field_name,
            "Value": value,
        }
        resp = self.session.get(url, params=params, timeout=self.config.request_timeout_seconds)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        status = root.attrib.get("Status", "")
        if status != "OK":
            info = root.attrib.get("Information", "")
            raise RuntimeError(
                f"JRiver MCWS File/SetInfo failed for Key={file_key} ({status}): {info}"
            )

    def sync_artist_rich_data(
        self,
        artist_name: str,
        jriver_zip_path: str,
        *,
        overwrite_existing: bool = False,
        dry_run: bool = False,
    ) -> RichDataSyncResult:
        """Import jriver_zip_path if needed and link its Key to all audio tracks by artist_name."""
        result = RichDataSyncResult(artist_name=artist_name)
        if dry_run:
            zip_key = self.find_file_key_by_filename(jriver_zip_path)
        else:
            zip_key = self.ensure_rich_data_zip_imported(jriver_zip_path)
            if not zip_key:
                raise RuntimeError(
                    f"Could not import or locate Rich Data zip in JRiver: {jriver_zip_path}"
                )
        result.zip_key = zip_key

        tracks = self.find_artist_audio_tracks(artist_name)
        result.tracks_total = len(tracks)

        for track in tracks:
            track_key = track.get("Key", "")
            if not track_key:
                continue
            current_rd = track.get("Rich Data", "").strip()
            if zip_key and current_rd == zip_key:
                result.tracks_already_linked += 1
                continue
            if current_rd and not overwrite_existing:
                result.tracks_skipped_existing += 1
                continue

            if not dry_run and zip_key:
                self.set_file_info(track_key, "Rich Data", zip_key)
            result.tracks_updated += 1

        return result

    def get_now_playing(self) -> dict[str, str] | None:
        """Query MCWS Playback/Info (checking JRIVER_PLAYBACK_URL) for the currently playing artist."""
        base = self.config.jriver_playback_url or self.config.jriver_url
        try:
            resp = self.session.get(
                f"{base}/MCWS/v1/Playback/Info",
                timeout=min(5, self.config.request_timeout_seconds),
            )
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
            if root.attrib.get("Status") != "OK":
                return None
            info: dict[str, str] = {}
            for item in root.findall("Item"):
                name = item.attrib.get("Name")
                if name and item.text is not None:
                    info[name] = item.text.strip()
        except Exception as exc:
            logger.debug("JRiver Playback/Info unavailable at %s: %s", base, exc)
            return None

        state = info.get("Status", "")
        artist = info.get("Artist", "")
        album_artist = info.get("Album Artist", "")
        name = info.get("Name", "")
        file_key = info.get("FileKey", "")

        # Fetch Album Artist from server if Playback/Info only included track Artist
        if file_key and file_key != "-1" and not album_artist:
            try:
                g_resp = self.session.get(
                    f"{self.config.jriver_url}/MCWS/v1/File/GetInfo",
                    params={"File": file_key, "Fields": "Album Artist,Artist,Name"},
                    timeout=min(5, self.config.request_timeout_seconds),
                )
                if g_resp.status_code == 200:
                    items = parse_mcws_mpl_items(g_resp.text)
                    if items:
                        album_artist = items[0].get("Album Artist", "") or album_artist
                        artist = items[0].get("Artist", "") or artist
                        name = items[0].get("Name", "") or name
            except Exception:
                pass

        chosen_artist = album_artist or artist
        if not chosen_artist:
            return None
        return {
            "status": state,
            "artist": chosen_artist,
            "track": name,
            "file_key": file_key,
        }


def scan_music_folder(music_dir: Path) -> list[str]:
    """Treat top-level subdirectories of MUSIC_DIR as artist names."""
    if not music_dir.exists() or not music_dir.is_dir():
        raise FileNotFoundError(f"MUSIC_DIR does not exist or is not a directory: {music_dir}")
    artists = [
        entry.name.strip()
        for entry in sorted(music_dir.iterdir(), key=lambda p: p.name.lower())
        if entry.is_dir() and not entry.name.startswith(".")
    ]
    logger.info("Music folder scan found %d top-level artist folders.", len(artists))
    return artists


def discover_artists(config: Config) -> list[str]:
    """Return deduplicated, filtered list of artists from JRiver MCWS and/or MUSIC_DIR."""
    raw: list[str] = []
    source = config.artist_source

    if source in {"jriver", "both"}:
        client = JRiverClient(config)
        raw.extend(client.fetch_artists())

    if source in {"folder", "both"}:
        if config.music_dir is None:
            raise ValueError("ARTIST_SOURCE requires MUSIC_DIR to be set.")
        raw.extend(scan_music_folder(config.music_dir))

    if source not in {"jriver", "folder", "both"}:
        raise ValueError(f"Unsupported ARTIST_SOURCE: {source!r} (expected jriver, folder, or both)")

    ignored = {name.lower() for name in config.ignore_artists}
    seen: set[str] = set()
    cleaned: list[str] = []

    for artist in raw:
        # Handle semicolon-delimited multi-artist tags cleanly
        for part in artist.split(";"):
            name = part.strip()
            key = name.lower()
            if not name or key in ignored or key in seen:
                continue
            seen.add(key)
            cleaned.append(name)

    cleaned.sort(key=str.lower)
    return cleaned

"""Artist identity resolution (MusicBrainz) and high-res image candidate fetchers."""

from __future__ import annotations

import html
import logging
import re
import time
from dataclasses import dataclass
from urllib.parse import urlparse

import requests

from .config import Config

logger = logging.getLogger(__name__)


@dataclass
class ImageCandidate:
    url: str
    source: str
    priority: int  # Higher is preferred when scores tie
    width_hint: int | None = None
    height_hint: int | None = None
    is_fallback: bool = False


@dataclass
class ArtistIdentity:
    name: str
    mbid: str | None = None
    wikidata_id: str | None = None
    discogs_id: str | None = None
    bandcamp_url: str | None = None
    commons_category: str | None = None
    direct_commons_urls: list[str] | None = None
    mb_failed: bool = False


class _RateLimiter:
    def __init__(self, min_interval_seconds: float) -> None:
        self.min_interval = min_interval_seconds
        self._last_call = 0.0

    def wait(self) -> None:
        elapsed = time.monotonic() - self._last_call
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_call = time.monotonic()


class MusicBrainzClient:
    BASE_URL = "https://musicbrainz.org/ws/2"

    def __init__(self, config: Config, session: requests.Session) -> None:
        self.config = config
        self.session = session
        # MusicBrainz enforces <= 1 req/sec with burst throttling; 1.5s avoids 503s
        self._limiter = _RateLimiter(1.5)

    def _get_json(self, path: str, params: dict[str, str]) -> dict:
        headers = {"User-Agent": self.config.musicbrainz_user_agent, "Accept": "application/json"}
        last_exc: Exception | None = None
        for attempt in range(4):
            self._limiter.wait()
            try:
                resp = self.session.get(
                    f"{self.BASE_URL}{path}",
                    params=params,
                    headers=headers,
                    timeout=self.config.request_timeout_seconds,
                )
                if resp.status_code in {429, 503}:
                    retry_after = resp.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else 3.0 * (2 ** attempt)
                    logger.info(
                        "MusicBrainz rate-limited (%d); backing off %.1fs (attempt %d/4)...",
                        resp.status_code,
                        delay,
                        attempt + 1,
                    )
                    time.sleep(delay)
                    last_exc = requests.HTTPError(f"{resp.status_code} rate limited", response=resp)
                    continue
                resp.raise_for_status()
                return resp.json()
            except requests.RequestException as exc:
                last_exc = exc
                if attempt < 3:
                    time.sleep(2.0 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    def resolve_artist(self, artist_name: str, known_mbid: str | None = None) -> ArtistIdentity:
        mbid = known_mbid
        if not mbid:
            try:
                escaped = artist_name.replace('"', '\\"')
                data = self._get_json(
                    "/artist/",
                    {"query": f'artist:"{escaped}"', "fmt": "json", "limit": "5"},
                )
                artists = data.get("artists", [])
                mbid = self._pick_best_mbid(artist_name, artists)
            except Exception as exc:
                logger.warning("MusicBrainz search failed for '%s': %s", artist_name, exc)
                return ArtistIdentity(name=artist_name, mb_failed=True)

        if not mbid:
            return ArtistIdentity(name=artist_name)

        identity = ArtistIdentity(name=artist_name, mbid=mbid, direct_commons_urls=[])

        if (
            self.config.enable_wikimedia
            or self.config.discogs_token
            or self.config.enable_bandcamp
        ):
            try:
                rel_data = self._get_json(f"/artist/{mbid}", {"inc": "url-rels", "fmt": "json"})
                for rel in rel_data.get("relations", []):
                    rel_type = (rel.get("type") or "").lower()
                    res = (rel.get("url") or {}).get("resource") or ""
                    if rel_type == "wikidata":
                        m = re.search(r"/(Q\d+)$", res)
                        if m:
                            identity.wikidata_id = m.group(1)
                    elif rel_type == "discogs" and not identity.discogs_id:
                        m = re.search(r"/artist/(\d+)", res)
                        if m:
                            identity.discogs_id = m.group(1)
                    elif (
                        (rel_type == "bandcamp" or "bandcamp.com" in res.lower())
                        and not identity.bandcamp_url
                    ):
                        parsed = urlparse(res)
                        if parsed.scheme in {"http", "https"} and parsed.netloc.endswith("bandcamp.com"):
                            identity.bandcamp_url = f"{parsed.scheme}://{parsed.netloc}"
                    elif rel_type == "image" and "commons.wikimedia.org" in res:
                        identity.direct_commons_urls.append(res)
            except Exception as exc:
                logger.debug("MusicBrainz url-rels lookup failed for %s (%s): %s", artist_name, mbid, exc)

        return identity

    @staticmethod
    def _pick_best_mbid(artist_name: str, artists: list[dict]) -> str | None:
        if not artists:
            return None
        target = artist_name.strip().lower()
        for item in artists:
            if (item.get("name") or "").strip().lower() == target and int(item.get("score", 0)) >= 85:
                return item.get("id")
        top = artists[0]
        if int(top.get("score", 0)) >= 92:
            return top.get("id")
        return None


class FanartClient:
    BASE_URL = "https://webservice.fanart.tv/v3/music"

    def __init__(self, config: Config, session: requests.Session) -> None:
        self.config = config
        self.session = session

    def fetch(self, mbid: str | None) -> list[ImageCandidate]:
        if not mbid or not self.config.fanart_api_key:
            return []
        params = {"api_key": self.config.fanart_api_key}
        if self.config.fanart_client_key:
            params["client_key"] = self.config.fanart_client_key
        try:
            resp = self.session.get(
                f"{self.BASE_URL}/{mbid}",
                params=params,
                timeout=self.config.request_timeout_seconds,
            )
            if resp.status_code == 404:
                return []
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.warning("Fanart.tv lookup failed for MBID %s: %s", mbid, exc)
            return []

        backgrounds = data.get("artistbackground", [])
        # Sort by community likes descending
        backgrounds.sort(key=lambda item: int(item.get("likes", 0) or 0), reverse=True)
        candidates: list[ImageCandidate] = []
        for item in backgrounds:
            url = item.get("url")
            if url:
                candidates.append(
                    ImageCandidate(
                        url=url,
                        source="fanart.tv",
                        priority=100,
                        width_hint=1920,
                        height_hint=1080,
                    )
                )
        return candidates


class TheAudioDBClient:
    BASE_URL = "https://www.theaudiodb.com/api/v1/json"

    def __init__(self, config: Config, session: requests.Session) -> None:
        self.config = config
        self.session = session
        self._limiter = _RateLimiter(0.6)

    def fetch(self, artist_name: str, mbid: str | None) -> list[ImageCandidate]:
        api_key = self.config.audiodb_api_key.strip()
        if not api_key:
            return []

        artist_obj = None
        if mbid:
            artist_obj = self._query(f"{self.BASE_URL}/{api_key}/artist-mb.php", {"i": mbid})
        if artist_obj is None:
            artist_obj = self._query(f"{self.BASE_URL}/{api_key}/search.php", {"s": artist_name})
        if not artist_obj:
            return []

        # Verify name similarity when falling back to search without MBID
        if not mbid:
            returned_name = (artist_obj.get("strArtist") or "").strip().lower()
            if returned_name != artist_name.strip().lower():
                return []

        fields = [
            ("strArtistFanart", 90),
            ("strArtistFanart2", 88),
            ("strArtistFanart3", 86),
            ("strArtistFanart4", 84),
            ("strArtistWideThumb", 70),
        ]
        candidates: list[ImageCandidate] = []
        for field_name, priority in fields:
            url = (artist_obj.get(field_name) or "").strip()
            if url:
                candidates.append(
                    ImageCandidate(url=url, source="theaudiodb", priority=priority)
                )
        return candidates

    def _query(self, url: str, params: dict[str, str]) -> dict | None:
        self._limiter.wait()
        try:
            resp = self.session.get(url, params=params, timeout=self.config.request_timeout_seconds)
            if resp.status_code != 200:
                return None
            data = resp.json()
            artists = data.get("artists")
            if isinstance(artists, list) and artists:
                return artists[0]
        except Exception as exc:
            logger.debug("TheAudioDB query failed (%s): %s", url, exc)
        return None


class WikimediaClient:
    WIKIDATA_API = "https://www.wikidata.org/w/api.php"
    COMMONS_API = "https://commons.wikimedia.org/w/api.php"

    def __init__(self, config: Config, session: requests.Session) -> None:
        self.config = config
        self.session = session
        self._limiter = _RateLimiter(0.5)

    def fetch(self, identity: ArtistIdentity) -> list[ImageCandidate]:
        if not self.config.enable_wikimedia:
            return []

        headers = {"User-Agent": self.config.musicbrainz_user_agent}
        titles: list[str] = []

        # Direct Commons File: URLs linked in MusicBrainz
        for url in identity.direct_commons_urls or []:
            m = re.search(r"(File:[^#?]+)", url)
            if m:
                titles.append(m.group(1))

        # Wikidata P18 (lead image), P373 (Commons category), and enwiki sitelink
        category_name: str | None = identity.commons_category
        enwiki_title: str | None = None
        if identity.wikidata_id:
            try:
                self._limiter.wait()
                resp = self.session.get(
                    self.WIKIDATA_API,
                    params={
                        "action": "wbgetentities",
                        "ids": identity.wikidata_id,
                        "props": "claims|sitelinks",
                        "sitefilter": "enwiki",
                        "format": "json",
                    },
                    headers=headers,
                    timeout=self.config.request_timeout_seconds,
                )
                resp.raise_for_status()
                entity = resp.json().get("entities", {}).get(identity.wikidata_id, {})
                claims = entity.get("claims", {})
                for claim in claims.get("P18", [])[:3]:
                    val = claim.get("mainsnak", {}).get("datavalue", {}).get("value")
                    if isinstance(val, str) and val:
                        titles.append(f"File:{val}")
                for claim in claims.get("P373", [])[:1]:
                    val = claim.get("mainsnak", {}).get("datavalue", {}).get("value")
                    if isinstance(val, str) and val:
                        category_name = val
                enwiki_title = entity.get("sitelinks", {}).get("enwiki", {}).get("title")
            except Exception as exc:
                logger.debug("Wikidata lookup failed for %s: %s", identity.wikidata_id, exc)

        # Fallback: pull image filenames directly from the artist's English Wikipedia page
        if enwiki_title:
            try:
                self._limiter.wait()
                resp = self.session.get(
                    "https://en.wikipedia.org/w/api.php",
                    params={
                        "action": "query",
                        "titles": enwiki_title,
                        "prop": "images",
                        "imlimit": "40",
                        "format": "json",
                    },
                    headers=headers,
                    timeout=self.config.request_timeout_seconds,
                )
                resp.raise_for_status()
                for page in resp.json().get("query", {}).get("pages", {}).values():
                    for img_item in page.get("images", []):
                        title = img_item.get("title") or ""
                        lower = title.lower()
                        if title and lower.endswith((".jpg", ".jpeg", ".png", ".webp")):
                            if not any(
                                skip in lower
                                for skip in ("icon", "logo", "flag_of_", "commons-logo", "wiki")
                            ):
                                titles.append(title)
            except Exception as exc:
                logger.debug("Wikipedia image list failed for '%s': %s", enwiki_title, exc)

        # Fetch files in the artist's Wikimedia Commons category
        if category_name:
            try:
                self._limiter.wait()
                resp = self.session.get(
                    self.COMMONS_API,
                    params={
                        "action": "query",
                        "list": "categorymembers",
                        "cmtitle": f"Category:{category_name}",
                        "cmtype": "file",
                        "cmlimit": "60",
                        "format": "json",
                    },
                    headers=headers,
                    timeout=self.config.request_timeout_seconds,
                )
                resp.raise_for_status()
                for member in resp.json().get("query", {}).get("categorymembers", []):
                    title = member.get("title")
                    if title:
                        titles.append(title)
            except Exception as exc:
                logger.debug("Commons category query failed for '%s': %s", category_name, exc)

        # Deduplicate titles while preserving order
        unique_titles = list(dict.fromkeys(titles))[:60]
        if not unique_titles:
            return []

        return self._resolve_image_info(unique_titles, headers)

    def _resolve_image_info(
        self, titles: list[str], headers: dict[str, str]
    ) -> list[ImageCandidate]:
        candidates: list[ImageCandidate] = []
        # Query in batches of 15 titles
        for i in range(0, len(titles), 15):
            batch = titles[i : i + 15]
            try:
                self._limiter.wait()
                resp = self.session.get(
                    self.COMMONS_API,
                    params={
                        "action": "query",
                        "titles": "|".join(batch),
                        "prop": "imageinfo",
                        "iiprop": "url|size|mime",
                        "format": "json",
                    },
                    headers=headers,
                    timeout=self.config.request_timeout_seconds,
                )
                resp.raise_for_status()
                pages = resp.json().get("query", {}).get("pages", {})
            except Exception as exc:
                logger.debug("Wikimedia imageinfo lookup failed: %s", exc)
                continue

            for page in pages.values():
                infos = page.get("imageinfo") or []
                if not infos:
                    continue
                info = infos[0]
                mime = (info.get("mime") or "").lower()
                if mime not in {"image/jpeg", "image/png", "image/webp"}:
                    continue
                width = int(info.get("width") or 0)
                height = int(info.get("height") or 0)
                if width < self.config.min_width or height < self.config.min_height:
                    continue
                aspect = width / height if height else 0.0
                if not (self.config.min_aspect_ratio <= aspect <= self.config.max_aspect_ratio):
                    continue
                # Skip huge raw scans (> max_download_mb)
                size_bytes = int(info.get("size") or 0)
                if size_bytes > self.config.max_download_mb * 1024 * 1024:
                    continue
                url = info.get("url")
                if url:
                    candidates.append(
                        ImageCandidate(
                            url=url,
                            source="wikimedia",
                            priority=60,
                            width_hint=width,
                            height_hint=height,
                        )
                    )
        return candidates


class DiscogsClient:
    BASE_URL = "https://api.discogs.com"

    def __init__(self, config: Config, session: requests.Session) -> None:
        self.config = config
        self.session = session
        # Discogs authenticated limit is 60 req/min
        self._limiter = _RateLimiter(1.15)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Discogs token={self.config.discogs_token.strip()}",
            "User-Agent": self.config.musicbrainz_user_agent,
            "Accept": "application/json",
        }

    def _get_json(self, path: str, params: dict[str, str] | None = None) -> dict | None:
        for attempt in range(3):
            self._limiter.wait()
            try:
                resp = self.session.get(
                    f"{self.BASE_URL}{path}",
                    params=params,
                    headers=self._headers(),
                    timeout=self.config.request_timeout_seconds,
                )
                if resp.status_code == 429:
                    retry_after = resp.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else 5.0 * (attempt + 1)
                    logger.info("Discogs rate-limited (429); backing off %.1fs...", delay)
                    time.sleep(delay)
                    continue
                if resp.status_code in {401, 403}:
                    logger.warning(
                        "Discogs API authentication error (%d) — check DISCOGS_TOKEN.",
                        resp.status_code,
                    )
                    return None
                if resp.status_code == 404:
                    return None
                resp.raise_for_status()
                return resp.json()
            except requests.RequestException as exc:
                logger.debug("Discogs request failed (%s): %s", path, exc)
                if attempt < 2:
                    time.sleep(2.0)
        return None

    def _search_artist_id(self, artist_name: str) -> str | None:
        data = self._get_json(
            "/database/search",
            {"type": "artist", "q": artist_name, "per_page": "5"},
        )
        if not data:
            return None
        target = artist_name.strip().lower()
        fallback_match: str | None = None
        for item in data.get("results", []):
            title = (item.get("title") or "").strip()
            item_id = item.get("id")
            if not title or not item_id:
                continue
            if title.lower() == target:
                return str(item_id)
            stripped = re.sub(r"\s+\(\d+\)$", "", title).strip().lower()
            if stripped == target and fallback_match is None:
                fallback_match = str(item_id)
        return fallback_match

    def fetch(self, artist_name: str, identity: ArtistIdentity) -> list[ImageCandidate]:
        if not self.config.discogs_token.strip():
            return []

        discogs_id = identity.discogs_id or self._search_artist_id(artist_name)
        if not discogs_id:
            return []

        data = self._get_json(f"/artists/{discogs_id}")
        if not data:
            return []

        images = data.get("images") or []
        # Prefer primary image before secondary images
        images.sort(key=lambda img: 0 if (img.get("type") or "").lower() == "primary" else 1)

        candidates: list[ImageCandidate] = []
        for img in images:
            url = (img.get("uri") or "").strip()
            if not url:
                continue
            width = int(img.get("width") or 0)
            height = int(img.get("height") or 0)
            if width and height:
                # Skip tiny thumbnails early before downloading
                if width < self.config.fallback_min_width or height < self.config.fallback_min_height:
                    continue
                aspect = width / height
                if aspect < self.config.fallback_min_aspect_ratio or aspect > self.config.max_aspect_ratio:
                    continue
                meets_strict = (
                    width >= self.config.min_width
                    and height >= self.config.min_height
                    and self.config.min_aspect_ratio <= aspect <= self.config.max_aspect_ratio
                )
            else:
                meets_strict = False

            candidates.append(
                ImageCandidate(
                    url=url,
                    source="discogs",
                    priority=75 if meets_strict else 45,
                    width_hint=width or None,
                    height_hint=height or None,
                    is_fallback=not meets_strict,
                )
            )
        return candidates


class DeezerClient:
    BASE_URL = "https://api.deezer.com"
    _BLANK_HASH = "d41d8cd98f00b204e9800998ecf8427e"

    def __init__(self, config: Config, session: requests.Session) -> None:
        self.config = config
        self.session = session
        self._limiter = _RateLimiter(0.4)

    def fetch(self, artist_name: str) -> list[ImageCandidate]:
        if not self.config.enable_deezer:
            return []
        self._limiter.wait()
        try:
            resp = self.session.get(
                f"{self.BASE_URL}/search/artist",
                params={"q": artist_name, "limit": "5"},
                timeout=self.config.request_timeout_seconds,
            )
            if resp.status_code != 200:
                return []
            data = resp.json()
        except Exception as exc:
            logger.debug("Deezer search failed for '%s': %s", artist_name, exc)
            return []

        target = artist_name.strip().lower()
        matches = [
            item
            for item in (data.get("data") or [])
            if (item.get("name") or "").strip().lower() == target
        ]
        if not matches:
            return []

        # If multiple exact-name artists exist, prefer the most popular one
        matches.sort(key=lambda item: int(item.get("nb_fan") or 0), reverse=True)
        best = matches[0]
        pic_url = (best.get("picture_xl") or "").strip()
        if not pic_url or "/images/artist//" in pic_url or self._BLANK_HASH in pic_url:
            return []

        return [
            ImageCandidate(
                url=pic_url,
                source="deezer",
                priority=40,
                width_hint=1000,
                height_hint=1000,
                is_fallback=True,
            )
        ]


class GeniusClient:
    BASE_URL = "https://api.genius.com"

    def __init__(self, config: Config, session: requests.Session) -> None:
        self.config = config
        self.session = session
        self._limiter = _RateLimiter(0.5)

    def fetch(self, artist_name: str) -> list[ImageCandidate]:
        token = self.config.genius_access_token.strip()
        if not token:
            return []
        headers = {
            "Authorization": f"Bearer {token}",
            "User-Agent": self.config.musicbrainz_user_agent,
            "Accept": "application/json",
        }
        self._limiter.wait()
        try:
            resp = self.session.get(
                f"{self.BASE_URL}/search",
                params={"q": artist_name},
                headers=headers,
                timeout=self.config.request_timeout_seconds,
            )
            if resp.status_code in {401, 403}:
                logger.warning(
                    "Genius API authentication error (%d) — check GENIUS_ACCESS_TOKEN.",
                    resp.status_code,
                )
                return []
            if resp.status_code != 200:
                return []
            hits = resp.json().get("response", {}).get("hits", [])
        except Exception as exc:
            logger.debug("Genius search failed for '%s': %s", artist_name, exc)
            return []

        target = artist_name.strip().lower()
        artist_obj: dict | None = None
        for hit in hits:
            primary = (hit.get("result") or {}).get("primary_artist") or {}
            if (primary.get("name") or "").strip().lower() == target:
                artist_obj = primary
                break
        if artist_obj is None:
            return []

        candidates: list[ImageCandidate] = []
        header_url = (artist_obj.get("header_image_url") or "").strip()
        avatar_url = (artist_obj.get("image_url") or "").strip()

        if header_url and "default_avatar" not in header_url:
            w, h = self._parse_genius_dims(header_url)
            meets_strict = bool(
                w
                and h
                and w >= self.config.min_width
                and h >= self.config.min_height
                and self.config.min_aspect_ratio <= (w / h) <= self.config.max_aspect_ratio
            )
            candidates.append(
                ImageCandidate(
                    url=header_url,
                    source="genius",
                    priority=72 if meets_strict else 48,
                    width_hint=w or None,
                    height_hint=h or None,
                    is_fallback=not meets_strict,
                )
            )
        if avatar_url and avatar_url != header_url and "default_avatar" not in avatar_url:
            w, h = self._parse_genius_dims(avatar_url)
            candidates.append(
                ImageCandidate(
                    url=avatar_url,
                    source="genius",
                    priority=38,
                    width_hint=w or None,
                    height_hint=h or None,
                    is_fallback=True,
                )
            )
        return candidates

    @staticmethod
    def _parse_genius_dims(url: str) -> tuple[int, int]:
        m = re.search(r"\.(\d{3,5})x(\d{3,5})x\d+\.", url)
        return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


class BandcampClient:
    """Extracts official artist bio/header photos from Bandcamp pages linked via MusicBrainz."""

    def __init__(self, config: Config, session: requests.Session) -> None:
        self.config = config
        self.session = session
        self._limiter = _RateLimiter(1.0)

    def fetch(self, identity: ArtistIdentity) -> list[ImageCandidate]:
        if not self.config.enable_bandcamp or not identity.bandcamp_url:
            return []
        self._limiter.wait()
        try:
            resp = self.session.get(
                identity.bandcamp_url,
                headers={"User-Agent": self.config.musicbrainz_user_agent},
                timeout=self.config.request_timeout_seconds,
            )
            if resp.status_code != 200:
                return []
            page_html = resp.text
        except Exception as exc:
            logger.debug("Bandcamp fetch failed (%s): %s", identity.bandcamp_url, exc)
            return []

        return self.extract_from_html(page_html)

    @staticmethod
    def extract_from_html(page_html: str) -> list[ImageCandidate]:
        candidates: list[ImageCandidate] = []
        seen: set[str] = set()

        def _add(url: str, *, priority: int, is_fallback: bool) -> None:
            clean = html.unescape(url).strip()
            if clean.startswith("//"):
                clean = f"https:{clean}"
            if clean.startswith(("http://", "https://")) and clean not in seen:
                seen.add(clean)
                candidates.append(
                    ImageCandidate(
                        url=clean,
                        source="bandcamp",
                        priority=priority,
                        is_fallback=is_fallback,
                    )
                )

        # Custom wide artist banner header
        header_block = re.search(
            r'id=["\']customHeader["\'][^>]*>.*?<img[^>]+src=["\']([^"\']+)["\']',
            page_html,
            re.S | re.I,
        )
        if header_block:
            _add(header_block.group(1), priority=70, is_fallback=False)

        # Full-res artist bio photo link (<div class="artists-bio-pic">...<a class="popupImage" href="...">)
        bio_block = re.search(
            r'class=["\'][^"\']*artists-bio-pic[^"\']*["\'][^>]*>(.*?)</div>',
            page_html,
            re.S | re.I,
        )
        if bio_block:
            popup = re.search(
                r'<a[^>]+class=["\'][^"\']*popupImage[^"\']*["\'][^>]+href=["\']([^"\']+)["\']',
                bio_block.group(1),
                re.S | re.I,
            )
            if popup:
                _add(popup.group(1), priority=52, is_fallback=True)
            else:
                img_m = re.search(r'<img[^>]+src=["\']([^"\']+)["\']', bio_block.group(1), re.I)
                if img_m:
                    _add(img_m.group(1), priority=50, is_fallback=True)
        else:
            # Fallback pattern: <img class="band-photo" src="...">
            band_photo = re.search(
                r'<img[^>]+class=["\'][^"\']*band-photo[^"\']*["\'][^>]+src=["\']([^"\']+)["\']',
                page_html,
                re.I,
            )
            if band_photo:
                _add(band_photo.group(1), priority=50, is_fallback=True)

        return candidates


class OpenverseClient:
    """Creative Commons photo search (indexes Flickr + cultural archives)."""

    BASE_URL = "https://api.openverse.org/v1/images/"
    TOKEN_URL = "https://api.openverse.org/v1/auth_tokens/token/"

    def __init__(self, config: Config, session: requests.Session) -> None:
        self.config = config
        self.session = session
        self._limiter = _RateLimiter(0.75)
        self._rate_limited = False
        self._access_token: str | None = None
        self._token_expires_at: float = 0.0

    def _get_access_token(self, *, force_refresh: bool = False) -> str | None:
        client_id = self.config.openverse_client_id.strip()
        client_secret = self.config.openverse_client_secret.strip()
        if not client_id or not client_secret:
            return None
        if not force_refresh and self._access_token and time.monotonic() < self._token_expires_at:
            return self._access_token
        try:
            resp = self.session.post(
                self.TOKEN_URL,
                data={
                    "grant_type": "client_credentials",
                    "client_id": client_id,
                    "client_secret": client_secret,
                },
                headers={"User-Agent": self.config.musicbrainz_user_agent},
                timeout=self.config.request_timeout_seconds,
            )
            if resp.status_code != 200:
                logger.warning(
                    "Openverse token request failed (HTTP %d) — check OPENVERSE_CLIENT_ID/SECRET.",
                    resp.status_code,
                )
                return None
            payload = resp.json()
            token = (payload.get("access_token") or "").strip()
            expires_in = int(payload.get("expires_in") or 3600)
            if token:
                self._access_token = token
                self._token_expires_at = time.monotonic() + max(60, expires_in - 60)
                return token
        except Exception as exc:
            logger.warning("Openverse OAuth token request failed: %s", exc)
        return None

    def fetch(self, artist_name: str) -> list[ImageCandidate]:
        if not self.config.enable_openverse or self._rate_limited:
            return []
        headers = {"User-Agent": self.config.musicbrainz_user_agent}
        token = self._get_access_token()
        if token:
            headers["Authorization"] = f"Bearer {token}"

        params = {
            "q": f'"{artist_name}" live',
            "category": "photograph",
            "aspect_ratio": "wide",
            "size": "large",
            "page_size": "15",
        }
        self._limiter.wait()
        try:
            resp = self.session.get(
                self.BASE_URL,
                params=params,
                headers=headers,
                timeout=self.config.request_timeout_seconds,
            )
            if resp.status_code == 401 and token:
                # Refresh expired/revoked Bearer token once
                token = self._get_access_token(force_refresh=True)
                if token:
                    headers["Authorization"] = f"Bearer {token}"
                    resp = self.session.get(
                        self.BASE_URL,
                        params=params,
                        headers=headers,
                        timeout=self.config.request_timeout_seconds,
                    )
            if resp.status_code == 429:
                self._rate_limited = True
                logger.info(
                    "Openverse rate limit hit (429); disabling Openverse for the remainder of this run."
                )
                return []
            if resp.status_code != 200:
                return []
            results = resp.json().get("results") or []
        except Exception as exc:
            logger.debug("Openverse query failed for '%s': %s", artist_name, exc)
            return []

        target = artist_name.strip().lower()
        candidates: list[ImageCandidate] = []
        for item in results:
            url = (item.get("url") or "").strip()
            if not url:
                continue
            # Require the artist name to appear in title or tags to reduce keyword false positives
            title = (item.get("title") or "").lower()
            tags = " ".join(
                (t.get("name") or "").lower()
                for t in (item.get("tags") or [])
                if isinstance(t, dict)
            )
            if target not in title and target not in tags:
                continue

            width = int(item.get("width") or 0)
            height = int(item.get("height") or 0)
            if width and height:
                if width < self.config.fallback_min_width or height < self.config.fallback_min_height:
                    continue
                aspect = width / height
                if aspect < self.config.fallback_min_aspect_ratio or aspect > self.config.max_aspect_ratio:
                    continue
                meets_strict = (
                    width >= self.config.min_width
                    and height >= self.config.min_height
                    and self.config.min_aspect_ratio <= aspect <= self.config.max_aspect_ratio
                )
            else:
                meets_strict = False

            candidates.append(
                ImageCandidate(
                    url=url,
                    source="openverse",
                    priority=58 if meets_strict else 36,
                    width_hint=width or None,
                    height_hint=height or None,
                    is_fallback=not meets_strict,
                )
            )
        return candidates


class SearXNGClient:
    """Queries a self-hosted SearXNG instance (JSON image search) as a catch-all fallback."""

    _BLOCKED_DOMAINS = (
        "gettyimages.",
        "alamy.",
        "shutterstock.",
        "istockphoto.",
        "dreamstime.",
        "123rf.",
        "depositphotos.",
        "vecteezy.",
        "wireimage.",
        "rexfeatures.",
        "pinterest.",
        "pinimg.",
        "tiktok.",
        "facebook.",
        "fbcdn.",
        "fbsbx.",
        "instagram.",
        "cdninstagram.",
        "etsystatic.",
        "etsy.",
        "redbubble.",
        "teepublic.",
        "zazzle.",
        "wixmp.",
        "jsdelivr.",
        "unpkg.",
        "iconfinder.",
        "flaticon.",
        "icons8.",
        "svgrepo.",
        "thumbs.redditmedia.",
        "preview.redd.it",
        "external-preview.redd.it",
    )
    _BLOCKED_EXTS = (".svg", ".ico", ".gif")

    def __init__(self, config: Config, session: requests.Session) -> None:
        self.config = config
        self.session = session
        self._limiter = _RateLimiter(0.8)

    def fetch(self, artist_name: str) -> list[ImageCandidate]:
        base = self.config.searxng_url.strip()
        if not base:
            return []
        self._limiter.wait()
        try:
            resp = self.session.get(
                f"{base}/search",
                params={
                    "q": f'"{artist_name}" musician live',
                    "categories": "images",
                    "format": "json",
                },
                headers={"User-Agent": self.config.musicbrainz_user_agent},
                timeout=self.config.request_timeout_seconds,
            )
            if resp.status_code == 403:
                logger.warning(
                    "SearXNG returned 403 Forbidden — enable 'json' under search.formats in SearXNG settings.yml."
                )
                return []
            if resp.status_code != 200:
                logger.debug("SearXNG returned HTTP %d for '%s'.", resp.status_code, artist_name)
                return []
            results = resp.json().get("results") or []
        except Exception as exc:
            logger.warning("SearXNG query failed for '%s': %s", artist_name, exc)
            return []

        return self.parse_results(results, artist_name=artist_name)

    def parse_results(
        self, results: list[dict], *, artist_name: str = ""
    ) -> list[ImageCandidate]:
        target = artist_name.strip().lower()
        candidates: list[ImageCandidate] = []
        for item in results:
            if len(candidates) >= 12:
                break
            url = (item.get("img_src") or "").strip()
            if not url.startswith(("http://", "https://")):
                continue
            parsed = urlparse(url)
            host = (parsed.hostname or "").lower()
            path_lower = (parsed.path or "").lower()
            if any(blocked in host for blocked in self._BLOCKED_DOMAINS):
                continue
            if path_lower.endswith(self._BLOCKED_EXTS):
                continue
            if target:
                haystack = " ".join(
                    str(item.get(k) or "") for k in ("title", "content", "url", "img_src")
                ).lower()
                if target not in haystack:
                    continue

            width, height = self._parse_resolution(item.get("resolution"))
            if width and height:
                if width < self.config.fallback_min_width or height < self.config.fallback_min_height:
                    continue
                aspect = width / height
                if aspect < self.config.fallback_min_aspect_ratio or aspect > self.config.max_aspect_ratio:
                    continue
                meets_strict = (
                    width >= self.config.min_width
                    and height >= self.config.min_height
                    and self.config.min_aspect_ratio <= aspect <= self.config.max_aspect_ratio
                )
            else:
                meets_strict = False

            candidates.append(
                ImageCandidate(
                    url=url,
                    source="searxng",
                    priority=55 if meets_strict else 35,
                    width_hint=width or None,
                    height_hint=height or None,
                    is_fallback=not meets_strict,
                )
            )
        return candidates

    @staticmethod
    def _parse_resolution(raw: object) -> tuple[int, int]:
        if not isinstance(raw, str):
            return 0, 0
        m = re.search(r"(\d{3,5})\s*[x×]\s*(\d{3,5})", raw, re.I)
        if not m:
            return 0, 0
        return int(m.group(1)), int(m.group(2))


class CandidateAggregator:
    """Resolves artist identity and gathers deduplicated image candidates across sources."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": config.musicbrainz_user_agent})
        self.mb = MusicBrainzClient(config, self.session)
        self.fanart = FanartClient(config, self.session)
        self.audiodb = TheAudioDBClient(config, self.session)
        self.wikimedia = WikimediaClient(config, self.session)
        self.discogs = DiscogsClient(config, self.session)
        self.bandcamp = BandcampClient(config, self.session)
        self.genius = GeniusClient(config, self.session)
        self.deezer = DeezerClient(config, self.session)
        self.openverse = OpenverseClient(config, self.session)
        self.searxng = SearXNGClient(config, self.session)

    def fetch_for_artist(
        self,
        artist_name: str,
        known_mbid: str | None = None,
        *,
        force_keyword_fallbacks: bool = False,
    ) -> tuple[ArtistIdentity, list[ImageCandidate]]:
        identity = self.mb.resolve_artist(artist_name, known_mbid=known_mbid)
        all_candidates: list[ImageCandidate] = []
        all_candidates.extend(self.fanart.fetch(identity.mbid))
        all_candidates.extend(self.audiodb.fetch(artist_name, identity.mbid))
        all_candidates.extend(self.wikimedia.fetch(identity))
        all_candidates.extend(self.discogs.fetch(artist_name, identity))
        all_candidates.extend(self.bandcamp.fetch(identity))
        all_candidates.extend(self.genius.fetch(artist_name))
        all_candidates.extend(self.deezer.fetch(artist_name))

        # Only trigger keyword-search sources (Openverse & SearXNG) for sparse artists
        # so big artists stay 100% MBID-verified and rate limits stay gentle.
        if (
            force_keyword_fallbacks
            or len(all_candidates) < self.config.keyword_fallback_threshold
        ):
            all_candidates.extend(self.openverse.fetch(artist_name))
            all_candidates.extend(self.searxng.fetch(artist_name))

        # Strict widescreen candidates first, then highest priority first
        all_candidates.sort(key=lambda c: (not c.is_fallback, c.priority), reverse=True)
        seen_urls: set[str] = set()
        unique: list[ImageCandidate] = []
        for cand in all_candidates:
            if cand.url not in seen_urls:
                seen_urls.add(cand.url)
                unique.append(cand)
        return identity, unique

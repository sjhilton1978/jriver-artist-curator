"""Video backdrop sources (TheMovieDB, Fanart.tv Movies/TV, and SearXNG fallback)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import requests

from .config import Config
from .sources import ImageCandidate, SearXNGClient, _RateLimiter

logger = logging.getLogger(__name__)


@dataclass
class VideoIdentity:
    media_kind: str  # "movie" or "tv"
    title: str
    year: str | None = None
    tmdb_id: str | None = None
    tvdb_id: str | None = None
    imdb_id: str | None = None


@dataclass
class VideoTarget:
    media_kind: str  # "movie" or "tv"
    title: str
    year: str | None = None
    tmdb_id: str | None = None
    tvdb_id: str | None = None
    imdb_id: str | None = None
    tracks: list[dict[str, str]] = field(default_factory=list)

    @property
    def display_name(self) -> str:
        if self.media_kind == "movie" and self.year:
            return f"{self.title} ({self.year})"
        return self.title

    @property
    def item_key(self) -> str:
        return f"{self.media_kind}:{self.display_name}"


class TMDbClient:
    """TheMovieDB v3 API client (supports both v3 API key and v4 Bearer Read Access Token)."""

    BASE_URL = "https://api.themoviedb.org/3"
    IMAGE_BASE = "https://image.tmdb.org/t/p/original"

    def __init__(self, config: Config, session: requests.Session) -> None:
        self.config = config
        self.session = session
        self._limiter = _RateLimiter(0.25)

    def _is_bearer_token(self) -> bool:
        key = self.config.tmdb_api_key.strip()
        return key.startswith("eyJ") or len(key) > 60

    def _get_json(self, path: str, params: dict[str, str] | None = None) -> dict | None:
        key = self.config.tmdb_api_key.strip()
        if not key:
            return None
        req_params = dict(params or {})
        headers = {"Accept": "application/json", "User-Agent": self.config.musicbrainz_user_agent}
        if self._is_bearer_token():
            headers["Authorization"] = f"Bearer {key}"
        else:
            req_params["api_key"] = key

        self._limiter.wait()
        try:
            resp = self.session.get(
                f"{self.BASE_URL}{path}",
                params=req_params,
                headers=headers,
                timeout=self.config.request_timeout_seconds,
            )
            if resp.status_code in {401, 403}:
                logger.warning("TMDb authentication error (%d) — check TMDB_API_KEY.", resp.status_code)
                return None
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            logger.debug("TMDb request failed (%s): %s", path, exc)
            return None

    def resolve(self, target: VideoTarget) -> VideoIdentity:
        identity = VideoIdentity(
            media_kind=target.media_kind,
            title=target.title,
            year=target.year,
            tmdb_id=target.tmdb_id,
            tvdb_id=target.tvdb_id,
            imdb_id=target.imdb_id,
        )
        if not self.config.tmdb_api_key.strip():
            return identity

        # 1. Try external ID lookup first if we don't already have tmdb_id
        if not identity.tmdb_id and identity.imdb_id:
            data = self._get_json(f"/find/{identity.imdb_id}", {"external_source": "imdb_id"})
            if data:
                bucket = "movie_results" if target.media_kind == "movie" else "tv_results"
                hits = data.get(bucket) or []
                if hits and hits[0].get("id"):
                    identity.tmdb_id = str(hits[0]["id"])

        if not identity.tmdb_id and target.media_kind == "tv" and identity.tvdb_id:
            data = self._get_json(f"/find/{identity.tvdb_id}", {"external_source": "tvdb_id"})
            if data:
                hits = data.get("tv_results") or []
                if hits and hits[0].get("id"):
                    identity.tmdb_id = str(hits[0]["id"])

        # 2. Search by title (+ year for movies)
        if not identity.tmdb_id:
            if target.media_kind == "movie":
                params = {"query": target.title}
                if target.year:
                    params["year"] = target.year
                data = self._get_json("/search/movie", params)
                results = (data or {}).get("results") or []
                picked = self._pick_best_result(target.title, target.year, results, is_movie=True)
                if picked and picked.get("id"):
                    identity.tmdb_id = str(picked["id"])
            else:
                data = self._get_json("/search/tv", {"query": target.title})
                results = (data or {}).get("results") or []
                picked = self._pick_best_result(target.title, target.year, results, is_movie=False)
                if picked and picked.get("id"):
                    identity.tmdb_id = str(picked["id"])

        # 3. Enrich external IDs (needed for Fanart.tv TV lookups via tvdb_id)
        if identity.tmdb_id and (
            (target.media_kind == "tv" and not identity.tvdb_id)
            or (target.media_kind == "movie" and not identity.imdb_id)
        ):
            endpoint = f"/movie/{identity.tmdb_id}/external_ids" if target.media_kind == "movie" else f"/tv/{identity.tmdb_id}/external_ids"
            ext = self._get_json(endpoint) or {}
            if ext.get("tvdb_id") and not identity.tvdb_id:
                identity.tvdb_id = str(ext["tvdb_id"])
            if ext.get("imdb_id") and not identity.imdb_id:
                identity.imdb_id = str(ext["imdb_id"])

        return identity

    @staticmethod
    def _pick_best_result(
        title: str, year: str | None, results: list[dict], *, is_movie: bool
    ) -> dict | None:
        if not results:
            return None
        target_low = title.strip().lower()
        name_key = "title" if is_movie else "name"
        date_key = "release_date" if is_movie else "first_air_date"

        # Prefer exact title + year match, then exact title, then top popularity result
        for item in results:
            item_title = (item.get(name_key) or "").strip().lower()
            item_year = str(item.get(date_key) or "")[:4]
            if item_title == target_low and (not year or item_year == year):
                return item
        for item in results:
            item_title = (item.get(name_key) or "").strip().lower()
            if item_title == target_low:
                return item
        return results[0]

    def fetch(self, identity: VideoIdentity) -> list[ImageCandidate]:
        if not identity.tmdb_id or not self.config.tmdb_api_key.strip():
            return []
        endpoint = (
            f"/movie/{identity.tmdb_id}/images"
            if identity.media_kind == "movie"
            else f"/tv/{identity.tmdb_id}/images"
        )
        data = self._get_json(endpoint, {"include_image_language": "null,en"})
        if not data:
            return []

        backdrops = data.get("backdrops") or []
        # Prefer textless backdrops (iso_639_1 is None), then highest vote_average & resolution
        backdrops.sort(
            key=lambda b: (
                b.get("iso_639_1") is None,
                float(b.get("vote_average") or 0.0),
                int(b.get("vote_count") or 0),
                int(b.get("width") or 0),
            ),
            reverse=True,
        )

        candidates: list[ImageCandidate] = []
        for item in backdrops:
            file_path = (item.get("file_path") or "").strip()
            if not file_path:
                continue
            width = int(item.get("width") or 0)
            height = int(item.get("height") or 0)
            is_textless = item.get("iso_639_1") is None
            candidates.append(
                ImageCandidate(
                    url=f"{self.IMAGE_BASE}{file_path}",
                    source="tmdb",
                    priority=100 if is_textless else 75,
                    width_hint=width or None,
                    height_hint=height or None,
                    is_fallback=False,
                )
            )
        return candidates


class FanartVideoClient:
    """Fanart.tv Movies & TV backdrop client (reuses FANART_API_KEY)."""

    BASE_URL = "https://webservice.fanart.tv/v3"

    def __init__(self, config: Config, session: requests.Session) -> None:
        self.config = config
        self.session = session

    def fetch(self, identity: VideoIdentity) -> list[ImageCandidate]:
        if not self.config.fanart_api_key.strip():
            return []

        if identity.media_kind == "movie":
            lookup_id = identity.tmdb_id or identity.imdb_id
            if not lookup_id:
                return []
            url = f"{self.BASE_URL}/movies/{lookup_id}"
            primary_key, secondary_key = "moviebackground", "moviethumb"
        else:
            if not identity.tvdb_id:
                return []
            url = f"{self.BASE_URL}/tv/{identity.tvdb_id}"
            primary_key, secondary_key = "showbackground", "tvthumb"

        params = {"api_key": self.config.fanart_api_key}
        if self.config.fanart_client_key:
            params["client_key"] = self.config.fanart_client_key

        try:
            resp = self.session.get(url, params=params, timeout=self.config.request_timeout_seconds)
            if resp.status_code == 404:
                return []
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.debug("Fanart.tv video lookup failed (%s): %s", url, exc)
            return []

        candidates: list[ImageCandidate] = []
        for field_name, priority in ((primary_key, 95), (secondary_key, 65)):
            items = data.get(field_name) or []
            items.sort(key=lambda x: int(x.get("likes", 0) or 0), reverse=True)
            for item in items:
                img_url = (item.get("url") or "").strip()
                if img_url:
                    candidates.append(
                        ImageCandidate(
                            url=img_url,
                            source="fanart.tv",
                            priority=priority,
                            width_hint=1920 if field_name == primary_key else 1000,
                            height_hint=1080 if field_name == primary_key else 562,
                            is_fallback=(field_name == secondary_key),
                        )
                    )
        return candidates


class VideoCandidateAggregator:
    """Resolves movie/TV identity and aggregates high-res widescreen backdrop candidates."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": config.musicbrainz_user_agent})
        self.tmdb = TMDbClient(config, self.session)
        self.fanart = FanartVideoClient(config, self.session)
        self.searxng = SearXNGClient(config, self.session)

    def fetch_for_video(
        self, target: VideoTarget, *, force_keyword_fallbacks: bool = False
    ) -> tuple[VideoIdentity, list[ImageCandidate]]:
        identity = self.tmdb.resolve(target)
        all_candidates: list[ImageCandidate] = []
        all_candidates.extend(self.tmdb.fetch(identity))
        all_candidates.extend(self.fanart.fetch(identity))

        if (
            self.config.searxng_url.strip()
            and (
                force_keyword_fallbacks
                or len(all_candidates) < self.config.keyword_fallback_threshold
            )
        ):
            query_label = (
                f"{target.title} {target.year}" if target.media_kind == "movie" and target.year else target.title
            )
            suffix = "movie still backdrop" if target.media_kind == "movie" else "tv series still backdrop"
            all_candidates.extend(self._fetch_searxng_video(query_label, target.title, suffix))

        all_candidates.sort(key=lambda c: (not c.is_fallback, c.priority), reverse=True)
        seen: set[str] = set()
        unique: list[ImageCandidate] = []
        for cand in all_candidates:
            if cand.url not in seen:
                seen.add(cand.url)
                unique.append(cand)
        return identity, unique

    def _fetch_searxng_video(
        self, query_label: str, match_title: str, suffix: str
    ) -> list[ImageCandidate]:
        base = self.config.searxng_url.strip()
        if not base:
            return []
        self.searxng._limiter.wait()
        try:
            resp = self.session.get(
                f"{base}/search",
                params={
                    "q": f'"{query_label}" {suffix}',
                    "categories": "images",
                    "format": "json",
                },
                headers={"User-Agent": self.config.musicbrainz_user_agent},
                timeout=self.config.request_timeout_seconds,
            )
            if resp.status_code != 200:
                return []
            results = resp.json().get("results") or []
        except Exception as exc:
            logger.debug("SearXNG video query failed for '%s': %s", query_label, exc)
            return []
        return self.searxng.parse_results(results, artist_name=match_title)

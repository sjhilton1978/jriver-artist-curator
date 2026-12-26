"""Main curation pipeline orchestrating discovery, fetching, filtering, AI vetting, and saving."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from .ai_curator import CurationVerdict, OllamaCurator
from .config import Config
from .db import StateDB
from .image_ops import (
    InspectedImage,
    build_artist_rich_data_zip,
    download_image_bytes,
    inspect_image,
    is_duplicate_phash,
    list_artist_image_files,
    next_image_path,
    sanitize_folder_name,
    save_curated_jpeg,
    scan_existing_artist_images,
)
from .jriver import JRiverClient, RichDataSyncResult, discover_artists, join_jriver_path
from .merges import (
    build_item_rich_data_zip,
    count_item_effective_images,
    rebuild_dependent_zips,
    resolve_item_paths,
)
from .sources import CandidateAggregator, ImageCandidate
from .video_sources import VideoCandidateAggregator, VideoTarget

logger = logging.getLogger(__name__)


@dataclass
class _ScoredCandidate:
    candidate: ImageCandidate
    inspected: InspectedImage
    verdict: CurationVerdict | None


@dataclass
class RunStats:
    artists_seen: int = 0
    artists_processed: int = 0
    artists_skipped: int = 0
    images_saved: int = 0
    candidates_rejected_tech: int = 0
    candidates_rejected_dup: int = 0
    candidates_rejected_ai: int = 0
    download_errors: int = 0
    rich_data_artists_synced: int = 0
    rich_data_zips_updated: int = 0
    rich_data_tracks_linked: int = 0
    rich_data_tracks_skipped_existing: int = 0


class CurationPipeline:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.db = StateDB(config.state_db)
        self.aggregator = CandidateAggregator(config)
        self.video_aggregator = VideoCandidateAggregator(config)
        self.ai = OllamaCurator(config) if config.enable_ai_curation else None
        self.jriver = JRiverClient(config)

    def close(self) -> None:
        self.db.close()

    def run(
        self,
        *,
        artists: list[str] | None = None,
        limit: int | None = None,
        force: bool = False,
        dry_run: bool = False,
        missing_only: bool = False,
        media: str = "all",
    ) -> RunStats:
        stats = RunStats()
        run_music = (
            media == "music"
            or artists is not None
            or (media == "all" and self.config.enable_music_curation)
        )
        run_movies = media in {"video", "movies"} or (
            media == "all" and artists is None and self.config.enable_video_curation and self.config.enable_movies
        )
        run_tv = media in {"video", "tv"} or (
            media == "all" and artists is None and self.config.enable_video_curation and self.config.enable_tv_shows
        )
        run_mvid = media in {"video", "music-videos"} or (
            media == "all" and artists is None and self.config.enable_video_curation and self.config.enable_music_videos
        )

        if run_music:
            artist_list = artists if artists is not None else discover_artists(self.config)
            if limit is not None and limit > 0:
                artist_list = artist_list[:limit]
            stats.artists_seen += len(artist_list)

            logger.info(
                "Starting music curation run for %d artist(s) (ai=%s, target=%d, dry_run=%s, missing_only=%s)",
                len(artist_list),
                self.config.enable_ai_curation,
                self.config.target_images_per_artist,
                dry_run,
                missing_only,
            )

            for artist_name in artist_list:
                processed = self._process_artist(
                    artist_name,
                    stats=stats,
                    force=force,
                    dry_run=dry_run,
                    missing_only=missing_only,
                )
                if self.config.enable_rich_data_sync and (not missing_only or processed):
                    self._sync_artist_rich_data(
                        artist_name,
                        stats=stats,
                        overwrite=self.config.rich_data_overwrite_existing,
                        dry_run=dry_run,
                    )

        if run_movies or run_tv:
            video_targets: list[VideoTarget] = []
            if run_movies:
                video_targets.extend(self.jriver.discover_movies())
            if run_tv:
                video_targets.extend(self.jriver.discover_tv_series())
            if limit is not None and limit > 0:
                video_targets = video_targets[:limit]
            stats.artists_seen += len(video_targets)

            logger.info(
                "Starting video curation run for %d title(s) (movies=%s, tv=%s, target=%d, dry_run=%s)",
                len(video_targets),
                run_movies,
                run_tv,
                self.config.target_images_per_video,
                dry_run,
            )

            for target in video_targets:
                processed = self._process_video_target(
                    target,
                    stats=stats,
                    force=force,
                    dry_run=dry_run,
                    missing_only=missing_only,
                )
                if self.config.enable_rich_data_sync and (not missing_only or processed):
                    self._sync_video_rich_data(
                        target,
                        stats=stats,
                        overwrite=self.config.rich_data_overwrite_existing,
                        dry_run=dry_run,
                    )

        if run_mvid and self.config.enable_rich_data_sync:
            self._sync_music_videos_rich_data(
                stats=stats,
                limit=limit,
                overwrite=self.config.rich_data_overwrite_existing,
                dry_run=dry_run,
            )

        if (
            not dry_run
            and stats.images_saved > 0
            and self.config.jriver_trigger_import
            and self.config.jriver_import_path
        ):
            self.jriver.trigger_import(self.config.jriver_import_path)

        logger.info(
            "Run complete: seen=%d processed=%d skipped=%d saved=%d "
            "(rejected: tech=%d dup=%d ai=%d errors=%d; rich_data: synced=%d zips=%d linked=%d skipped_existing=%d)",
            stats.artists_seen,
            stats.artists_processed,
            stats.artists_skipped,
            stats.images_saved,
            stats.candidates_rejected_tech,
            stats.candidates_rejected_dup,
            stats.candidates_rejected_ai,
            stats.download_errors,
            stats.rich_data_artists_synced,
            stats.rich_data_zips_updated,
            stats.rich_data_tracks_linked,
            stats.rich_data_tracks_skipped_existing,
        )
        return stats

    def recurate_video_item(
        self,
        name: str,
        media_kind: str,
        *,
        force: bool = True,
        dry_run: bool = False,
    ) -> RunStats:
        """Re-curate a single movie or TV series (used by the Web UI Re-curate button)."""
        stats = RunStats(artists_seen=1)
        target: VideoTarget | None = None

        try:
            discovered = (
                self.jriver.discover_movies()
                if media_kind == "movie"
                else self.jriver.discover_tv_series()
            )
            name_low = name.strip().lower()
            for cand in discovered:
                if cand.display_name.lower() == name_low or cand.title.lower() == name_low:
                    target = cand
                    break
        except Exception as exc:
            logger.debug("JRiver video lookup skipped during re-curate for '%s': %s", name, exc)

        if target is None:
            rec = self.db.get_video_item(f"{media_kind}:{name}")
            if rec is not None:
                target = VideoTarget(
                    media_kind=rec.media_kind,
                    title=rec.title,
                    year=rec.year,
                    tmdb_id=rec.tmdb_id,
                    tvdb_id=rec.tvdb_id,
                    imdb_id=rec.imdb_id,
                )
            else:
                title, year = name.strip(), None
                if media_kind == "movie" and title.endswith(")") and " (" in title:
                    maybe_title, maybe_year = title.rsplit(" (", 1)
                    year_str = maybe_year[:-1].strip()
                    if len(year_str) == 4 and year_str.isdigit():
                        title, year = maybe_title.strip(), year_str
                target = VideoTarget(media_kind=media_kind, title=title, year=year)

        self._process_video_target(
            target,
            stats=stats,
            force=force,
            dry_run=dry_run,
            missing_only=False,
        )
        if self.config.enable_rich_data_sync and target.tracks:
            self._sync_video_rich_data(
                target,
                stats=stats,
                overwrite=self.config.rich_data_overwrite_existing,
                dry_run=dry_run,
            )
        return stats

    def reset_item(self, name: str, media_kind: str = "music") -> int:
        """Delete all saved images for an item and clear candidate history (preserving blocklist)."""
        folder_name = sanitize_folder_name(name)
        if media_kind == "movie":
            item_dir = (self.config.output_dir / self.config.video_movies_subdir / folder_name).resolve()
            zip_name = self.config.movie_zip_name
            db_key = f"movie:{name}"
        elif media_kind == "tv":
            item_dir = (self.config.output_dir / self.config.video_tv_subdir / folder_name).resolve()
            zip_name = self.config.tv_zip_name
            db_key = f"tv:{name}"
        else:
            item_dir = (self.config.output_dir / folder_name).resolve()
            zip_name = self.config.rich_data_zip_name
            db_key = name

        root = self.config.output_dir.resolve()
        if root not in item_dir.parents:
            raise ValueError(f"Refusing to reset path outside output_dir: {item_dir}")

        deleted = 0
        for img_path in list_artist_image_files(item_dir):
            try:
                img_path.unlink()
                deleted += 1
            except FileNotFoundError:
                pass

        # Rebuild zip cleanly (keeping merged sources if any, or emptying stale zip)
        zip_path = item_dir / zip_name
        if zip_path.exists():
            build_item_rich_data_zip(self.config, self.db, name, media_kind, allow_empty=True)
        rebuild_dependent_zips(self.config, self.db, name, media_kind)

        if media_kind in {"movie", "tv"}:
            self.db.reset_video_history(db_key)
        else:
            self.db.reset_artist_history(name)

        logger.info(
            "[%s] Reset item for fresh curation: deleted %d image(s) (permanent blocklist preserved)",
            db_key,
            deleted,
        )
        return deleted

    def sync_single_item_rich_data(self, name: str, media_kind: str = "music") -> dict:
        """Rebuild an item's Rich Data zip (including merges) and sync to JRiver MCWS if enabled."""
        item_dir, _, zip_name, _ = resolve_item_paths(self.config, name, media_kind)
        had_zip = (item_dir / zip_name).exists()
        zip_path, zip_updated, total_images = build_item_rich_data_zip(
            self.config, self.db, name, media_kind, allow_empty=had_zip
        )

        result = {
            "zip_exists": zip_path is not None and zip_path.exists(),
            "zip_updated": zip_updated,
            "total_images": total_images,
            "mcws_synced": False,
            "mcws_linked": 0,
            "mcws_error": "",
        }
        if not self.config.enable_rich_data_sync or zip_path is None:
            return result

        stats = RunStats()
        try:
            if media_kind == "music":
                res = self._sync_artist_rich_data(
                    name,
                    stats=stats,
                    overwrite=self.config.rich_data_overwrite_existing,
                    dry_run=False,
                )
            else:
                discovered = (
                    self.jriver.discover_movies()
                    if media_kind == "movie"
                    else self.jriver.discover_tv_series()
                )
                name_low = name.strip().lower()
                target = next(
                    (
                        t
                        for t in discovered
                        if t.display_name.lower() == name_low or t.title.lower() == name_low
                    ),
                    None,
                )
                if target is None:
                    result["mcws_error"] = "No matching JRiver video files found to link."
                    return result
                res = self._sync_video_rich_data(
                    target,
                    stats=stats,
                    overwrite=self.config.rich_data_overwrite_existing,
                    dry_run=False,
                )
            if res is not None:
                result["mcws_synced"] = True
                result["mcws_linked"] = res.tracks_updated
        except Exception as exc:
            result["mcws_error"] = str(exc)
        return result

    def sync_rich_data(
        self,
        *,
        artists: list[str] | None = None,
        limit: int | None = None,
        overwrite: bool | None = None,
        dry_run: bool = False,
        media: str = "all",
    ) -> RunStats:
        """Package per-item image folders into Rich Data zips and link them in JRiver."""
        stats = RunStats()
        effective_overwrite = (
            self.config.rich_data_overwrite_existing if overwrite is None else overwrite
        )

        sync_music = (
            media == "music"
            or artists is not None
            or (media == "all" and self.config.enable_music_curation)
        )
        sync_movies = media in {"video", "movies"} or (
            media == "all" and artists is None and self.config.enable_video_curation and self.config.enable_movies
        )
        sync_tv = media in {"video", "tv"} or (
            media == "all" and artists is None and self.config.enable_video_curation and self.config.enable_tv_shows
        )
        sync_mvid = media in {"video", "music-videos"} or (
            media == "all" and artists is None and self.config.enable_video_curation and self.config.enable_music_videos
        )

        if sync_music:
            artist_list = artists if artists is not None else discover_artists(self.config)
            if limit is not None and limit > 0:
                artist_list = artist_list[:limit]
            stats.artists_seen += len(artist_list)

            logger.info(
                "Starting Music Rich Data sync for %d artist(s) (overwrite=%s, dry_run=%s)",
                len(artist_list),
                effective_overwrite,
                dry_run,
            )
            for artist_name in artist_list:
                self._sync_artist_rich_data(
                    artist_name,
                    stats=stats,
                    overwrite=effective_overwrite,
                    dry_run=dry_run,
                )

        if sync_movies or sync_tv:
            video_targets: list[VideoTarget] = []
            if sync_movies:
                video_targets.extend(self.jriver.discover_movies())
            if sync_tv:
                video_targets.extend(self.jriver.discover_tv_series())
            if limit is not None and limit > 0:
                video_targets = video_targets[:limit]
            stats.artists_seen += len(video_targets)
            for target in video_targets:
                self._sync_video_rich_data(
                    target,
                    stats=stats,
                    overwrite=effective_overwrite,
                    dry_run=dry_run,
                )

        if sync_mvid:
            self._sync_music_videos_rich_data(
                stats=stats,
                limit=limit,
                overwrite=effective_overwrite,
                dry_run=dry_run,
            )

        logger.info(
            "Rich Data sync complete: seen=%d synced=%d zips_updated=%d "
            "tracks_linked=%d tracks_skipped_existing=%d",
            stats.artists_seen,
            stats.rich_data_artists_synced,
            stats.rich_data_zips_updated,
            stats.rich_data_tracks_linked,
            stats.rich_data_tracks_skipped_existing,
        )
        return stats

    def _sync_artist_rich_data(
        self,
        artist_name: str,
        *,
        stats: RunStats,
        overwrite: bool,
        dry_run: bool,
    ) -> RichDataSyncResult | None:
        folder_name = sanitize_folder_name(artist_name)
        direct_count, merged_count = count_item_effective_images(
            self.config, self.db, artist_name, "music"
        )
        total_images = direct_count + merged_count
        if total_images == 0:
            return None

        zip_name = self.config.rich_data_zip_name
        if not dry_run:
            zip_path, was_updated, total_images = build_item_rich_data_zip(
                self.config, self.db, artist_name, "music"
            )
            if zip_path is None:
                return None
            if was_updated:
                stats.rich_data_zips_updated += 1
                logger.info(
                    "[%s] Updated Rich Data zip %s (%d image(s)%s)",
                    artist_name,
                    zip_path.name,
                    total_images,
                    f", incl. {merged_count} merged" if merged_count else "",
                )

        jriver_zip_path = join_jriver_path(
            self.config.jriver_rich_data_base_path, folder_name, zip_name
        )
        try:
            res = self.jriver.sync_artist_rich_data(
                artist_name,
                jriver_zip_path,
                overwrite_existing=overwrite,
                dry_run=dry_run,
            )
        except Exception as exc:
            logger.error("[%s] Rich Data sync failed: %s", artist_name, exc)
            return None

        stats.rich_data_artists_synced += 1
        stats.rich_data_tracks_linked += res.tracks_updated
        stats.rich_data_tracks_skipped_existing += res.tracks_skipped_existing

        if res.tracks_updated > 0 or res.tracks_skipped_existing > 0:
            prefix = "[DRY-RUN] " if dry_run else ""
            logger.info(
                "[%s] %sRich Data sync (zip_key=%s): linked=%d already=%d skipped_existing=%d total=%d",
                artist_name,
                prefix,
                res.zip_key,
                res.tracks_updated,
                res.tracks_already_linked,
                res.tracks_skipped_existing,
                res.tracks_total,
            )
        return res

    def _process_artist(
        self,
        artist_name: str,
        *,
        stats: RunStats,
        force: bool,
        dry_run: bool,
        missing_only: bool = False,
    ) -> bool:
        folder_name = sanitize_folder_name(artist_name)
        artist_dir = self.config.output_dir / folder_name
        existing_files = list_artist_image_files(artist_dir)
        existing_count = len(existing_files)

        if missing_only and existing_count > 0:
            stats.artists_skipped += 1
            return False

        existing_rec = self.db.get_artist(artist_name)
        if not force:
            if existing_count >= self.config.target_images_per_artist:
                stats.artists_skipped += 1
                self.db.upsert_artist(
                    artist_name, folder_name, saved_count=existing_count, mark_checked=False
                )
                return False
            if self.db.should_skip_artist(
                artist_name,
                target_count=self.config.target_images_per_artist,
                recheck_days=self.config.recheck_days,
            ):
                stats.artists_skipped += 1
                return False

        needed = max(0, self.config.target_images_per_artist - existing_count)
        if needed == 0:
            stats.artists_skipped += 1
            return False

        _, existing_phashes = scan_existing_artist_images(artist_dir)

        stats.artists_processed += 1
        logger.info(
            "[%s] Need %d more image(s) (currently %d on disk)...",
            artist_name,
            needed,
            existing_count,
        )

        known_mbid = existing_rec.mbid if existing_rec else None
        identity, candidates = self.aggregator.fetch_for_artist(artist_name, known_mbid=known_mbid)
        self.db.upsert_artist(
            artist_name,
            folder_name,
            mbid=identity.mbid,
            saved_count=existing_count,
            mark_checked=False,
        )

        if not candidates:
            logger.info(
                "[%s] No image candidates found (mbid=%s, mb_failed=%s).",
                artist_name,
                identity.mbid,
                identity.mb_failed,
            )
            if not dry_run and not identity.mb_failed:
                self.db.upsert_artist(
                    artist_name,
                    folder_name,
                    mbid=identity.mbid,
                    saved_count=existing_count,
                    mark_checked=True,
                )
            return True

        # Combine disk phashes with DB saved phashes + user-blocked phashes for deduplication
        blocked_phashes = self.db.get_blocked_phashes(artist_name)
        known_phashes = list(
            dict.fromkeys(existing_phashes + self.db.get_saved_phashes(artist_name))
        )
        accepted_pool: list[_ScoredCandidate] = []
        inspected_count = 0

        for cand in candidates:
            if inspected_count >= self.config.max_candidates_to_inspect:
                break
            # Stop inspecting extra candidates once we have a comfortable buffer of winners
            if len(accepted_pool) >= needed + 2:
                break
            # User-blocked URLs are NEVER re-downloaded, even under --force
            if self.db.is_url_blocked(cand.url):
                logger.debug("[%s] Skipping user-blocklisted URL: %s", artist_name, cand.url)
                continue
            # Only use relaxed fallback candidates (e.g. square Deezer / mid-res Discogs) for sparse artists
            if cand.is_fallback and (existing_count + len(accepted_pool)) >= self.config.fallback_min_images:
                continue
            if not force and self.db.has_seen_url(cand.url):
                continue

            inspected_count += 1
            try:
                raw_bytes = download_image_bytes(cand.url, self.aggregator.session, self.config)
            except Exception as exc:
                stats.download_errors += 1
                logger.debug("[%s] Download failed (%s): %s", artist_name, cand.url, exc)
                if not dry_run:
                    self.db.record_candidate(
                        url=cand.url,
                        artist_name=artist_name,
                        source=cand.source,
                        status="download_error",
                        reason=str(exc)[:300],
                    )
                continue

            inspected, reject_reason = inspect_image(
                raw_bytes, self.config, relaxed=cand.is_fallback
            )
            if inspected is None:
                stats.candidates_rejected_tech += 1
                logger.debug("[%s] Tech reject (%s): %s", artist_name, cand.source, reject_reason)
                if not dry_run:
                    self.db.record_candidate(
                        url=cand.url,
                        artist_name=artist_name,
                        source=cand.source,
                        status="rejected_tech",
                        reason=reject_reason,
                    )
                continue

            if is_duplicate_phash(
                inspected.phash, blocked_phashes, max_distance=self.config.phash_max_distance
            ):
                stats.candidates_rejected_dup += 1
                logger.info(
                    "[%s] Blocked pHash match rejected (%s)", artist_name, cand.url
                )
                if not dry_run:
                    self.db.record_candidate(
                        url=cand.url,
                        artist_name=artist_name,
                        source=cand.source,
                        status="blocked_user",
                        width=inspected.width,
                        height=inspected.height,
                        phash=inspected.phash,
                        reason="matches user-blocklisted image pHash",
                    )
                continue

            if is_duplicate_phash(
                inspected.phash, known_phashes, max_distance=self.config.phash_max_distance
            ):
                stats.candidates_rejected_dup += 1
                logger.debug("[%s] Duplicate pHash rejected (%s)", artist_name, cand.url)
                if not dry_run:
                    self.db.record_candidate(
                        url=cand.url,
                        artist_name=artist_name,
                        source=cand.source,
                        status="rejected_dup",
                        width=inspected.width,
                        height=inspected.height,
                        phash=inspected.phash,
                        reason="near-duplicate perceptual hash",
                    )
                continue

            verdict: CurationVerdict | None = None
            if self.ai is not None:
                try:
                    verdict = self.ai.evaluate(
                        inspected.image,
                        artist_name,
                        cand.source,
                        allow_square=cand.is_fallback,
                    )
                except Exception as exc:
                    logger.warning(
                        "[%s] Ollama evaluation failed for %s: %s (skipping candidate)",
                        artist_name,
                        cand.url,
                        exc,
                    )
                    continue

                if not verdict.is_accepted(self.config.min_ai_quality_score):
                    stats.candidates_rejected_ai += 1
                    logger.info(
                        "[%s] AI rejected (%s, score=%d, rel=%s, wm=%s, text=%s): %s",
                        artist_name,
                        cand.source,
                        verdict.quality_score,
                        verdict.is_relevant,
                        verdict.has_watermark,
                        verdict.has_heavy_text,
                        verdict.reason,
                    )
                    if not dry_run:
                        self.db.record_candidate(
                            url=cand.url,
                            artist_name=artist_name,
                            source=cand.source,
                            status="rejected_ai",
                            width=inspected.width,
                            height=inspected.height,
                            phash=inspected.phash,
                            ai_relevant=verdict.is_relevant,
                            ai_watermark=verdict.has_watermark,
                            ai_score=verdict.quality_score,
                            reason=verdict.reason,
                        )
                    continue

            known_phashes.append(inspected.phash)
            accepted_pool.append(
                _ScoredCandidate(candidate=cand, inspected=inspected, verdict=verdict)
            )

        # Rank winners: strict widescreen ahead of fallback, then AI score, source priority, pixel count
        accepted_pool.sort(
            key=lambda item: (
                not item.candidate.is_fallback,
                item.verdict.quality_score if item.verdict else 7,
                item.candidate.priority,
                item.inspected.width * item.inspected.height,
            ),
            reverse=True,
        )
        winners = accepted_pool[:needed]

        saved_now = 0
        for item in winners:
            score = item.verdict.quality_score if item.verdict else None
            reason = item.verdict.reason if item.verdict else "accepted (AI disabled)"
            if dry_run:
                logger.info(
                    "[%s] [DRY-RUN] Would save %dx%d from %s (score=%s, fallback=%s): %s",
                    artist_name,
                    item.inspected.width,
                    item.inspected.height,
                    item.candidate.source,
                    score,
                    item.candidate.is_fallback,
                    reason,
                )
                saved_now += 1
                continue

            dest = next_image_path(artist_dir, item.candidate.source)
            out_w, out_h = save_curated_jpeg(
                item.inspected.image,
                dest,
                artist_name=artist_name,
                source=item.candidate.source,
                config=self.config,
            )
            self.db.record_candidate(
                url=item.candidate.url,
                artist_name=artist_name,
                source=item.candidate.source,
                status="saved",
                width=out_w,
                height=out_h,
                phash=item.inspected.phash,
                ai_relevant=item.verdict.is_relevant if item.verdict else None,
                ai_watermark=item.verdict.has_watermark if item.verdict else None,
                ai_score=score,
                reason=reason,
                local_path=str(dest),
            )
            saved_now += 1
            stats.images_saved += 1
            logger.info(
                "[%s] Saved %s (%dx%d, %s, score=%s)",
                artist_name,
                dest.name,
                out_w,
                out_h,
                item.candidate.source,
                score,
            )

        if not dry_run:
            self.db.upsert_artist(
                artist_name,
                folder_name,
                mbid=identity.mbid,
                saved_count=existing_count + saved_now,
                mark_checked=True,
            )
            if saved_now > 0:
                rebuild_dependent_zips(self.config, self.db, artist_name, "music")
        return True

    def _video_paths(self, target: VideoTarget) -> tuple[str, str, str]:
        """Return (subdir, safe_folder, zip_name) for a VideoTarget."""
        subdir = (
            self.config.video_movies_subdir
            if target.media_kind == "movie"
            else self.config.video_tv_subdir
        )
        safe_folder = sanitize_folder_name(target.display_name)
        zip_name = (
            self.config.movie_zip_name if target.media_kind == "movie" else self.config.tv_zip_name
        )
        return subdir, safe_folder, zip_name

    def _process_video_target(
        self,
        target: VideoTarget,
        *,
        stats: RunStats,
        force: bool,
        dry_run: bool,
        missing_only: bool = False,
    ) -> bool:
        subdir, safe_folder, _zip_name = self._video_paths(target)
        folder_rel = f"{subdir}/{safe_folder}"
        item_dir = self.config.output_dir / subdir / safe_folder
        existing_files = list_artist_image_files(item_dir)
        existing_count = len(existing_files)
        target_count = self.config.target_images_per_video

        if missing_only and existing_count > 0:
            stats.artists_skipped += 1
            return False

        existing_rec = self.db.get_video_item(target.item_key)
        if not force:
            if existing_count >= target_count:
                stats.artists_skipped += 1
                self.db.upsert_video_item(
                    item_key=target.item_key,
                    media_kind=target.media_kind,
                    title=target.title,
                    year=target.year,
                    folder_rel=folder_rel,
                    saved_count=existing_count,
                    mark_checked=False,
                )
                return False
            if self.db.should_skip_video(
                target.item_key,
                target_count=target_count,
                recheck_days=self.config.recheck_days,
            ):
                stats.artists_skipped += 1
                return False

        needed = max(0, target_count - existing_count)
        if needed == 0:
            stats.artists_skipped += 1
            return False

        if existing_rec:
            target.tmdb_id = target.tmdb_id or existing_rec.tmdb_id
            target.tvdb_id = target.tvdb_id or existing_rec.tvdb_id
            target.imdb_id = target.imdb_id or existing_rec.imdb_id

        _, existing_phashes = scan_existing_artist_images(item_dir)
        stats.artists_processed += 1
        label = target.display_name
        logger.info(
            "[%s:%s] Need %d more backdrop(s) (currently %d on disk)...",
            target.media_kind,
            label,
            needed,
            existing_count,
        )

        identity, candidates = self.video_aggregator.fetch_for_video(target)
        self.db.upsert_video_item(
            item_key=target.item_key,
            media_kind=target.media_kind,
            title=target.title,
            year=target.year,
            tmdb_id=identity.tmdb_id,
            tvdb_id=identity.tvdb_id,
            imdb_id=identity.imdb_id,
            folder_rel=folder_rel,
            saved_count=existing_count,
            mark_checked=False,
        )

        if not candidates:
            logger.info(
                "[%s:%s] No backdrop candidates found (tmdb=%s, tvdb=%s).",
                target.media_kind,
                label,
                identity.tmdb_id,
                identity.tvdb_id,
            )
            if not dry_run:
                self.db.upsert_video_item(
                    item_key=target.item_key,
                    media_kind=target.media_kind,
                    title=target.title,
                    year=target.year,
                    tmdb_id=identity.tmdb_id,
                    tvdb_id=identity.tvdb_id,
                    imdb_id=identity.imdb_id,
                    folder_rel=folder_rel,
                    saved_count=existing_count,
                    mark_checked=True,
                )
            return True

        blocked_phashes = self.db.get_blocked_phashes(target.item_key)
        known_phashes = list(
            dict.fromkeys(existing_phashes + self.db.get_saved_video_phashes(target.item_key))
        )
        accepted_pool: list[_ScoredCandidate] = []
        inspected_count = 0

        for cand in candidates:
            if inspected_count >= self.config.max_candidates_to_inspect:
                break
            if len(accepted_pool) >= needed + 2:
                break
            if self.db.is_url_blocked(cand.url):
                continue
            if cand.is_fallback and (existing_count + len(accepted_pool)) >= self.config.fallback_min_images:
                continue
            if not force and self.db.has_seen_video_url(cand.url):
                continue

            inspected_count += 1
            try:
                raw_bytes = download_image_bytes(
                    cand.url, self.video_aggregator.session, self.config
                )
            except Exception as exc:
                stats.download_errors += 1
                if not dry_run:
                    self.db.record_video_candidate(
                        url=cand.url,
                        item_key=target.item_key,
                        source=cand.source,
                        status="download_error",
                        reason=str(exc)[:300],
                    )
                continue

            inspected, reject_reason = inspect_image(
                raw_bytes, self.config, relaxed=cand.is_fallback
            )
            if inspected is None:
                stats.candidates_rejected_tech += 1
                if not dry_run:
                    self.db.record_video_candidate(
                        url=cand.url,
                        item_key=target.item_key,
                        source=cand.source,
                        status="rejected_tech",
                        reason=reject_reason,
                    )
                continue

            if is_duplicate_phash(
                inspected.phash, blocked_phashes, max_distance=self.config.phash_max_distance
            ):
                stats.candidates_rejected_dup += 1
                if not dry_run:
                    self.db.record_video_candidate(
                        url=cand.url,
                        item_key=target.item_key,
                        source=cand.source,
                        status="blocked_user",
                        width=inspected.width,
                        height=inspected.height,
                        phash=inspected.phash,
                        reason="matches user-blocklisted image pHash",
                    )
                continue

            if is_duplicate_phash(
                inspected.phash, known_phashes, max_distance=self.config.phash_max_distance
            ):
                stats.candidates_rejected_dup += 1
                if not dry_run:
                    self.db.record_video_candidate(
                        url=cand.url,
                        item_key=target.item_key,
                        source=cand.source,
                        status="rejected_dup",
                        width=inspected.width,
                        height=inspected.height,
                        phash=inspected.phash,
                        reason="near-duplicate perceptual hash",
                    )
                continue

            verdict: CurationVerdict | None = None
            if self.ai is not None:
                try:
                    verdict = self.ai.evaluate_video(
                        inspected.image, target.title, target.media_kind, target.year
                    )
                except Exception as exc:
                    logger.warning(
                        "[%s:%s] Ollama video evaluation failed for %s: %s",
                        target.media_kind,
                        label,
                        cand.url,
                        exc,
                    )
                    continue

                if not verdict.is_accepted(self.config.min_ai_quality_score):
                    stats.candidates_rejected_ai += 1
                    logger.info(
                        "[%s:%s] AI rejected (%s, score=%d): %s",
                        target.media_kind,
                        label,
                        cand.source,
                        verdict.quality_score,
                        verdict.reason,
                    )
                    if not dry_run:
                        self.db.record_video_candidate(
                            url=cand.url,
                            item_key=target.item_key,
                            source=cand.source,
                            status="rejected_ai",
                            width=inspected.width,
                            height=inspected.height,
                            phash=inspected.phash,
                            ai_relevant=verdict.is_relevant,
                            ai_watermark=verdict.has_watermark,
                            ai_score=verdict.quality_score,
                            reason=verdict.reason,
                        )
                    continue

            known_phashes.append(inspected.phash)
            accepted_pool.append(
                _ScoredCandidate(candidate=cand, inspected=inspected, verdict=verdict)
            )

        accepted_pool.sort(
            key=lambda item: (
                not item.candidate.is_fallback,
                item.verdict.quality_score if item.verdict else 7,
                item.candidate.priority,
                item.inspected.width * item.inspected.height,
            ),
            reverse=True,
        )
        winners = accepted_pool[:needed]

        saved_now = 0
        for item in winners:
            score = item.verdict.quality_score if item.verdict else None
            reason = item.verdict.reason if item.verdict else "accepted (AI disabled)"
            if dry_run:
                logger.info(
                    "[%s:%s] [DRY-RUN] Would save %dx%d from %s (score=%s): %s",
                    target.media_kind,
                    label,
                    item.inspected.width,
                    item.inspected.height,
                    item.candidate.source,
                    score,
                    reason,
                )
                saved_now += 1
                continue

            dest = next_image_path(item_dir, item.candidate.source)
            out_w, out_h = save_curated_jpeg(
                item.inspected.image,
                dest,
                artist_name=label,
                source=item.candidate.source,
                config=self.config,
            )
            self.db.record_video_candidate(
                url=item.candidate.url,
                item_key=target.item_key,
                source=item.candidate.source,
                status="saved",
                width=out_w,
                height=out_h,
                phash=item.inspected.phash,
                ai_relevant=item.verdict.is_relevant if item.verdict else None,
                ai_watermark=item.verdict.has_watermark if item.verdict else None,
                ai_score=score,
                reason=reason,
                local_path=str(dest),
            )
            saved_now += 1
            stats.images_saved += 1
            logger.info(
                "[%s:%s] Saved %s (%dx%d, %s, score=%s)",
                target.media_kind,
                label,
                dest.name,
                out_w,
                out_h,
                item.candidate.source,
                score,
            )

        if not dry_run:
            self.db.upsert_video_item(
                item_key=target.item_key,
                media_kind=target.media_kind,
                title=target.title,
                year=target.year,
                tmdb_id=identity.tmdb_id,
                tvdb_id=identity.tvdb_id,
                imdb_id=identity.imdb_id,
                folder_rel=folder_rel,
                saved_count=existing_count + saved_now,
                mark_checked=True,
            )
            if saved_now > 0:
                rebuild_dependent_zips(
                    self.config, self.db, target.display_name, target.media_kind
                )
        return True

    def _sync_video_rich_data(
        self,
        target: VideoTarget,
        *,
        stats: RunStats,
        overwrite: bool,
        dry_run: bool,
    ) -> RichDataSyncResult | None:
        subdir, safe_folder, zip_name = self._video_paths(target)
        direct_count, merged_count = count_item_effective_images(
            self.config, self.db, target.display_name, target.media_kind
        )
        total_images = direct_count + merged_count
        if total_images == 0:
            return None

        if not dry_run:
            zip_path, was_updated, total_images = build_item_rich_data_zip(
                self.config, self.db, target.display_name, target.media_kind
            )
            if zip_path is None:
                return None
            if was_updated:
                stats.rich_data_zips_updated += 1
                logger.info(
                    "[%s:%s] Updated Rich Data zip %s (%d image(s)%s)",
                    target.media_kind,
                    target.display_name,
                    zip_path.name,
                    total_images,
                    f", incl. {merged_count} merged" if merged_count else "",
                )

        jriver_zip_path = join_jriver_path(
            self.config.jriver_rich_data_base_path, subdir, safe_folder, zip_name
        )
        try:
            res = self.jriver.sync_tracks_rich_data(
                target.item_key,
                target.tracks,
                jriver_zip_path,
                overwrite_existing=overwrite,
                dry_run=dry_run,
            )
        except Exception as exc:
            logger.error("[%s:%s] Rich Data sync failed: %s", target.media_kind, target.display_name, exc)
            return None

        stats.rich_data_artists_synced += 1
        stats.rich_data_tracks_linked += res.tracks_updated
        stats.rich_data_tracks_skipped_existing += res.tracks_skipped_existing
        if res.tracks_updated > 0 or res.tracks_skipped_existing > 0:
            prefix = "[DRY-RUN] " if dry_run else ""
            logger.info(
                "[%s:%s] %sRich Data sync (zip_key=%s): linked=%d already=%d skipped_existing=%d total=%d",
                target.media_kind,
                target.display_name,
                prefix,
                res.zip_key,
                res.tracks_updated,
                res.tracks_already_linked,
                res.tracks_skipped_existing,
                res.tracks_total,
            )
        return res

    def _sync_music_videos_rich_data(
        self,
        *,
        stats: RunStats,
        limit: int | None,
        overwrite: bool,
        dry_run: bool,
    ) -> None:
        """Link JRiver Music Videos directly to their matching music artist's artist_images.zip."""
        by_artist = self.jriver.discover_music_videos()
        items = list(by_artist.items())
        if limit is not None and limit > 0:
            items = items[:limit]

        zip_name = self.config.rich_data_zip_name
        for artist_name, tracks in items:
            folder_name = sanitize_folder_name(artist_name)
            direct_count, merged_count = count_item_effective_images(
                self.config, self.db, artist_name, "music"
            )
            if direct_count + merged_count == 0:
                continue
            if not dry_run:
                zip_path, was_updated, _ = build_item_rich_data_zip(
                    self.config, self.db, artist_name, "music"
                )
                if zip_path is None:
                    continue
                if was_updated:
                    stats.rich_data_zips_updated += 1

            jriver_zip_path = join_jriver_path(
                self.config.jriver_rich_data_base_path, folder_name, zip_name
            )
            try:
                res = self.jriver.sync_tracks_rich_data(
                    f"music_video:{artist_name}",
                    tracks,
                    jriver_zip_path,
                    overwrite_existing=overwrite,
                    dry_run=dry_run,
                )
            except Exception as exc:
                logger.error("[music-video:%s] Rich Data sync failed: %s", artist_name, exc)
                continue

            stats.rich_data_artists_synced += 1
            stats.rich_data_tracks_linked += res.tracks_updated
            stats.rich_data_tracks_skipped_existing += res.tracks_skipped_existing
            if res.tracks_updated > 0:
                prefix = "[DRY-RUN] " if dry_run else ""
                logger.info(
                    "[music-video:%s] %sLinked %d music video(s) to artist zip_key=%s",
                    artist_name,
                    prefix,
                    res.tracks_updated,
                    res.zip_key,
                )

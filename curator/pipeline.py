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
from .sources import CandidateAggregator, ImageCandidate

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
    ) -> RunStats:
        stats = RunStats()
        artist_list = artists if artists is not None else discover_artists(self.config)
        if limit is not None and limit > 0:
            artist_list = artist_list[:limit]
        stats.artists_seen = len(artist_list)

        logger.info(
            "Starting curation run for %d artist(s) (ai=%s, target=%d, dry_run=%s, missing_only=%s)",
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

        if (
            not dry_run
            and stats.images_saved > 0
            and self.config.jriver_trigger_import
            and self.config.jriver_import_path
        ):
            self.jriver.trigger_import(self.config.jriver_import_path)

        logger.info(
            "Run complete: seen=%d processed=%d skipped=%d saved=%d "
            "(rejected: tech=%d dup=%d ai=%d errors=%d; rich_data: artists=%d zips=%d linked=%d skipped_existing=%d)",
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

    def sync_rich_data(
        self,
        *,
        artists: list[str] | None = None,
        limit: int | None = None,
        overwrite: bool | None = None,
        dry_run: bool = False,
    ) -> RunStats:
        """Package per-artist image folders into Rich Data zips and link them in JRiver."""
        stats = RunStats()
        artist_list = artists if artists is not None else discover_artists(self.config)
        if limit is not None and limit > 0:
            artist_list = artist_list[:limit]
        stats.artists_seen = len(artist_list)

        effective_overwrite = (
            self.config.rich_data_overwrite_existing if overwrite is None else overwrite
        )
        logger.info(
            "Starting Rich Data sync for %d artist(s) (overwrite=%s, dry_run=%s)",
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
        artist_dir = self.config.output_dir / folder_name
        existing_files = list_artist_image_files(artist_dir)
        if not existing_files:
            return None

        zip_name = self.config.rich_data_zip_name
        if not dry_run:
            zip_path, was_updated = build_artist_rich_data_zip(artist_dir, zip_name)
            if zip_path is None:
                return None
            if was_updated:
                stats.rich_data_zips_updated += 1
                logger.info(
                    "[%s] Updated Rich Data zip %s (%d image(s))",
                    artist_name,
                    zip_path.name,
                    len(existing_files),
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
        return True

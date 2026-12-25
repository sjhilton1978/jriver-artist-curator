"""Command-line interface for JRiver Artist Image Curator."""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import threading

from collections import Counter

from dotenv import load_dotenv

from .ai_curator import OllamaCurator
from .config import Config
from .db import StateDB
from .jobs import JobManager
from .jriver import JRiverClient, discover_artists
from .pipeline import CurationPipeline, RunStats
from .settings_store import load_effective_config
from .sources import CandidateAggregator
from .video_sources import VideoCandidateAggregator, VideoTarget
from .web_ui import start_web_ui_background


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _cmd_run(args: argparse.Namespace, config: Config) -> int:
    effective = load_effective_config(config)
    pipeline = CurationPipeline(effective)
    try:
        artists = [args.artist] if args.artist else None
        pipeline.run(
            artists=artists,
            limit=args.limit,
            force=args.force,
            dry_run=args.dry_run,
            missing_only=args.missing_only,
            media=args.media,
        )
        return 0
    finally:
        pipeline.close()


def _cmd_daemon(args: argparse.Namespace, config: Config) -> int:
    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame: object) -> None:
        logging.getLogger(__name__).info("Received signal %d; shutting down cleanly...", signum)
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    logger = logging.getLogger(__name__)
    effective_init = load_effective_config(config)
    logger.info("Starting daemon mode (interval=%.2f hours)", effective_init.schedule_interval_hours)

    job_manager = JobManager(config)
    web_server = (
        start_web_ui_background(config, job_manager=job_manager) if config.enable_web_ui else None
    )

    try:
        while not stop_event.is_set():
            def _scheduled_pass(effective_cfg: Config) -> RunStats:
                pipeline = CurationPipeline(effective_cfg)
                try:
                    return pipeline.run(limit=args.limit, force=False, dry_run=False)
                finally:
                    pipeline.close()

            started = job_manager.run_blocking(
                "scheduled_run", "Scheduled curation pass", _scheduled_pass
            )
            if not started:
                logger.info("Skipping scheduled pass because another job is already running.")

            effective_now = load_effective_config(config)
            interval_seconds = max(60.0, effective_now.schedule_interval_hours * 3600.0)
            logger.info("Sleeping %.2f hours until next run...", effective_now.schedule_interval_hours)
            stop_event.wait(timeout=interval_seconds)
    finally:
        if web_server is not None:
            web_server.shutdown()
            web_server.server_close()

    return 0


def _cmd_web(_args: argparse.Namespace, config: Config) -> int:
    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame: object) -> None:
        logging.getLogger(__name__).info("Received signal %d; shutting down Web UI...", signum)
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    server = start_web_ui_background(config)
    try:
        stop_event.wait()
    finally:
        server.shutdown()
        server.server_close()
    return 0


def _cmd_sync_rich_data(args: argparse.Namespace, config: Config) -> int:
    effective = load_effective_config(config)
    pipeline = CurationPipeline(effective)
    try:
        artists = [args.artist] if args.artist else None
        overwrite = True if args.overwrite else None
        pipeline.sync_rich_data(
            artists=artists,
            limit=args.limit,
            overwrite=overwrite,
            dry_run=args.dry_run,
            media=args.media,
        )
        return 0
    finally:
        pipeline.close()


def _cmd_status(_args: argparse.Namespace, config: Config) -> int:
    db = StateDB(config.state_db)
    try:
        print(json.dumps(db.get_summary(), indent=2))
        return 0
    finally:
        db.close()


def _cmd_test_jriver(_args: argparse.Namespace, config: Config) -> int:
    config = load_effective_config(config)
    if config.artist_source in {"jriver", "both"} or config.enable_video_curation:
        client = JRiverClient(config)
        info = client.ping()
        print("JRiver MCWS Alive:", json.dumps(info, indent=2))
    if config.enable_music_curation:
        artists = discover_artists(config)
        print(f"Discovered {len(artists)} artists (source={config.artist_source}). Sample:")
        for name in artists[:15]:
            print(f"  - {name}")
    else:
        print("Music curation disabled (ENABLE_MUSIC_CURATION=false).")
    if config.enable_video_curation:
        client = JRiverClient(config)
        if config.enable_movies:
            movies = client.discover_movies()
            print(f"Discovered {len(movies)} movies. Sample:")
            for m in movies[:10]:
                print(f"  - {m.display_name}")
        if config.enable_tv_shows:
            shows = client.discover_tv_series()
            print(f"Discovered {len(shows)} TV series. Sample:")
            for s in shows[:10]:
                print(f"  - {s.title} ({len(s.tracks)} episodes)")
        if config.enable_music_videos:
            mv = client.discover_music_videos()
            print(f"Discovered {len(mv)} music video artist(s).")
    return 0


def _cmd_test_ollama(_args: argparse.Namespace, config: Config) -> int:
    config = load_effective_config(config)
    curator = OllamaCurator(config)
    found, models = curator.check_health()
    print(f"Ollama host: {config.ollama_host}")
    print(f"Configured model: {config.ollama_model} (installed={found})")
    print("Available models:")
    for model in models:
        print(f"  - {model}")
    return 0 if found else 1


def _cmd_test_sources(args: argparse.Namespace, config: Config) -> int:
    if args.media in {"movie", "tv"}:
        vagg = VideoCandidateAggregator(config)
        target = VideoTarget(media_kind=args.media, title=args.artist, year=args.year)
        identity, candidates = vagg.fetch_for_video(target, force_keyword_fallbacks=args.all)
        counts = Counter(c.source for c in candidates)
        print(
            json.dumps(
                {
                    "media_kind": identity.media_kind,
                    "title": identity.title,
                    "year": identity.year,
                    "tmdb_id": identity.tmdb_id,
                    "tvdb_id": identity.tvdb_id,
                    "imdb_id": identity.imdb_id,
                    "total_candidates": len(candidates),
                    "by_source": dict(counts),
                },
                indent=2,
            )
        )
    else:
        agg = CandidateAggregator(config)
        identity, candidates = agg.fetch_for_artist(
            args.artist,
            force_keyword_fallbacks=args.all,
        )
        counts = Counter(c.source for c in candidates)
        print(
            json.dumps(
                {
                    "artist": identity.name,
                    "mbid": identity.mbid,
                    "wikidata_id": identity.wikidata_id,
                    "discogs_id": identity.discogs_id,
                    "bandcamp_url": identity.bandcamp_url,
                    "total_candidates": len(candidates),
                    "by_source": dict(counts),
                },
                indent=2,
            )
        )
    for cand in candidates[:20]:
        tier = "fallback" if cand.is_fallback else "strict"
        dims = f"{cand.width_hint}x{cand.height_hint}" if cand.width_hint and cand.height_hint else "unknown"
        print(f"  [{cand.source:10s} | {tier:8s} | {dims:>10s}] {cand.url}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jriver-artist-curator",
        description="Locally hosted AI-curated artist slideshow image fetcher for JRiver.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run a single curation pass.")
    p_run.add_argument("--artist", help="Curate a single specific artist name.")
    p_run.add_argument("--limit", type=int, default=None, help="Max artists to process in this run.")
    p_run.add_argument(
        "--force", action="store_true", help="Ignore recheck window and already-seen candidate URLs."
    )
    p_run.add_argument(
        "--dry-run", action="store_true", help="Evaluate candidates without writing files or DB."
    )
    p_run.add_argument(
        "--missing-only",
        action="store_true",
        help="Only process items that currently have 0 images on disk.",
    )
    p_run.add_argument(
        "--media",
        choices=["all", "music", "video", "movies", "tv", "music-videos"],
        default="all",
        help="Select media types to curate (default: all, respecting ENABLE_MUSIC_CURATION and ENABLE_VIDEO_CURATION).",
    )
    p_run.set_defaults(func=_cmd_run)

    p_daemon = sub.add_parser("daemon", help="Run continuously on SCHEDULE_INTERVAL_HOURS (plus Web UI).")
    p_daemon.add_argument("--limit", type=int, default=None, help="Optional cap per scheduled pass.")
    p_daemon.set_defaults(func=_cmd_daemon)

    p_web = sub.add_parser("web", help="Run only the local Web Review UI server.")
    p_web.set_defaults(func=_cmd_web)

    p_rd = sub.add_parser(
        "sync-rich-data",
        help="Zip existing per-artist image folders and link them as JRiver Rich Data via MCWS.",
    )
    p_rd.add_argument("--artist", help="Sync Rich Data for a single specific artist name.")
    p_rd.add_argument("--limit", type=int, default=None, help="Max artists to sync.")
    p_rd.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing Rich Data links on tracks (by default existing links are preserved).",
    )
    p_rd.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be synced without creating zips or modifying JRiver.",
    )
    p_rd.add_argument(
        "--media",
        choices=["all", "music", "video", "movies", "tv", "music-videos"],
        default="all",
        help="Select media types to sync Rich Data for.",
    )
    p_rd.set_defaults(func=_cmd_sync_rich_data)

    p_status = sub.add_parser("status", help="Show SQLite curation statistics.")
    p_status.set_defaults(func=_cmd_status)

    p_jr = sub.add_parser("test-jriver", help="Verify JRiver MCWS / music folder discovery.")
    p_jr.set_defaults(func=_cmd_test_jriver)

    p_ol = sub.add_parser("test-ollama", help="Verify connectivity to Ollama and vision model.")
    p_ol.set_defaults(func=_cmd_test_ollama)

    p_src = sub.add_parser(
        "test-sources",
        help="Inspect image candidates found per source for a single artist, movie, or TV show.",
    )
    p_src.add_argument("--artist", "--title", dest="artist", required=True, help="Artist, movie, or TV series name.")
    p_src.add_argument(
        "--media",
        choices=["music", "movie", "tv"],
        default="music",
        help="Media type to query (default: music).",
    )
    p_src.add_argument("--year", default=None, help="Optional release year for movie lookups.")
    p_src.add_argument(
        "--all",
        action="store_true",
        help="Force keyword fallbacks (Openverse / SearXNG) even if structured sources returned plenty.",
    )
    p_src.set_defaults(func=_cmd_test_sources)

    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    config = Config.from_env()
    _configure_logging(config.log_level)
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args, config))


if __name__ == "__main__":
    sys.exit(main())

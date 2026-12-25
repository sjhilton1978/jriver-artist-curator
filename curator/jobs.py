"""Background job runner and live log buffer shared between daemon and Web UI."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Callable

from .config import Config
from .pipeline import CurationPipeline, RunStats
from .settings_store import load_effective_config

logger = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class _RingLogHandler(logging.Handler):
    def __init__(self, buf: deque[str], lock: threading.Lock) -> None:
        super().__init__(level=logging.INFO)
        self._buf = buf
        self._lock = lock
        self.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
        )

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
        except Exception:
            return
        with self._lock:
            self._buf.append(msg)


class JobManager:
    """Ensures at most one curation/sync job runs at a time and exposes live status."""

    def __init__(self, base_config: Config) -> None:
        self.base_config = base_config
        self._lock = threading.Lock()
        self._running = False
        self._job_id = 0
        self._action = ""
        self._description = ""
        self._started_mono: float | None = None
        self._started_at: str | None = None
        self._finished_at: str | None = None
        self._last_elapsed: float | None = None
        self._result: dict[str, Any] | None = None
        self._error: str | None = None
        self._logs: deque[str] = deque(maxlen=120)

    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def status(self) -> dict[str, Any]:
        with self._lock:
            elapsed: float | None
            if self._running and self._started_mono is not None:
                elapsed = round(time.monotonic() - self._started_mono, 1)
            else:
                elapsed = self._last_elapsed
            return {
                "running": self._running,
                "job_id": self._job_id,
                "action": self._action,
                "description": self._description,
                "started_at": self._started_at,
                "finished_at": self._finished_at,
                "elapsed_seconds": elapsed,
                "result": self._result,
                "error": self._error,
                "logs": list(self._logs),
            }

    def _begin(self, action: str, description: str) -> int | None:
        with self._lock:
            if self._running:
                return None
            self._running = True
            self._job_id += 1
            self._action = action
            self._description = description
            self._started_mono = time.monotonic()
            self._started_at = _utc_now()
            self._finished_at = None
            self._last_elapsed = None
            self._result = None
            self._error = None
            self._logs.clear()
            return self._job_id

    def _execute(self, fn: Callable[[Config], RunStats]) -> None:
        curator_logger = logging.getLogger("curator")
        prev_level = curator_logger.level
        if curator_logger.getEffectiveLevel() > logging.INFO:
            curator_logger.setLevel(logging.INFO)
        handler = _RingLogHandler(self._logs, self._lock)
        curator_logger.addHandler(handler)
        result_dict: dict[str, Any] | None = None
        error_msg: str | None = None
        try:
            effective = load_effective_config(self.base_config)
            stats = fn(effective)
            result_dict = asdict(stats)
        except Exception as exc:
            logger.exception("Background job '%s' failed", self._action)
            error_msg = str(exc)
        finally:
            curator_logger.removeHandler(handler)
            curator_logger.setLevel(prev_level)
            with self._lock:
                self._running = False
                self._finished_at = _utc_now()
                if self._started_mono is not None:
                    self._last_elapsed = round(time.monotonic() - self._started_mono, 1)
                self._result = result_dict
                self._error = error_msg

    def run_blocking(
        self, action: str, description: str, fn: Callable[[Config], RunStats]
    ) -> bool:
        """Acquire the job slot and run synchronously (used by daemon scheduled passes)."""
        if self._begin(action, description) is None:
            return False
        self._execute(fn)
        return True

    def start_background(
        self, action: str, description: str, fn: Callable[[Config], RunStats]
    ) -> tuple[bool, dict[str, Any]]:
        """Start a job on a daemon thread; returns (started, status_snapshot)."""
        if self._begin(action, description) is None:
            return False, self.status()
        thread = threading.Thread(
            target=self._execute,
            args=(fn,),
            name=f"curator-job-{self._job_id}",
            daemon=True,
        )
        thread.start()
        return True, self.status()

    # --- High-level job launchers ---

    def trigger_run(
        self,
        *,
        media: str = "all",
        missing_only: bool = False,
        force: bool = False,
        limit: int | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        flags = []
        if media != "all":
            flags.append(media)
        if missing_only:
            flags.append("missing only")
        if force:
            flags.append("force")
        desc = f"Curation run ({', '.join(flags) if flags else 'configured media'})"

        def _task(cfg: Config) -> RunStats:
            pipeline = CurationPipeline(cfg)
            try:
                return pipeline.run(
                    limit=limit,
                    force=force,
                    dry_run=False,
                    missing_only=missing_only,
                    media=media,
                )
            finally:
                pipeline.close()

        return self.start_background("run", desc, _task)

    def trigger_sync_rich_data(self, *, media: str = "all") -> tuple[bool, dict[str, Any]]:
        desc = f"Rich Data sync ({media})"

        def _task(cfg: Config) -> RunStats:
            pipeline = CurationPipeline(cfg)
            try:
                return pipeline.sync_rich_data(dry_run=False, media=media)
            finally:
                pipeline.close()

        return self.start_background("sync_rich_data", desc, _task)

    def trigger_recurate_item(
        self,
        name: str,
        media_kind: str = "music",
        *,
        force: bool = True,
        reset: bool = False,
    ) -> tuple[bool, dict[str, Any]]:
        desc = f"Resetting & re-curating {name}" if reset else f"Re-curating {name}"

        def _task(cfg: Config) -> RunStats:
            pipeline = CurationPipeline(cfg)
            try:
                if reset:
                    pipeline.reset_item(name, media_kind=media_kind)
                if media_kind in {"movie", "tv"}:
                    return pipeline.recurate_video_item(
                        name, media_kind, force=force, dry_run=False
                    )
                return pipeline.run(artists=[name], force=force, dry_run=False)
            finally:
                pipeline.close()

        return self.start_background("recurate", desc, _task)

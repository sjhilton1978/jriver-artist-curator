"""SQLite state store for tracking artists, MBIDs, candidate verdicts, and saved images."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ArtistRecord:
    name: str
    mbid: str | None
    folder_name: str
    last_checked: str | None
    saved_count: int


@dataclass
class VideoRecord:
    item_key: str        # e.g. "movie:The Matrix (1999)" or "tv:Breaking Bad"
    media_kind: str      # "movie" or "tv"
    title: str
    year: str | None
    tmdb_id: str | None
    tvdb_id: str | None
    imdb_id: str | None
    folder_rel: str      # e.g. "_movies/The Matrix (1999)" or "_tv/Breaking Bad"
    last_checked: str | None
    saved_count: int


class StateDB:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), timeout=15.0)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        try:
            self.conn.execute("PRAGMA journal_mode=WAL;")
        except sqlite3.OperationalError:
            self.conn.execute("PRAGMA journal_mode=DELETE;")
        self.conn.executescript(
            """
            PRAGMA foreign_keys=ON;

            CREATE TABLE IF NOT EXISTS artists (
                name TEXT PRIMARY KEY,
                mbid TEXT,
                folder_name TEXT NOT NULL,
                last_checked TEXT,
                saved_count INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS candidates (
                url TEXT PRIMARY KEY,
                artist_name TEXT NOT NULL,
                source TEXT NOT NULL,
                status TEXT NOT NULL,           -- saved, rejected_tech, rejected_dup, rejected_ai, download_error
                width INTEGER,
                height INTEGER,
                phash TEXT,
                ai_relevant INTEGER,
                ai_watermark INTEGER,
                ai_score INTEGER,
                reason TEXT,
                local_path TEXT,
                checked_at TEXT NOT NULL,
                FOREIGN KEY (artist_name) REFERENCES artists(name) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_candidates_artist ON candidates(artist_name);
            CREATE INDEX IF NOT EXISTS idx_candidates_status ON candidates(status);

            CREATE TABLE IF NOT EXISTS blocklist (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                artist_name TEXT NOT NULL,
                url TEXT,
                phash TEXT,
                filename TEXT,
                reason TEXT NOT NULL DEFAULT 'user_rejected',
                blocked_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_blocklist_artist ON blocklist(artist_name);
            CREATE INDEX IF NOT EXISTS idx_blocklist_url ON blocklist(url);
            CREATE INDEX IF NOT EXISTS idx_blocklist_phash ON blocklist(phash);

            CREATE TABLE IF NOT EXISTS video_items (
                item_key TEXT PRIMARY KEY,
                media_kind TEXT NOT NULL,
                title TEXT NOT NULL,
                year TEXT,
                tmdb_id TEXT,
                tvdb_id TEXT,
                imdb_id TEXT,
                folder_rel TEXT NOT NULL,
                last_checked TEXT,
                saved_count INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS video_candidates (
                url TEXT PRIMARY KEY,
                item_key TEXT NOT NULL,
                source TEXT NOT NULL,
                status TEXT NOT NULL,
                width INTEGER,
                height INTEGER,
                phash TEXT,
                ai_relevant INTEGER,
                ai_watermark INTEGER,
                ai_score INTEGER,
                reason TEXT,
                local_path TEXT,
                checked_at TEXT NOT NULL,
                FOREIGN KEY (item_key) REFERENCES video_items(item_key) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_video_candidates_item ON video_candidates(item_key);
            CREATE INDEX IF NOT EXISTS idx_video_candidates_status ON video_candidates(status);

            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS rich_data_merges (
                target_kind TEXT NOT NULL,
                target_name TEXT NOT NULL,
                source_kind TEXT NOT NULL,
                source_name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (target_kind, target_name, source_kind, source_name)
            );

            CREATE INDEX IF NOT EXISTS idx_merges_source
                ON rich_data_merges(source_kind, source_name);
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def upsert_artist(
        self,
        name: str,
        folder_name: str,
        mbid: str | None = None,
        saved_count: int | None = None,
        mark_checked: bool = False,
    ) -> None:
        now = _utc_now() if mark_checked else None
        existing = self.get_artist(name)
        if existing is None:
            self.conn.execute(
                """
                INSERT INTO artists (name, mbid, folder_name, last_checked, saved_count)
                VALUES (?, ?, ?, ?, ?)
                """,
                (name, mbid, folder_name, now, saved_count or 0),
            )
        else:
            self.conn.execute(
                """
                UPDATE artists
                SET mbid = COALESCE(?, mbid),
                    folder_name = ?,
                    last_checked = COALESCE(?, last_checked),
                    saved_count = COALESCE(?, saved_count)
                WHERE name = ?
                """,
                (mbid, folder_name, now, saved_count, name),
            )
        self.conn.commit()

    def get_artist(self, name: str) -> ArtistRecord | None:
        row = self.conn.execute(
            "SELECT name, mbid, folder_name, last_checked, saved_count FROM artists WHERE name = ?",
            (name,),
        ).fetchone()
        if row is None:
            return None
        return ArtistRecord(
            name=row["name"],
            mbid=row["mbid"],
            folder_name=row["folder_name"],
            last_checked=row["last_checked"],
            saved_count=row["saved_count"],
        )

    def should_skip_artist(self, name: str, target_count: int, recheck_days: int) -> bool:
        rec = self.get_artist(name)
        if rec is None or rec.last_checked is None:
            return False
        if rec.saved_count >= target_count:
            return True
        try:
            checked_dt = datetime.fromisoformat(rec.last_checked)
        except ValueError:
            return False
        return datetime.now(timezone.utc) - checked_dt < timedelta(days=recheck_days)

    def has_seen_url(self, url: str) -> bool:
        row = self.conn.execute("SELECT 1 FROM candidates WHERE url = ?", (url,)).fetchone()
        return row is not None

    def get_saved_phashes(self, artist_name: str) -> list[str]:
        rows = self.conn.execute(
            """
            SELECT phash FROM candidates
            WHERE artist_name = ? AND status = 'saved' AND phash IS NOT NULL
            """,
            (artist_name,),
        ).fetchall()
        return [r["phash"] for r in rows]

    def record_candidate(
        self,
        *,
        url: str,
        artist_name: str,
        source: str,
        status: str,
        width: int | None = None,
        height: int | None = None,
        phash: str | None = None,
        ai_relevant: bool | None = None,
        ai_watermark: bool | None = None,
        ai_score: int | None = None,
        reason: str = "",
        local_path: str | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO candidates (
                url, artist_name, source, status, width, height, phash,
                ai_relevant, ai_watermark, ai_score, reason, local_path, checked_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(url) DO UPDATE SET
                status = excluded.status,
                width = excluded.width,
                height = excluded.height,
                phash = excluded.phash,
                ai_relevant = excluded.ai_relevant,
                ai_watermark = excluded.ai_watermark,
                ai_score = excluded.ai_score,
                reason = excluded.reason,
                local_path = excluded.local_path,
                checked_at = excluded.checked_at
            """,
            (
                url,
                artist_name,
                source,
                status,
                width,
                height,
                phash,
                None if ai_relevant is None else int(ai_relevant),
                None if ai_watermark is None else int(ai_watermark),
                ai_score,
                reason,
                local_path,
                _utc_now(),
            ),
        )
        self.conn.commit()

    def get_summary(self) -> dict[str, int]:
        artists_total = self.conn.execute("SELECT COUNT(*) FROM artists").fetchone()[0]
        artists_with_images = self.conn.execute(
            "SELECT COUNT(*) FROM artists WHERE saved_count > 0"
        ).fetchone()[0]
        videos_total = self.conn.execute("SELECT COUNT(*) FROM video_items").fetchone()[0]
        videos_with_images = self.conn.execute(
            "SELECT COUNT(*) FROM video_items WHERE saved_count > 0"
        ).fetchone()[0]
        blocked_total = self.conn.execute("SELECT COUNT(*) FROM blocklist").fetchone()[0]
        status_rows = self.conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM candidates GROUP BY status"
        ).fetchall()
        video_status_rows = self.conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM video_candidates GROUP BY status"
        ).fetchall()
        summary = {
            "artists_tracked": artists_total,
            "artists_with_images": artists_with_images,
            "videos_tracked": videos_total,
            "videos_with_images": videos_with_images,
            "blocklist_entries": blocked_total,
        }
        for r in status_rows:
            summary[f"candidates_{r['status']}"] = r["cnt"]
        for r in video_status_rows:
            summary[f"video_candidates_{r['status']}"] = r["cnt"]
        return summary

    def add_to_blocklist(
        self,
        artist_name: str,
        *,
        url: str | None = None,
        phash: str | None = None,
        filename: str | None = None,
        reason: str = "user_rejected",
    ) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO blocklist (artist_name, url, phash, filename, reason, blocked_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (artist_name, url, phash, filename, reason, _utc_now()),
        )
        if url:
            self.conn.execute(
                "UPDATE candidates SET status = 'blocked_user', reason = ? WHERE url = ?",
                (reason, url),
            )
            self.conn.execute(
                "UPDATE video_candidates SET status = 'blocked_user', reason = ? WHERE url = ?",
                (reason, url),
            )
        self.conn.commit()
        return int(cur.lastrowid or 0)

    def is_url_blocked(self, url: str) -> bool:
        row = self.conn.execute("SELECT 1 FROM blocklist WHERE url = ? LIMIT 1", (url,)).fetchone()
        return row is not None

    def get_blocked_phashes(self, artist_name: str) -> list[str]:
        rows = self.conn.execute(
            """
            SELECT phash FROM blocklist
            WHERE artist_name = ? AND phash IS NOT NULL AND phash != ''
            """,
            (artist_name,),
        ).fetchall()
        return [r["phash"] for r in rows]

    def get_artist_candidates_by_filename(self, artist_name: str) -> dict[str, dict]:
        rows = self.conn.execute(
            """
            SELECT url, source, width, height, phash, ai_score, reason, local_path
            FROM candidates
            WHERE artist_name = ? AND local_path IS NOT NULL
            """,
            (artist_name,),
        ).fetchall()
        result: dict[str, dict] = {}
        for r in rows:
            fname = Path(r["local_path"]).name
            result[fname] = {
                "url": r["url"],
                "source": r["source"],
                "width": r["width"],
                "height": r["height"],
                "phash": r["phash"],
                "ai_score": r["ai_score"],
                "reason": r["reason"] or "",
            }
        return result

    def list_artists(self) -> list[ArtistRecord]:
        rows = self.conn.execute(
            "SELECT name, mbid, folder_name, last_checked, saved_count FROM artists ORDER BY LOWER(name)"
        ).fetchall()
        return [
            ArtistRecord(
                name=r["name"],
                mbid=r["mbid"],
                folder_name=r["folder_name"],
                last_checked=r["last_checked"],
                saved_count=r["saved_count"],
            )
            for r in rows
        ]

    def list_blocklist(self, limit: int = 200) -> list[dict]:
        rows = self.conn.execute(
            """
            SELECT id, artist_name, url, phash, filename, reason, blocked_at
            FROM blocklist
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def remove_from_blocklist(self, entry_id: int) -> bool:
        cur = self.conn.execute("DELETE FROM blocklist WHERE id = ?", (entry_id,))
        self.conn.commit()
        return cur.rowcount > 0

    # --- Video item tracking (Movies & TV Series) ---

    def get_video_item(self, item_key: str) -> VideoRecord | None:
        row = self.conn.execute(
            """
            SELECT item_key, media_kind, title, year, tmdb_id, tvdb_id, imdb_id,
                   folder_rel, last_checked, saved_count
            FROM video_items WHERE item_key = ?
            """,
            (item_key,),
        ).fetchone()
        if row is None:
            return None
        return VideoRecord(
            item_key=row["item_key"],
            media_kind=row["media_kind"],
            title=row["title"],
            year=row["year"],
            tmdb_id=row["tmdb_id"],
            tvdb_id=row["tvdb_id"],
            imdb_id=row["imdb_id"],
            folder_rel=row["folder_rel"],
            last_checked=row["last_checked"],
            saved_count=row["saved_count"],
        )

    def upsert_video_item(
        self,
        *,
        item_key: str,
        media_kind: str,
        title: str,
        folder_rel: str,
        year: str | None = None,
        tmdb_id: str | None = None,
        tvdb_id: str | None = None,
        imdb_id: str | None = None,
        saved_count: int | None = None,
        mark_checked: bool = False,
    ) -> None:
        now = _utc_now() if mark_checked else None
        existing = self.get_video_item(item_key)
        if existing is None:
            self.conn.execute(
                """
                INSERT INTO video_items (
                    item_key, media_kind, title, year, tmdb_id, tvdb_id, imdb_id,
                    folder_rel, last_checked, saved_count
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item_key,
                    media_kind,
                    title,
                    year,
                    tmdb_id,
                    tvdb_id,
                    imdb_id,
                    folder_rel,
                    now,
                    saved_count or 0,
                ),
            )
        else:
            self.conn.execute(
                """
                UPDATE video_items
                SET title = ?,
                    year = COALESCE(?, year),
                    tmdb_id = COALESCE(?, tmdb_id),
                    tvdb_id = COALESCE(?, tvdb_id),
                    imdb_id = COALESCE(?, imdb_id),
                    folder_rel = ?,
                    last_checked = COALESCE(?, last_checked),
                    saved_count = COALESCE(?, saved_count)
                WHERE item_key = ?
                """,
                (title, year, tmdb_id, tvdb_id, imdb_id, folder_rel, now, saved_count, item_key),
            )
        self.conn.commit()

    def should_skip_video(self, item_key: str, target_count: int, recheck_days: int) -> bool:
        rec = self.get_video_item(item_key)
        if rec is None or rec.last_checked is None:
            return False
        if rec.saved_count >= target_count:
            return True
        try:
            checked_dt = datetime.fromisoformat(rec.last_checked)
        except ValueError:
            return False
        return datetime.now(timezone.utc) - checked_dt < timedelta(days=recheck_days)

    def has_seen_video_url(self, url: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM video_candidates WHERE url = ?", (url,)
        ).fetchone()
        return row is not None

    def get_saved_video_phashes(self, item_key: str) -> list[str]:
        rows = self.conn.execute(
            """
            SELECT phash FROM video_candidates
            WHERE item_key = ? AND status = 'saved' AND phash IS NOT NULL
            """,
            (item_key,),
        ).fetchall()
        return [r["phash"] for r in rows]

    def record_video_candidate(
        self,
        *,
        url: str,
        item_key: str,
        source: str,
        status: str,
        width: int | None = None,
        height: int | None = None,
        phash: str | None = None,
        ai_relevant: bool | None = None,
        ai_watermark: bool | None = None,
        ai_score: int | None = None,
        reason: str = "",
        local_path: str | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO video_candidates (
                url, item_key, source, status, width, height, phash,
                ai_relevant, ai_watermark, ai_score, reason, local_path, checked_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(url) DO UPDATE SET
                status = excluded.status,
                width = excluded.width,
                height = excluded.height,
                phash = excluded.phash,
                ai_relevant = excluded.ai_relevant,
                ai_watermark = excluded.ai_watermark,
                ai_score = excluded.ai_score,
                reason = excluded.reason,
                local_path = excluded.local_path,
                checked_at = excluded.checked_at
            """,
            (
                url,
                item_key,
                source,
                status,
                width,
                height,
                phash,
                None if ai_relevant is None else int(ai_relevant),
                None if ai_watermark is None else int(ai_watermark),
                ai_score,
                reason,
                local_path,
                _utc_now(),
            ),
        )
        self.conn.commit()

    def get_video_candidates_by_filename(self, item_key: str) -> dict[str, dict]:
        rows = self.conn.execute(
            """
            SELECT url, source, width, height, phash, ai_score, reason, local_path
            FROM video_candidates
            WHERE item_key = ? AND local_path IS NOT NULL
            """,
            (item_key,),
        ).fetchall()
        result: dict[str, dict] = {}
        for r in rows:
            fname = Path(r["local_path"]).name
            result[fname] = {
                "url": r["url"],
                "source": r["source"],
                "width": r["width"],
                "height": r["height"],
                "phash": r["phash"],
                "ai_score": r["ai_score"],
                "reason": r["reason"] or "",
            }
        return result

    def list_video_items(self, media_kind: str | None = None) -> list[VideoRecord]:
        if media_kind:
            rows = self.conn.execute(
                """
                SELECT item_key, media_kind, title, year, tmdb_id, tvdb_id, imdb_id,
                       folder_rel, last_checked, saved_count
                FROM video_items
                WHERE media_kind = ?
                ORDER BY LOWER(title)
                """,
                (media_kind,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT item_key, media_kind, title, year, tmdb_id, tvdb_id, imdb_id,
                       folder_rel, last_checked, saved_count
                FROM video_items
                ORDER BY media_kind, LOWER(title)
                """
            ).fetchall()
        return [
            VideoRecord(
                item_key=r["item_key"],
                media_kind=r["media_kind"],
                title=r["title"],
                year=r["year"],
                tmdb_id=r["tmdb_id"],
                tvdb_id=r["tvdb_id"],
                imdb_id=r["imdb_id"],
                folder_rel=r["folder_rel"],
                last_checked=r["last_checked"],
                saved_count=r["saved_count"],
            )
            for r in rows
        ]

    # --- Runtime Web UI Settings Overrides ---

    def get_settings(self) -> dict[str, str]:
        rows = self.conn.execute("SELECT key, value FROM settings").fetchall()
        return {str(r["key"]): str(r["value"]) for r in rows}

    def set_settings(self, updates: dict[str, str | None]) -> None:
        now = _utc_now()
        for key, value in updates.items():
            if value is None:
                self.conn.execute("DELETE FROM settings WHERE key = ?", (key,))
            else:
                self.conn.execute(
                    """
                    INSERT INTO settings (key, value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value = excluded.value,
                        updated_at = excluded.updated_at
                    """,
                    (key, value, now),
                )
        self.conn.commit()

    def clear_settings(self, keys: list[str] | None = None) -> int:
        if keys is None:
            cur = self.conn.execute("DELETE FROM settings")
        else:
            deleted = 0
            for k in keys:
                deleted += self.conn.execute("DELETE FROM settings WHERE key = ?", (k,)).rowcount
            self.conn.commit()
            return deleted
        self.conn.commit()
        return cur.rowcount

    def reset_artist_history(self, artist_name: str) -> None:
        """Clear non-blocklist candidate history for an artist so a fresh search starts clean."""
        self.conn.execute("DELETE FROM candidates WHERE artist_name = ?", (artist_name,))
        self.conn.execute(
            "UPDATE artists SET last_checked = NULL, saved_count = 0 WHERE name = ?",
            (artist_name,),
        )
        self.conn.commit()

    def reset_video_history(self, item_key: str) -> None:
        """Clear non-blocklist candidate history for a movie/TV item so a fresh search starts clean."""
        self.conn.execute("DELETE FROM video_candidates WHERE item_key = ?", (item_key,))
        self.conn.execute(
            "UPDATE video_items SET last_checked = NULL, saved_count = 0 WHERE item_key = ?",
            (item_key,),
        )
        self.conn.commit()

    # --- Rich Data Merges ---

    def get_merge_sources(self, target_kind: str, target_name: str) -> list[dict[str, str]]:
        rows = self.conn.execute(
            """
            SELECT source_kind, source_name
            FROM rich_data_merges
            WHERE target_kind = ? AND target_name = ?
            ORDER BY source_kind, LOWER(source_name)
            """,
            (target_kind, target_name),
        ).fetchall()
        return [{"media_kind": str(r["source_kind"]), "name": str(r["source_name"])} for r in rows]

    def set_merge_sources(
        self,
        target_kind: str,
        target_name: str,
        sources: list[tuple[str, str]],
    ) -> list[dict[str, str]]:
        now = _utc_now()
        self.conn.execute(
            "DELETE FROM rich_data_merges WHERE target_kind = ? AND target_name = ?",
            (target_kind, target_name),
        )
        seen: set[tuple[str, str]] = set()
        for src_kind, src_name in sources:
            sk = src_kind.strip().lower()
            sn = src_name.strip()
            if not sn or sk not in {"music", "movie", "tv"}:
                continue
            if sk == target_kind and sn.lower() == target_name.strip().lower():
                continue
            key = (sk, sn)
            if key in seen:
                continue
            seen.add(key)
            self.conn.execute(
                """
                INSERT INTO rich_data_merges (
                    target_kind, target_name, source_kind, source_name, created_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (target_kind, target_name, sk, sn, now),
            )
        self.conn.commit()
        return self.get_merge_sources(target_kind, target_name)

    def get_merge_dependents(self, source_kind: str, source_name: str) -> list[dict[str, str]]:
        rows = self.conn.execute(
            """
            SELECT target_kind, target_name
            FROM rich_data_merges
            WHERE source_kind = ? AND source_name = ?
            ORDER BY target_kind, LOWER(target_name)
            """,
            (source_kind, source_name),
        ).fetchall()
        return [{"media_kind": str(r["target_kind"]), "name": str(r["target_name"])} for r in rows]

    def list_all_merges(self) -> dict[tuple[str, str], list[dict[str, str]]]:
        rows = self.conn.execute(
            """
            SELECT target_kind, target_name, source_kind, source_name
            FROM rich_data_merges
            ORDER BY target_kind, LOWER(target_name), source_kind, LOWER(source_name)
            """
        ).fetchall()
        grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
        for r in rows:
            key = (str(r["target_kind"]), str(r["target_name"]))
            grouped.setdefault(key, []).append(
                {"media_kind": str(r["source_kind"]), "name": str(r["source_name"])}
            )
        return grouped

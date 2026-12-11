"""SQLite database initialization and parameterized connection helpers."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import Iterator

from config import settings


def init_db() -> None:
    """Create local analysis history table if it does not already exist."""
    settings.DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(settings.DATABASE_PATH) as conn:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                image_thumbnail TEXT,
                suitable INTEGER NOT NULL,
                suitability_score REAL,
                classification TEXT,
                model_score REAL,
                gradcam_heatmap TEXT,
                gradcam_overlay TEXT,
                gradcam_layer_name TEXT,
                gradcam_available INTEGER NOT NULL DEFAULT 0,
                gradcam_error TEXT,
                explanation TEXT NOT NULL,
                suitability_model_version TEXT,
                hybrid_model_version TEXT,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_analyses_created
            ON analyses (created_at DESC, id DESC);
            """
        )
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(analyses)").fetchall()
        }
        if "instance_segmentation_json" not in columns:
            conn.execute(
                "ALTER TABLE analyses ADD COLUMN instance_segmentation_json TEXT;"
            )
        conn.commit()


@contextmanager
def get_db() -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with Row factory enabled."""
    conn = sqlite3.connect(settings.DATABASE_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

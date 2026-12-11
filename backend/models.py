"""Parameterized SQLite queries for local analysis history and dashboard statistics."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_analysis(
    conn: sqlite3.Connection,
    *,
    filename: str,
    image_thumbnail: str | None,
    suitable: bool,
    suitability_score: float | None,
    classification: str | None,
    model_score: float | None,
    gradcam_heatmap: str | None,
    gradcam_overlay: str | None,
    gradcam_layer_name: str | None,
    gradcam_available: bool,
    gradcam_error: str | None,
    instance_segmentation: dict[str, Any] | None = None,
    explanation: str,
    suitability_model_version: str | None,
    hybrid_model_version: str | None,
) -> dict[str, Any]:
    created_at = utc_now_iso()
    instance_json = (
        json.dumps(instance_segmentation) if instance_segmentation is not None else None
    )
    cursor = conn.execute(
        """
        INSERT INTO analyses (
            filename, image_thumbnail, suitable, suitability_score,
            classification, model_score,
            gradcam_heatmap, gradcam_overlay, gradcam_layer_name,
            gradcam_available, gradcam_error, instance_segmentation_json,
            explanation, suitability_model_version, hybrid_model_version, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            filename,
            image_thumbnail,
            1 if suitable else 0,
            suitability_score,
            classification,
            model_score,
            gradcam_heatmap,
            gradcam_overlay,
            gradcam_layer_name,
            1 if gradcam_available else 0,
            gradcam_error,
            instance_json,
            explanation,
            suitability_model_version,
            hybrid_model_version,
            created_at,
        ),
    )
    return get_analysis_by_id(conn, int(cursor.lastrowid))  # type: ignore[return-value]


def list_analyses(conn: sqlite3.Connection, limit: int = 100) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT id, filename, image_thumbnail, suitable, suitability_score,
               classification, model_score,
               gradcam_heatmap, gradcam_overlay, gradcam_layer_name,
               gradcam_available, gradcam_error, instance_segmentation_json,
               explanation, suitability_model_version, hybrid_model_version, created_at
        FROM analyses
        ORDER BY created_at DESC, id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [_normalize_analysis_row(dict(r)) for r in rows]


def get_analysis_by_id(conn: sqlite3.Connection, analysis_id: int) -> dict[str, Any] | None:
    row = conn.execute(
        """
        SELECT id, filename, image_thumbnail, suitable, suitability_score,
               classification, model_score,
               gradcam_heatmap, gradcam_overlay, gradcam_layer_name,
               gradcam_available, gradcam_error, instance_segmentation_json,
               explanation, suitability_model_version, hybrid_model_version, created_at
        FROM analyses
        WHERE id = ?
        """,
        (analysis_id,),
    ).fetchone()
    return _normalize_analysis_row(dict(row)) if row else None


def delete_analysis_by_id(conn: sqlite3.Connection, analysis_id: int) -> bool:
    cursor = conn.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
    return cursor.rowcount > 0


def get_dashboard_stats(conn: sqlite3.Connection) -> dict[str, Any]:
    row = conn.execute(
        """
        SELECT
            COUNT(*) AS total_analyses,
            SUM(CASE WHEN suitable = 1 THEN 1 ELSE 0 END) AS suitable_count,
            SUM(CASE WHEN suitable = 0 THEN 1 ELSE 0 END) AS unsuitable_count,
            SUM(CASE WHEN classification = 'Fibroid' THEN 1 ELSE 0 END) AS fibroid_count,
            SUM(CASE WHEN classification = 'Non-Fibroid' THEN 1 ELSE 0 END) AS non_fibroid_count
        FROM analyses
        """
    ).fetchone()
    recent = list_analyses(conn, limit=6)
    latest_gradcam = next(
        (item for item in recent if item["suitable"] and item["gradcam_available"]),
        None,
    )
    return {
        "total_analyses": int(row["total_analyses"] or 0),
        "suitable_count": int(row["suitable_count"] or 0),
        "unsuitable_count": int(row["unsuitable_count"] or 0),
        "fibroid_count": int(row["fibroid_count"] or 0),
        "non_fibroid_count": int(row["non_fibroid_count"] or 0),
        "recent_analyses": recent,
        "latest_gradcam": latest_gradcam,
    }


def _normalize_analysis_row(row: dict[str, Any]) -> dict[str, Any]:
    row["suitable"] = bool(row["suitable"])
    row["gradcam_available"] = bool(row["gradcam_available"])
    raw_instance = row.pop("instance_segmentation_json", None)
    if raw_instance:
        try:
            row["instance_segmentation"] = json.loads(raw_instance)
        except Exception:
            row["instance_segmentation"] = None
    else:
        row["instance_segmentation"] = None
    return row

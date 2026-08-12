"""Lightweight, in-memory session history and dashboard statistics.

Backed by `st.session_state` in the UI layer - nothing is persisted to
disk, and no image bytes are stored, only lightweight result metadata.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class HistoryEntry:
    timestamp: str
    filename: str
    mode: str
    result_summary: str
    confidence: float
    status: str
    processing_time: float


@dataclass
class SessionStats:
    """Real, running session statistics - never fabricated."""

    entries: list[HistoryEntry] = field(default_factory=list)

    def record(
        self, *, filename: str, mode: str, result_summary: str,
        confidence: float, status: str, processing_time: float,
    ) -> None:
        self.entries.append(
            HistoryEntry(
                timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                filename=filename,
                mode=mode,
                result_summary=result_summary,
                confidence=confidence,
                status=status,
                processing_time=processing_time,
            )
        )

    @property
    def images_processed(self) -> int:
        return len(self.entries)

    @property
    def successful_validations(self) -> int:
        return sum(1 for e in self.entries if e.status == "VALIDATED")

    @property
    def low_confidence_results(self) -> int:
        return sum(1 for e in self.entries if e.status == "LOW CONFIDENCE")

    @property
    def objects_detected_total(self) -> int:
        return sum(
            int(e.result_summary.split()[0])
            for e in self.entries
            if e.mode == "Object Detection" and e.result_summary.split()[:1]
            and e.result_summary.split()[0].isdigit()
        )

    @property
    def average_confidence(self) -> float:
        if not self.entries:
            return 0.0
        return sum(e.confidence for e in self.entries) / len(self.entries)

    @property
    def average_processing_time(self) -> float:
        if not self.entries:
            return 0.0
        return sum(e.processing_time for e in self.entries) / len(self.entries)

    def export_csv(self) -> str:
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(
            ["timestamp", "filename", "mode", "result_summary",
             "confidence", "status", "processing_time_seconds"]
        )
        for e in self.entries:
            writer.writerow(
                [e.timestamp, e.filename, e.mode, e.result_summary,
                 round(e.confidence, 2), e.status, round(e.processing_time, 3)]
            )
        return buffer.getvalue()

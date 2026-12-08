from __future__ import annotations

from crux_client.dtx_parser import ParsedDtxChart
from crux_client.timing import (
    BEATS_PER_MEASURE,
    DtxTimingMap,
    build_dtx_timing_map,
)

from src.benchmark.models import BenchmarkEvent

__all__ = [
    "BEATS_PER_MEASURE",
    "DtxTimingMap",
    "build_dtx_timing_map",
    "dtx_events_to_chart_time_events",
]


def dtx_events_to_chart_time_events(chart: ParsedDtxChart) -> list[BenchmarkEvent]:
    # Legacy folder/MIDI scoring uses chart time. HPA-325 consumes HPA-323
    # audio-time reference artifacts and must not use this path.
    timing_map = build_dtx_timing_map(chart)
    return [
        BenchmarkEvent(
            chart_id=event.chart_id,
            time_sec=timing_map.time_sec(event),
            canonical_class=event.lane_id,
            source="ground_truth",
            metadata={"lane_id": event.lane_id, "note_id": event.note_id},
        )
        for event in sorted(
            chart.events, key=lambda item: (item.measure, item.position, item.lane_id)
        )
    ]

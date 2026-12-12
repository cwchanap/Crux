"""Source-only timing screen. A positive lag means the audio follows the chart."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from statistics import median

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching


def source_features(samples: np.ndarray, rate: int) -> tuple[list[int], list[int], list[int]]:
    """Measure positive spectral flux and a 50 Hz peak waveform in bounded blocks."""
    if samples.ndim != 1 or not len(samples) or rate < 1000 or not np.isfinite(samples).all():
        raise ValueError("expected finite mono audio")
    hop = round(rate * 0.005)
    width = 4 * hop
    padded = np.pad(samples, (width // 2, width // 2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, width)[::hop]
    taper = np.hanning(width)
    previous = np.zeros(width // 2 + 1)
    flux = []
    for start in range(0, len(frames), 512):
        spectra = np.log1p(np.abs(np.fft.rfft(frames[start : start + 512] * taper)))
        rises = np.diff(spectra, axis=0, prepend=previous[None, :])
        flux.extend(np.maximum(rises, 0).sum(axis=1))
        previous = spectra[-1]
    # Use local background to avoid suppressing a quiet passage after a loud one.
    background = median_filter(flux, size=41)
    excess = np.maximum(np.asarray(flux) - background, 0)
    height = np.maximum(1.0, background * 1.5)

    def peak_times(distance):
        peaks, _ = find_peaks(excess, distance=distance, height=height)
        return [round((int(i) + 0.5) * hop * 1000 / rate) for i in peaks]

    stride = round(rate / 50)
    waveform = np.maximum.reduceat(abs(samples), np.arange(0, len(samples), stride))
    levels = np.rint(100 * waveform / max(1e-8, waveform.max())).astype(int).tolist()
    # Space peaks for the lag search only. Flams can have distinct, closer peaks.
    return peak_times(9), peak_times(None), levels


def _match_attacks(chart, onsets, tolerance_ms, lag):
    """Maximize pairs, then minimize total absolute error in integer milliseconds."""
    if not chart or not onsets:
        return []
    # Each attack has its own unmatched option. Its cost exceeds the total
    # possible timing error, so an exact pair cannot displace two valid pairs.
    penalty = len(chart) * tolerance_ms + 1
    costs, columns, starts = [], [], [0]
    for i, t in enumerate(chart):
        target = t + lag
        lo = bisect_left(onsets, target - tolerance_ms)
        hi = bisect_right(onsets, target + tolerance_ms)
        for j in range(lo, hi):
            columns.append(j)
            costs.append(1 + abs(onsets[j] - target))  # Sparse edges must be nonzero.
        columns.append(len(onsets) + i)
        costs.append(1 + penalty)
        starts.append(len(costs))
    graph = csr_matrix((costs, columns, starts), shape=(len(chart), len(onsets) + len(chart)))
    rows, cols = min_weight_full_bipartite_matching(graph)
    return [(chart[i], onsets[j]) for i, j in zip(rows, cols) if j < len(onsets)]


def _window(start, end, chart, onsets):
    """Search ±300 ms. Refuse periodic aliases and weak peaks."""
    max_lag = 300
    tolerance = 35
    margin = max_lag + tolerance
    times = np.array([t for t in chart if start <= t < end])
    peaks = np.array([t for t in onsets if start - margin <= t < end + margin])
    row = dict(
        start_ms=start,
        end_ms=end,
        hits=len(times),
        state="insufficient_evidence",
        offset_ms=None,
        residual_ms=None,
        disposition="unverified",
    )
    if len(times) < 5 or len(peaks) < 5:
        return row
    shifts = np.arange(-max_lag, max_lag + 1, 5)
    shifted = times[:, None] + shifts
    idx = np.searchsorted(peaks, shifted)
    distance = np.minimum(
        abs(shifted - peaks[np.maximum(0, idx - 1)]),
        abs(shifted - peaks[np.minimum(idx, len(peaks) - 1)]),
    )
    support = np.maximum(0, 1 - distance / tolerance).mean(axis=0)
    best = int(np.argmax(support))
    lag = int(shifts[best])
    rival = max(support[abs(shifts - lag) >= 45])
    row.update(
        support=round(float(support[best]), 4), margin=round(float(support[best] - rival), 4)
    )
    if support[best] < 0.45 or support[best] - rival < 0.10 or abs(lag) == max_lag:
        row.update(state="ambiguous", disposition="questionable")
        return row
    matches = _match_attacks(times.tolist(), peaks.tolist(), tolerance, lag)
    if len(matches) < max(5, len(times) * 0.55):
        return row
    offsets = [onset - attack for attack, onset in matches]
    offset = round(median(offsets))
    row.update(
        state="measured",
        offset_ms=offset,
        matched=len(offsets),
        median_abs_error_ms=median(abs(x - offset) for x in offsets),
    )
    return row


def _observable(t, lag, duration):
    return 0 <= t < duration and 0 <= t + lag < duration


def measure_timing(chart, onsets, duration_ms):
    """Partition the recording, keeping inactive and uncertain ranges visible."""
    count = min(12, max(1, duration_ms // 4000))
    edges = [duration_ms * i // count for i in range(count + 1)]
    windows = [_window(a, b, chart, onsets) for a, b in zip(edges, edges[1:])]
    measured = [w for w in windows if w["state"] == "measured"]
    offsets = [w["offset_ms"] for w in measured]
    state = "insufficient_evidence"
    estimate = round(median(offsets)) if offsets else None
    agreeing = 0
    for w in measured:
        w["residual_ms"] = w["offset_ms"] - estimate
        agreeing += abs(w["residual_ms"]) <= 20
    active = sum(w["hits"] >= 5 for w in windows)
    if len(offsets) >= 3 and measured[-1]["start_ms"] - measured[0]["start_ms"] >= duration_ms / 2:
        if max(offsets) - min(offsets) > 45:
            state = "suspected_drift"
        elif agreeing >= 0.75 * active:
            state = "offset" if abs(estimate) > 20 else "consistent"
        else:
            state = "ambiguous"
    elif any(w["state"] == "ambiguous" for w in windows):
        state = "ambiguous"
    for w in windows:
        w["compare_hits"] = (
            state in ("consistent", "offset")
            and w["state"] == "measured"
            and abs(w["residual_ms"]) <= 20
        )
        w["compared_hits"] = (
            sum(
                w["start_ms"] <= t < w["end_ms"] and _observable(t, estimate, duration_ms)
                for t in chart
            )
            if w["compare_hits"]
            else 0
        )
    for w in measured:
        w["disposition"] = (
            "plausible_timing"
            if state == "consistent" and w["compare_hits"] and abs(w["offset_ms"]) <= 20
            else "questionable"
        )
    return dict(
        state=state,
        median_offset_ms=estimate,
        agreeing_windows=agreeing,
        measured_windows=len(offsets),
        active_windows=active,
        windows=windows,
    )


def _hit_proposals(chart, onsets, timing, duration):
    """Compare only observable times in windows supporting the global estimate."""
    lag = timing["median_offset_ms"]
    ranges = [(w["start_ms"], w["end_ms"]) for w in timing["windows"] if w["compare_hits"]]

    def supported(t):
        return any(a <= t < b for a, b in ranges)

    # Match before filtering: a real pair can straddle a window boundary.
    # Apply the comparison mask in chart time, then report original timestamps.
    # A shifted attack just beyond the recording may explain a nearby onset,
    # but its absence cannot be verified and must not affect coverage.
    attacks = [t for t in chart if 0 <= t < duration]
    pairs = _match_attacks(attacks, onsets, 50, lag)
    comparable = [t for t in attacks if _observable(t, lag, duration) and supported(t)]
    matched_attacks = {t for t, _ in pairs}
    matched_onsets = {t for _, t in pairs}
    missing = [t for t in onsets if t not in matched_onsets and supported(t - lag)]
    extra = [t for t in comparable if t not in matched_attacks]
    if missing:
        yield dict(reason="suspected_missing_hits", audio_ms=missing)
    if extra:
        yield dict(reason="suspected_extra_hits", chart_ms=extra)
    if len(missing) + len(extra) > 0.25 * len(comparable):
        yield dict(reason="check_gameplay_arrangement")


def inspect_source(samples, rate, events):
    timing_onsets, onsets, waveform = source_features(samples, rate)
    duration_sec = len(samples) / rate
    duration = max(1, round(1000 * duration_sec))

    def chart_ms(seconds):
        # Keep the rounded timestamp on the same side of the recording boundary.
        if seconds < 0:
            return min(-1, round(seconds * 1000))
        if seconds >= duration_sec:
            return max(duration, round(seconds * 1000))
        return min(duration - 1, round(seconds * 1000))

    notes = [[chart_ms(e.time_sec), e.canonical_class] for e in events]
    chart = sorted({t for t, _ in notes})
    timing = measure_timing(chart, timing_onsets, duration)
    state = timing["state"]
    proposals = []
    if state in ("offset", "consistent"):
        lag = timing["median_offset_ms"]
        if state == "offset":
            proposals.append(dict(reason="bgm_alignment_problem", chart_shift_ms=lag))
        proposals.extend(_hit_proposals(chart, onsets, timing, duration))
    elif state == "suspected_drift":
        proposals.append(dict(reason="chart_audio_drift"))
    else:
        proposals.append(dict(reason="check_audio_revision"))
    outside = [t for t in chart if t < 0 or t >= duration]
    if outside:
        proposals.append(dict(reason="chart_outside_recording", chart_ms=outside))
    plausible = (
        state == "consistent"
        and not outside
        and all(w["disposition"] == "plausible_timing" for w in timing["windows"] if w["hits"] >= 5)
    )
    counts = Counter(e.canonical_class for e in events)
    return dict(
        duration_ms=duration,
        timing=timing,
        onsets_ms=onsets,
        waveform=waveform,
        chart=notes,
        classes=dict(counts),
        proposals=proposals,
        disposition="plausible_timing" if plausible else "questionable",
        known_limitations=["instrument_ambiguity", "unknown_completeness"],
        musical_fidelity=None,
        decision=None,
    )

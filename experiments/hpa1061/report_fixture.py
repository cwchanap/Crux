"""Build a canonical synthetic cohort report without audio or model inference."""

from pathlib import Path

from src.benchmark.backend_identity import (
    OAF_BACKEND_ID,
    OAF_DESCRIPTOR_IDENTITIES,
    OAF_DESCRIPTOR_KEYS,
    OAF_DESCRIPTOR_SCHEMA,
    build_descriptor,
    sha256_hex,
)
from src.benchmark.backends import CanonicalAudio, NativeEvent, NativePrediction
from src.benchmark.cohort_scoring import (
    CohortIdentity,
    cohort_item_from_artifacts,
    cohort_item_without_prediction,
    score_cohort,
)
from src.benchmark.input_view import FULL_MIX_INPUT_VIEW_ID
from src.benchmark.mapping import map_oaf_prediction
from src.benchmark.prediction_artifact import read_prediction_artifact, render_prediction_artifact
from src.benchmark.reference_set import map_reference_events
from src.benchmark.reference_timing import NativeReferenceEvent
from src.benchmark.reports import write_cohort_reports
from src.benchmark.taxonomy import DTX_LANE_MAP_VERSION, OAF_PREDICTION_MAP, TAXONOMY_VERSION

SYNTHETIC_COHORT_ID = "hpa1061-synthetic-cohort-v1"


def write_synthetic_report(
    output_dir: Path,
    *,
    cohort_id: str = SYNTHETIC_COHORT_ID,
    prediction_time: float = 0.51,
) -> None:
    """Score one invented kick event and one missing prediction."""
    descriptor = build_descriptor(
        {
            **OAF_DESCRIPTOR_IDENTITIES,
            "upstream_source_commit": "94529798dfbbb14c27ddfd76f23027dc8e2ce185",
        },
        OAF_DESCRIPTOR_KEYS,
        OAF_DESCRIPTOR_SCHEMA,
    )
    identity = CohortIdentity(
        cohort_id=cohort_id,
        reference_manifest_sha256=sha256_hex(b"HPA-1061 synthetic reference manifest"),
        reference_timing_version="crux.reference-timing/v1",
        taxonomy_version=TAXONOMY_VERSION,
        lane_map_version=DTX_LANE_MAP_VERSION,
        backend_id=OAF_BACKEND_ID,
        model_id=str(OAF_DESCRIPTOR_IDENTITIES["model_id"]),
        model_lock_sha256=sha256_hex(b"HPA-1061 synthetic model lock"),
        backend_descriptor_sha256=descriptor.sha256,
        prediction_map_version=OAF_PREDICTION_MAP.map_id,
        input_view_id=FULL_MIX_INPUT_VIEW_ID,
    )
    audio_hash = sha256_hex(b"HPA-1061 synthetic audio identity")
    reference = map_reference_events(
        (
            NativeReferenceEvent(
                simfile_id=1,
                selected_chart_key="synthetic/chart.dtx",
                selected_chart_content_hash=sha256_hex(b"HPA-1061 synthetic chart identity"),
                source_audio_key="synthetic/audio.wav",
                source_audio_content_hash=audio_hash,
                source_order=0,
                measure=1,
                position=0.0,
                lane_id="13",
                note_id="synthetic-kick",
                chart_time_sec=0.5,
                audio_time_sec=0.5,
            ),
        )
    )
    audio = CanonicalAudio(
        path=Path("synthetic/audio.wav"),
        source_audio_id="1",
        source_audio_sha256=audio_hash,
        input_view_id=identity.input_view_id,
        input_audio_sha256=audio_hash,
        byte_length=88244,
        sample_rate=44100,
        channel_count=1,
        sample_width_bytes=2,
        audio_frame_count=44100,
    )
    event = NativeEvent(
        prediction_time, "midi_36", 15, 36, {"upstream_8hit_group_id": "kick"}, 0.9, 100
    )
    mapped, _ = map_oaf_prediction(NativePrediction(audio, descriptor, (event,)))
    artifact = read_prediction_artifact(render_prediction_artifact(mapped))
    success = cohort_item_from_artifacts(identity, "1", reference, artifact)
    failed = cohort_item_without_prediction(
        identity, "2", None, status="failed", failure_reason="prediction_missing"
    )
    write_cohort_reports(score_cohort(identity, (success, failed)), output_dir)

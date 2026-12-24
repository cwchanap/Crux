# Colab stem pilot findings

Three of four stem comparisons met the predeclared expansion screen. Both stem views passed for OaF. HTDemucs passed for MuScriptor by 0.000572 above the pooled F1 threshold. The pilot measured agreement with authored drum charts for 30 fixed candidates awaiting listening review (`fixed_candidates_not_listening_reviewed`).

## Evidence revisions

The live Colab runs, managed QA log, Drive interruption receipt, and seven verified DagsHub runs below come from scientific revision `4644f3eb899d05fab0798ce0927cd9852590075a`. That revision used notebook SHA-256 `0a74fc9dbad4485ad579b9ec8e587b1b56489286fef5256ce6bdb30d569ee1f9`, published the paired summary in `crux.oaf-muscriptor-comparison/v1`, and recorded the interruption against its flat MuScriptor prediction cache. [Notebook at the scientific revision](https://github.com/cwchanap/Crux/blob/4644f3eb899d05fab0798ce0927cd9852590075a/notebooks/stem_benchmark_colab.ipynb)

Managed Colab replayed the retained cohort reports at implementation revision `b55abbc5308559ab29fdd944281f21b2a76c9a7e`. All seven v2 comparisons paired the same 30 candidates and reproduced the historical metrics and expansion decisions. Two publish calls returned the same v2 DagsHub run. Colab read back 1,301 metrics and checked all 36 artifact hashes. [Verification receipt](../../artifacts/benchmark/hpa-319/september/colab-final/managed-v2-verification.json) · [v2 DagsHub run](<https://dagshub.com/cwchanap/Crux.mlflow/#/experiments/0/runs/61448861da874745b628913bbad27878>)

A three-song fixture on the managed Colab VM exercised the updated notebook's interruption and restore functions using VM storage and `rsync`. The notebook stopped the fixture process after one prediction, verified the recovered bytes, preserved the original timing after an incomplete transfer, and rejected a corrupted receipt. The prepared WAV staging regressions passed for both runners on the same VM.

## Methods and populations

The GPU phase prepared the shared Spleeter 4-stem and HTDemucs drum inputs and ran the locked MuScriptor medium checkpoint with CUDA float32. The CPU phase ran all three views with the TensorFlow 2.15.1 OaF backend. Both models consumed the same prepared mono 44.1 kHz PCM16 bytes for each song and view. MuScriptor weights use the CC BY-NC 4.0 license.

| Cohort | Status | Total | Successful | Failed | Skipped | Quarantined | Absolute raw ±50 ms event F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OaF · full mix | complete | 30 | 30 | 0 | 0 | 0 | 0.195877 |
| OaF · Spleeter | complete | 30 | 30 | 0 | 0 | 0 | 0.365693 |
| OaF · HTDemucs | complete | 30 | 30 | 0 | 0 | 0 | 0.620573 |
| MuScriptor · full mix | complete | 30 | 30 | 0 | 0 | 0 | 0.753489 |
| MuScriptor · Spleeter | complete | 30 | 30 | 0 | 0 | 0 | 0.700399 |
| MuScriptor · HTDemucs | complete | 30 | 30 | 0 | 0 | 0 | 0.774061 |

All seven paired comparisons retained every candidate, with defined primary song F1 on both sides.

## Primary paired results

Each row pools true positives, false positives and false negatives over its own success intersection. P/R/F1 are event-micro precision, recall and F1 at raw ±50 ms. Positive deltas favor the right-hand pipeline.

| Comparison | Paired | Left P/R/F1 | Right P/R/F1 | ΔF1 |
| --- | --- | --- | --- | --- |
| MuScriptor · full mix → MuScriptor · HTDemucs | 30 | 0.786917 / 0.722785 / 0.753489 | 0.806837 / 0.743845 / 0.774061 | +0.020572 |
| MuScriptor · full mix → MuScriptor · Spleeter | 30 | 0.786917 / 0.722785 / 0.753489 | 0.752865 / 0.654769 / 0.700399 | -0.053090 |
| OaF · full mix → MuScriptor · full mix | 30 | 0.288719 / 0.148216 / 0.195877 | 0.786917 / 0.722785 / 0.753489 | +0.557612 |
| OaF · full mix → OaF · HTDemucs | 30 | 0.288719 / 0.148216 / 0.195877 | 0.803115 / 0.505643 / 0.620573 | +0.424696 |
| OaF · full mix → OaF · Spleeter | 30 | 0.288719 / 0.148216 / 0.195877 | 0.724076 / 0.244618 / 0.365693 | +0.169816 |
| OaF · HTDemucs → MuScriptor · HTDemucs | 30 | 0.803115 / 0.505643 / 0.620573 | 0.806837 / 0.743845 / 0.774061 | +0.153488 |
| OaF · Spleeter → MuScriptor · Spleeter | 30 | 0.724076 / 0.244618 / 0.365693 | 0.752865 / 0.654769 / 0.700399 | +0.334706 |

## Expansion decisions

Each stem comparison needs at least 24 songs with defined paired raw ±50 ms F1, at least +0.02 pooled F1 on exactly those songs, and wins on at least 60% of them. A win is a positive six-decimal per-song F1 delta. Fewer than 24 defined pairs is inconclusive.

| Comparison | Defined | Undefined | Wins / ties / losses | Win share | Defined pooled ΔF1 | Screen |
| --- | --- | --- | --- | --- | --- | --- |
| MuScriptor · full mix → MuScriptor · HTDemucs | 30 | 0 | 21 / 0 / 9 | 70.0% | +0.020572 | pass |
| MuScriptor · full mix → MuScriptor · Spleeter | 30 | 0 | 4 / 0 / 26 | 13.3% | -0.053090 | does not pass |
| OaF · full mix → OaF · HTDemucs | 30 | 0 | 29 / 0 / 1 | 96.7% | +0.424696 | pass |
| OaF · full mix → OaF · Spleeter | 30 | 0 | 29 / 0 / 1 | 96.7% | +0.169816 | pass |

A pass supports considering a separately scoped larger experiment. The threshold guides spending on this fixed slate. These results describe agreement with the frozen charts and leave full-corpus performance open.

## Supporting tolerances, alignment and class coverage

Aligned scores are timing diagnostics. Mean song and class deltas average the defined raw ±50 ms rows. Each class row represents one song and class. With Spleeter, MuScriptor’s F1 changed by +0.024192 at raw ±30 ms and −0.053090 at the primary ±50 ms tolerance. With HTDemucs, its raw ±50 ms gain was +0.020572 and its aligned gain was +0.015876. The cohort and comparison artifacts retain absolute per-class results and counts of excluded prediction-only classes.

| Comparison | Raw ±30 ΔF1 | Raw ±100 ΔF1 | Aligned ±30 | Aligned ±50 | Aligned ±100 | Mean song ΔF1 | Mean class-row ΔF1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MuScriptor · full mix → MuScriptor · HTDemucs | +0.074736 | +0.018410 | +0.015354 | +0.015876 | +0.018195 | +0.022918 | +0.016373 |
| MuScriptor · full mix → MuScriptor · Spleeter | +0.024192 | -0.054901 | -0.063146 | -0.058458 | -0.055176 | -0.049651 | -0.081643 |
| OaF · full mix → MuScriptor · full mix | +0.399535 | +0.565705 | +0.567353 | +0.567708 | +0.565346 | +0.522638 | +0.463515 |
| OaF · full mix → OaF · HTDemucs | +0.420955 | +0.426797 | +0.423553 | +0.424145 | +0.426440 | +0.401415 | +0.284410 |
| OaF · full mix → OaF · Spleeter | +0.167333 | +0.170136 | +0.169381 | +0.171416 | +0.170907 | +0.176921 | +0.079640 |
| OaF · HTDemucs → MuScriptor · HTDemucs | +0.053316 | +0.157318 | +0.159154 | +0.159439 | +0.157101 | +0.144142 | +0.193294 |
| OaF · Spleeter → MuScriptor · Spleeter | +0.256394 | +0.340668 | +0.334826 | +0.337834 | +0.339263 | +0.296067 | +0.302232 |

## Preparation, inference and storage

Each view’s preparation row is charged once across both models. Cold separator seconds sum observed uncached separations. A dash means no observation. Storage figures count canonical files and distinct native-stem content.

| View | Ready / failed | Cold observations | Cache hits | Cold separator s | Canonical bytes | Native stem bytes |
| --- | --- | --- | --- | --- | --- | --- |
| full_mix | 30 / 0 | 0 | 0 | — | 691166280 | 0 |
| htdemucs | 30 / 0 | 30 | 0 | 659.374 | 691185950 | 1382370580 |
| spleeter | 30 / 0 | 30 | 0 | 931.697 | 691166292 | 1382332284 |

| Cohort | Inferred / resumed | Cold timed | Cold inference s | Measured RTF | Final wall s | Scoring s | Observed sep. + model s | Peak RSS MiB | Device peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OaF · full mix | 27 / 3 | 27 | 882.233 | 0.12844 | 987.140 | 41.398 | 882.233 | — | — |
| OaF · Spleeter | 30 / 0 | 30 | 975.492 | 0.12448 | 1058.191 | 34.896 | 1907.189 | — | — |
| OaF · HTDemucs | 30 / 0 | 30 | 1041.618 | 0.13292 | 1164.684 | 55.703 | 1700.992 | — | — |
| MuScriptor · full mix | 27 / 3 | 27 | 2168.838 | 0.31575 | 2364.862 | 59.425 | 2168.838 | 2914.2 | — |
| MuScriptor · Spleeter | 30 / 0 | 30 | 1475.035 | 0.18823 | 1644.567 | 54.842 | 2406.732 | 2916.7 | — |
| MuScriptor · HTDemucs | 30 / 0 | 30 | 1590.080 | 0.20291 | 1771.785 | 58.836 | 2249.454 | 2916.0 | — |

Measured real-time factor divides cold inference seconds by the corresponding audio duration. Final wall time covers the cohort command, including cache reuse and scoring. The separate pipeline sums each include the view’s full separation cost. Across both models, charge that shared preparation once. Missing peak-memory observations are shown as dashes. These measurements reflect the named Colab CPU and T4 configurations.

## Execution and reproducibility

The frozen reference-manifest SHA-256 is `4f5d5e859650cb78a9f78697e8f19ab1ac3e7ea3c86dbea0e1f00c876357c7a3` and the timing-manifest SHA-256 is `372979d42fff94438fe8d844fca2770d430a3c0898a306a4bc46bd8b2887e38f`.

Runtime and input provenance below use 12-character SHA-256 prefixes. The archive retains complete digests and the selected separator model/environment lock companions.

| Cohort | Input manifest | Separator lock | Model lock | Runtime or environment | Final snapshot |
| --- | --- | --- | --- | --- | --- |
| OaF · full mix | abf0bcf78e3c | — | 2a69fe456dd7 | b9431f8cb31e | 80717e2be761 |
| OaF · Spleeter | 33a33ad5fb12 | 686e34c799ec | 2a69fe456dd7 | b9431f8cb31e | e00761b71bc2 |
| OaF · HTDemucs | 11155d2e99ba | 756c26f2c2db | 2a69fe456dd7 | b9431f8cb31e | 076ba12a68e5 |
| MuScriptor · full mix | abf0bcf78e3c | — | 11c487bec8b3 | a869b348cd78 | fd368a782ff0 |
| MuScriptor · Spleeter | 33a33ad5fb12 | 686e34c799ec | 11c487bec8b3 | a869b348cd78 | a3a0c4e421a4 |
| MuScriptor · HTDemucs | 11155d2e99ba | 756c26f2c2db | 11c487bec8b3 | a869b348cd78 | 1ad1f847323b |

The replacement NVIDIA T4 matched both original separator attestations. OaF used a single managed Colab CPU runtime with CPython 3.11.17 after restoring the GPU checkpoint from Drive.

The live integration drill interrupted the MuScriptor HTDemucs run after simfile 85. A checked Drive sync and clean VM-local restore preserved the exact prediction bytes. The resumed run reused that artifact and inferred the other two songs.

Final preparation logged an rsync exit 24 when two temporary WAV paths disappeared during a background copy. All three finalized manifests and metrics sidecars matched Drive byte-for-byte. Both stages used a bounded retry for the vanished-source status and still required a successful copy. The recovered GPU run reused the completed preparation and retained the original cold measurements.

Integration and final canonical WAV hashes differed for IDs 85, 135 and 276 in each stem view under the same lock. The final caches used separate output roots. Both models reused the three full-mix predictions with matching canonical bytes and compatible runner identities. All four stem cohorts inferred every song from the final prepared WAVs.

These overlapping integration and final rows recorded different canonical input bytes. The table abbreviates the hashes to 12 hex characters. The bundled snapshots retain the complete digests.

| View | Simfile ID | Integration SHA-256 | Final SHA-256 | Recorded by |
| --- | --- | --- | --- | --- |
| htdemucs | 135 | d1e263f5ab7f | 74729fc101e4 | oaf, muscriptor |
| htdemucs | 276 | 256378c6420b | faf7b7e26b5f | oaf, muscriptor |
| htdemucs | 85 | 6e2462ad4553 | 727d53f2efc2 | oaf, muscriptor |
| spleeter | 135 | 5d748316ccd6 | 3c0f5a01c7bc | oaf, muscriptor |
| spleeter | 276 | 52b6f4f7d564 | 4779fd0c1b3f | oaf, muscriptor |
| spleeter | 85 | 9cd82410b780 | 76af6776843f | oaf, muscriptor |

Scope SHA-256 `e215d8070d38b325b66a6dbaccbfbbe291c965eb683e6922b4692574ef06f666`. Evidence ZIP SHA-256 `d991aa41ecc2e0c4437e65850da977880371861d6c9ab03728263e880c1c062d`. The archive index binds each cohort and final snapshot to its projection fingerprint, prepared manifest and selected separator lock. [Retained evidence ZIP](<../../artifacts/benchmark/hpa-319/september/colab-final/final-evidence.zip>)

Managed Colab passed all 1,450 focused tests at the scientific revision, plus `ruff check .`, `ruff format --check src tests`, and `pylint --errors-only src`. The notebook with the Drive retry and final-cache changes passed a separate Ruff check. [Managed check log](../../artifacts/benchmark/hpa-319/september/colab-final/qa.log)

[Original September scope](../../artifacts/benchmark/hpa-319/september/oaf-fixed-candidate-metrics/scope.json) · [Feasibility evidence](stem-pilot-colab.md#measured-task-0-feasibility-evidence) · [Drive interruption and restore](../../artifacts/benchmark/hpa-319/september/colab-integration/interrupt-restore.json) · [Six-cohort integration receipt](../../artifacts/benchmark/hpa-319/september/colab-integration/drive-integration-accepted.json) · [Completed GPU and CPU phases](https://github.com/cwchanap/Crux/blob/d8fd6f4f9c3731d061665c90373072f981e6b9ce/artifacts/benchmark/hpa-319/september/colab-final/colab-phases.png)

## DagsHub publication

Both publication passes returned the same seven completed run IDs in the `crux-benchmark` experiment. On each pass, Colab checked each run’s finished state, tags, metrics, artifact names and all 66 artifact SHA-256 hashes. It regenerated all seven comparisons between passes. The six cohort runs each contain five artifacts. The paired summary contains 36, including all 28 pair files. [Verified publication receipt](../../artifacts/benchmark/hpa-319/september/colab-final/publication.json)

Experiment ID `0`. The notebook measured 694.803 seconds from the start of the first publication pass through fresh readback, regeneration and the second verified pass. This interval ends before the final Drive checkpoint.

| Record | Verified remote run |
| --- | --- |
| OaF · full mix | [5ed067111e0a4aa8ad1e0268d79cec01](<https://dagshub.com/cwchanap/Crux.mlflow/#/experiments/0/runs/5ed067111e0a4aa8ad1e0268d79cec01>) |
| OaF · Spleeter | [a068825639be45f08c22acae448f95bf](<https://dagshub.com/cwchanap/Crux.mlflow/#/experiments/0/runs/a068825639be45f08c22acae448f95bf>) |
| OaF · HTDemucs | [541eb7f3983e480584260e0bac94feed](<https://dagshub.com/cwchanap/Crux.mlflow/#/experiments/0/runs/541eb7f3983e480584260e0bac94feed>) |
| MuScriptor · full mix | [fb8d001fa8bd4b65993e5ffc5c42921e](<https://dagshub.com/cwchanap/Crux.mlflow/#/experiments/0/runs/fb8d001fa8bd4b65993e5ffc5c42921e>) |
| MuScriptor · Spleeter | [73193cf346484677b2c85849dce1053f](<https://dagshub.com/cwchanap/Crux.mlflow/#/experiments/0/runs/73193cf346484677b2c85849dce1053f>) |
| MuScriptor · HTDemucs | [a564606fe52f4c35b65ba413b12203f1](<https://dagshub.com/cwchanap/Crux.mlflow/#/experiments/0/runs/a564606fe52f4c35b65ba413b12203f1>) |
| Paired summary | [79db6a07a5904b7e841857085700859f](<https://dagshub.com/cwchanap/Crux.mlflow/#/experiments/0/runs/79db6a07a5904b7e841857085700859f>) |

[DagsHub cohort capture](<https://github.com/cwchanap/Crux/blob/d8fd6f4f9c3731d061665c90373072f981e6b9ce/artifacts/benchmark/hpa-319/september/colab-final/dagshub-runs.jpg>) · [DagsHub comparison capture](<https://github.com/cwchanap/Crux/blob/d8fd6f4f9c3731d061665c90373072f981e6b9ce/artifacts/benchmark/hpa-319/september/colab-final/dagshub-summary.jpg>)

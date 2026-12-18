# Part E serving and responsible AI

## API serving and validation

FastAPI loads the two fitted pipelines and the cancellation threshold once per
application startup. Order requests contain only the nine raw fields consumed
by the trained pipelines. Each pipeline runs its embedded `build_features`
transformer with the saved restaurant frequencies from training. The API
reports the SHA-256 of each saved pipeline as its model version. Load the
repository's saved joblib artifacts from a trusted source.

| Method and path | Behavior |
| --- | --- |
| `GET /` | Welcome message |
| `GET /health` | Returns `{"status":"ok"}` |
| `GET /info` | Raw input list and each model's name, version and feature list |
| `POST /predict/eta` | Estimated minutes and model version |
| `POST /predict/cancel-risk` | Probability, saved threshold, binary flag and model version |
| `POST /support/ask` | Protected answer, refusal status, policy IDs and guardrail decisions |

Pydantic requires at least one item, finite order value and distance, positive
distance, an order timestamp in local time, and a weather value of `clear`,
`rain`, or `heavy_rain`. It rejects unexpected fields. Support questions must
contain between 1 and 2,000 characters after trimming whitespace.

The support route and Part D's text-only interface share the same response
function. It checks content and instruction overrides first. For eligible
requests it uses dense similarity to decide whether to refuse, then uses the
reranked policy passages for generation and sanitizes the output. A null
guardrail decision indicates the corresponding check was skipped. Support
checks use the rebuilt Chroma collection and the cached Part D CPU snapshots,
with commands in the README.

The API tests use TestClient as a context manager, which runs the startup
loader. For prediction parity, the test uses five eligible held-out orders,
including one on either side of the saved cancellation threshold. Fixture
selection covers both flag outcomes without changing the model or threshold.

| Check | Observed result |
| --- | --- |
| Valid requests | All six endpoints returned HTTP 200 |
| Invalid inputs | Zero items, unsupported weather and null weather returned HTTP 422 on both prediction routes |
| ETA prediction parity | Maximum absolute difference 0 minutes across five orders |
| Cancellation probability parity | Maximum absolute difference 0 across five orders |
| Cancellation flags | `[1, 0, 0, 0, 0]` at the saved threshold of 0.62 |
| Override fixture | Refused before policy retrieval |

## Packaging and release checks

The Python 3.12 slim image installs the pinned requirements, including CPU PyTorch, before copying application code.
Uvicorn listens on 0.0.0.0 port 8000. PowerShell could not find Docker, so the image remains untested.
Local Uvicorn returned HTTP 200 and `{"status":"ok"}`. Health checks API startup only.
With the image's support setting enabled locally, a policy question returned `refused=true` and no sources.
The default image omits both Chroma storage and the model cache.

Run `python -m mlops.pipeline_gates` from the root with `PYTHONPATH=.`.
The two fitted preprocessors encode the same inputs differently. ETA drops a reference category for each categorical feature, while cancellation retains every category.

| Gate | Result on saved splits |
| --- | --- |
| Data | PASS. All 29 ETA and 34 cancellation columns were finite and varied after preprocessing. Both binary classes occurred, with 626 of 9,568 orders in the minority (6.5426%). |
| Model | PASS. The training-mean baseline had test RMSE 14.749624 minutes versus 6.110596 for the saved ETA model, a 58.57% reduction. Cancellation average precision was 0.253664 against twice the test positive rate (0.131271). All probabilities were finite. |
| Output | PASS. All 2,392 labels were binary using probability >= 0.62. Minimum ETA was 23.563938 minutes. |

The configurable 5% minimum can be lowered for naturally rare events because a representative sample may legitimately fall below it.
The normal command exited 0. Setting only `items` to 1 in a temporary training copy triggered both constant-column checks and exit 1.
The other gates passed on unchanged test predictions. See the [commands and outputs](../docs/verification_log.md).

## Service monitoring

Each POST to the two prediction routes appends one UTC record with a model file hash, endpoint,
prediction, confidence score and elapsed milliseconds. Invalid requests and inference errors increment the
error counter and use null for prediction and confidence. Successful predictions increment a separate counter.
No input fields, headers, identifiers or exception messages enter the log.

- ETA records minutes. The confidence score is 1 / (1 + RMS z-score) for items, distance and order value, using the fitted training scaler. Inputs near training means score higher, but this ignores other features and cannot estimate prediction error.
- Cancellation records the binary flag. Confidence is the absolute distance between the model score and the saved 0.62 threshold. A large margin indicates a decision farther from the cutoff. Neither score estimates a calibrated probability of correctness.

A lock protects appends, counters, the latest 100 successful cancellation flags and the latest 10,000 latency samples.
The gauge is undefined before the first cancellation prediction. Metrics reset on startup and are local to one worker.
The file persists across runs and needs writable storage. The timer includes validation and inference through response creation, excluding log writes and network transfer.

### Measured latency

The seed-42 TestClient run used complete order inputs sampled without replacement, with three cancellation calls and two ETA calls per group of five.
The final 100 cancellation predictions included 10 flags.

| Requests | ETA | Cancellation | Successes | Errors | Flag rate | P50 ms | P95 ms | P99 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 200 | 80 | 120 | 200 | 0 | 10% | 21.5183 | 32.4448 | 34.0245 |

P99 matters more than the average for timeout planning because the average can hide delays experienced by the slowest one percent of requests.
These sequential local measurements do not establish production performance under concurrent traffic.

## Input drift

We compared 9,568 training rows with 2,392 test rows. For each numeric field we ignored missing values, ran a two-sided two-sample KS test and used training deciles for PSI.
We removed duplicate boundaries and extended the outer bins to infinity in both directions. Internal edges belong to the bin on their right.
For each bin we replaced zero shares with 0.0001 and summed (actual minus reference share) times the natural log of their ratio.
Weather uses clear, rain, heavy_rain and missing, including 193 missing training values and 46 missing test values.
PSI below 0.1 means no drift, 0.1 to 0.2 inclusive means monitor and above 0.2 means significant drift.

### Training versus original test

| Input | Bins | KS | KS p-value | PSI | Classification |
| --- | ---: | ---: | ---: | ---: | --- |
| items | 6 | 0.008048 | 0.99962 | 0.000744 | No drift |
| order_value_inr | 10 | 0.013273 | 0.88611 | 0.001676 | No drift |
| distance_km | 10 | 0.014177 | 0.84707 | 0.003085 | No drift |
| prep_time_min (not a model feature) | 10 | 0.014361 | 0.83238 | 0.002971 | No drift |
| rider_load (not a model feature) | 5 | 0.004769 | 1 | 0.000899 | No drift |
| promo_used | 1 | 0.008048 | 0.99962 | 0.000000 | No drift |
| weather | 4 | N/A | N/A | 0.000682 | No drift |

All PSI values were below 0.1. The single promo bin always yields zero PSI, so it cannot detect changes in promotion frequency. The KS statistic still compares the underlying values, although ties limit interpretation of its p-value.

### Training versus shifted test

| Input | Bins | KS | KS p-value | PSI | Classification |
| --- | ---: | ---: | ---: | ---: | --- |
| items | 6 | 0.008048 | 0.99962 | 0.000744 | No drift |
| order_value_inr | 10 | 0.013273 | 0.88611 | 0.001676 | No drift |
| distance_km | 10 | 0.617845 | 3.4091e-321 | 4.894525 | Significant drift |
| prep_time_min (not a model feature) | 10 | 0.014361 | 0.83238 | 0.002971 | No drift |
| rider_load (not a model feature) | 5 | 0.004769 | 1 | 0.000899 | No drift |
| promo_used | 1 | 0.008048 | 0.99962 | 0.000000 | No drift |
| weather | 4 | N/A | N/A | 0.232559 | Significant drift |

We added 4 km to every observed distance in memory. With seed 42 we relabelled 414 non-heavy-rain rows including five missing weather values, raising heavy rain from 184 to 598 rows (25%).
Both changed features crossed 0.2 and the other inputs retained their original scores. This simulation shows input changes alone and provides no evidence of accuracy loss.

### Retraining policy

Investigate PSI above 0.2 for data errors and monitor persistent changes against ETA RMSE and cancellation average precision once labels arrive.
Retrain only if validated drift coincides with sustained performance degradation, then require the replacement to pass release gates on fresh held-out data before deployment.

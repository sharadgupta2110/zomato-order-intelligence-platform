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

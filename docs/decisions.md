# Engineering decisions and risk register

| Context | Decision | Consequence |
| --- | --- | --- |
| Checkout precedes kitchen completion and rider assignment. | Exclude realised preparation time, rider load, refunds and future outcomes. Store training restaurant counts inside both pipelines. | The API can reproduce training features. A new restaurant has zero observed frequency, so review performance on new listings. |
| ETA candidates differ in complexity and validation error. | Select Lasso ETA-033 from training evidence and refit on all training data. | The small linear model is easy to inspect but may miss nonlinear traffic effects. |
| Cancellations are rare and a miss costs eight times a false alarm. | Keep weighted XGBoost and freeze 0.62 from the five-fold out-of-fold sweep. | It supports SHAP explanations and strong ranking. The neural challenger had slightly lower test cost, so collect more labelled evidence before switching. |
| A rare policy name and a paraphrase may retrieve different results. | Fuse BM25 and dense rankings by reciprocal rank, then rerank ten candidates with a cross-encoder. | MRR rose from 0.743229 to 0.861979 at unchanged Hit Rate@3. CPU inference takes additional time. |
| A plausible answer can contradict policy or follow malicious instructions. | Combine keyword and local model checks, a 0.25 similarity gate and output filtering. | The combined injection check missed four attacks and flagged two benign cases in the fixtures. Keep support escalation available. |
| The CPU image omits weights and Chroma. | Default to controlled refusal for ordinary policy questions until operators provision and test both resources. | A healthy prediction service can still lack grounded support. Test the two capabilities separately. |

## Risks to review before live use

| Risk and signal | Potential impact | Mitigation |
| --- | --- | --- |
| Drift, especially PSI above 0.2 | Late estimates or missed cancellations | Check upstream data, wait for labels, compare segment errors and rerun release gates before replacement. |
| Selection ratio below 0.80 and uneven recall | Unequal burden or missed support | Review city samples and contact preferences. Test mitigation on new validation data and prohibit automatic cancellation. |
| Linkage through precise log times or ticket text | Disclosure of customer activity | Omit identifiers and payloads, restrict log access, set retention limits and redact live ticket text. |
| Unsupported policy claims or stale index | Incorrect refund advice | Version policies, rebuild the index after changes, inspect retrieved evidence and escalate uncertain cases. |
| Prompt injection or unsafe output | Policy bypass or disclosure | Keep layered checks, add adversarial examples and restrict assistant access to read-only policy text. |
| High P99, unavailable models or unwritable logs | Slow or failed requests | Probe each route, alert on errors and disk pressure, provision capacity and retain a tested rollback version. |

These controls include proposed operational safeguards. The capstone runs locally and does not operate a live alerting or retention service.

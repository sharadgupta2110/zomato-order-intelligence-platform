# Project guide · from checkout to evidence

**Guide** · [Handbook](02_TECHNICAL_HANDBOOK.md) · [Code](03_CODE_WALKTHROUGH.md) · [Diagrams](04_ARCHITECTURE.md) · [Manual](05_USER_GUIDE.md) · [Viva](06_VIVA_AND_INTERVIEW.md)

**On this page** · [Three ways to explain the project](#three-ways-to-explain-the-project) · [Follow one order](#follow-one-order) · [Five connected parts](#five-connected-parts) · [Data dictionary](#data-dictionary) · [Glossary](#glossary) · [Study plans](#study-plans)

**Read this first.** A customer orders dinner. Which facts are known now, which facts arrive later, and what decision would change if our prediction were wrong? These three questions explain most of this project.

This is a synthetic educational system. The records, policies, costs and experiments belong to the capstone. The Zomato name describes the scenario. There is no evidence of access to the company's internal systems, live users, routing engine, refund tools or production infrastructure. No public application deployment is assumed. Use this guide to develop your own explanation of the AI-assisted work.

## Three ways to explain the project

### Thirty seconds

At checkout, a customer wants a realistic delivery estimate. A support team wants to know which orders might need help. This capstone uses fictional food orders to answer both questions. It also searches a small policy library before answering support questions. I can show you what the models predict, how we checked them and where an agent should still intervene.

### One minute

Imagine placing an order in Hyderabad just before seven, in the rain. The app knows the basket, the restaurant and the distance. It cannot know exactly how long the kitchen will take. This project learns from past synthetic orders to estimate minutes using only information available at checkout. A second model scores cancellation risk. A high score can prompt a conversation with the customer. It cannot cancel the order. Separately, the support assistant looks up fictional policies before drafting an answer. The same Python service exposes these three capabilities. The time model reduced a squared-error measure by about 59% against a simple average-time estimate. The risk model still produces many false alerts. That is why the project includes cost analysis, city comparisons and checks after deployment.

### Three minutes with the order example

Start with the one-minute introduction. Then show the [order table](../../data/orders.csv) and explain the following in your own words.

A table can look ready while still answering the wrong question. This one contains repeated orders, text amounts with currency symbols and dates written in two different ways. More subtly, it records whether a refund happened. Almost every analyst would like a strong predictor of cancellation. A refund looks like one, but it happens too late. The first design choice is therefore the moment of prediction.

Once the records are clean, we hold back about a fifth for evaluation. The time model competes with a simple rule that gives everyone the same average. Its typical absolute error on held-out orders was about 4.65 minutes. That average does not guarantee delivery within five minutes. For our rainy Hyderabad order the estimate was almost eight minutes too high.

Cancellation is rarer. If we predicted no cancellations, we would still classify more than 93 percent of orders correctly. We instead compare how well each model brings real cancellations to the top of a list. To turn the list into a decision we compare the assumed cost of a missed case with the cost of bothering someone unnecessarily. Even then, most alerts are false, so a flag should prompt assistance.

The project also groups customers, detects unusually large baskets and recommends restaurants using an independent panel of ratings. Those analyses run offline. For a policy question, the assistant combines exact words with meaning, checks whether the match is strong enough, then reads the best passages. It can still get answers wrong.

Finally, tests compare the web service against the saved models and simulate changing inputs. The most important result to discuss is a limitation. The system detects a substantially different share of cancellations across cities. Before trying this with real customers, I would investigate whether the service would treat people differently and test mitigations with new evidence.

### Five minutes with a demonstration

Use the three-minute explanation, then spend two minutes demonstrating the [tested requests](05_USER_GUIDE.md#prediction-demo). At minute three, show the nine request fields. At minute four, compare the response to the observed outcome, look up a policy and explain one refusal. Finish with the cost of an error. The [presentation notes](06_VIVA_AND_INTERVIEW.md#presentation) give a longer rehearsal plan.

## Follow one order

**Observed synthetic row.** Find order `100376` in [test.csv](../../data/test.csv). This is a reporting example using already selected models. It is not a training decision.

| Moment | Available facts | What the software does |
| --- | --- | --- |
| Checkout | Hyderabad, 22 January 2026 at 18:56, restaurant 61, 3 items, INR 566, 3.63 km, rain, card, no promotion | Validates the nine inputs. Order and customer identifiers stay out of the request. |
| Enrichment | Restaurant 61 sells desserts, has rating 4.6 and historical average prep 16.3 minutes | Looks up restaurant data and 45 training orders for that restaurant. The 18:00 hour falls outside 19–21. Distance is medium. |
| Prediction | Only checkout information and fitted transformations | Lasso estimates 51.8329 minutes. The cancellation score is 0.253078, below 0.62. The flag is 0. |
| Later | Observed kitchen time 15.9, rider load 1, delivery 44 minutes, no cancellation, no refund | Time error is 51.8329 − 44 = +7.8329 minutes. This order is a correct negative for cancellation. |
| Review | A team could compare results once outcomes arrive | The API stores limited prediction records. It does not automatically join later outcomes to those records. |

**Illustration.** Suppose the customer asks about a missing dessert. They can ask the assistant a general policy question. It has no connection to that customer's order and cannot check their eligibility. A human operator would need a separate authorised system. Customer segments and recommendations are also separate analyses, not extra calls made by the checkout route.

**Read-only exercise.** Run Python examples from the repository root with the existing environment. In PowerShell, `.\.venv\Scripts\python.exe -B` starts an interactive interpreter. Only load artifacts you trust.

```python
import pandas as pd
import joblib
from src.features import ORDER_INPUTS

test = pd.read_csv("data/test.csv")
row = test.loc[test.order_id == 100376]
assert len(row) == 1
x = row.loc[:, list(ORDER_INPUTS)]
eta = joblib.load("models/eta_pipeline.joblib")
risk = joblib.load("models/cancel_pipeline.joblib")
print(eta.predict(x)[0], risk.predict_proba(x)[0, 1])
print(eta.named_steps["features"].transform(x).T)
```

The filter keeps one two-dimensional row. Selecting `ORDER_INPUTS` prevents future outcomes from being passed in. The second probability column is the positive class. The transpose `.T` makes the constructed features easier to inspect. Compare [feature code](../../src/features.py#L30-L55) and the [route handlers](../../app/main.py#L111-L130).

## Five connected parts

| Part | Question and business decision | Implementation and verified result | Main caution |
| --- | --- | --- | --- |
| A | Can we trust these records? | [Audit](../../reports/partA_data_audit.md) removes 400 exact duplicates and 40 impossible orders, leaving 11,960. | An extreme basket can still be a valid observation. |
| B1 | How many minutes should checkout display? | [Lasso](../../reports/partB_eta_model.md), a weighted sum that shrinks unnecessary effects, reduced root mean squared error from 14.749624 to 6.110596 minutes. Lower is better. | Pune had the highest city error. Averages hide late deliveries. |
| B2 | Which customers might need contact? | [Weighted boosted trees](../../reports/partB_cancel_risk.md) achieved average precision 0.253664 against a positive share of 0.065635. Higher is better. | Ranking quality and the usefulness of a specific contact policy differ. |
| B3 | Should a neural network replace the tree model? | [Challenger](../../reports/partB_neural_challenger.md) matched recall and slightly lowered estimated cost but ranked worse, at 0.204874 average precision. | A single synthetic comparison is weak evidence for switching. |
| C | Who behaves similarly, which baskets stand out and what could we recommend? | [Offline analysis](../../reports/partC_customer_intelligence.md) found three segments. The item-based rating error was 1.005450 against 1.175105 for a global average. | The perfect basket detection result concerns deliberately large injections. |
| D | Which team handles a ticket, and which policy informs a reply? | [Support evaluation](../../reports/partD_support_assistant.md) measured 80% versus 94% triage accuracy without and with examples. Reranked search found the expected policy in the top three for 14 of 16 questions. | Finding the right text does not guarantee a correct answer. |
| E | Can we operate and question the system? | [Service report](../../reports/partE_serving_and_responsible_ai.md) covers model versions, API tests, release checks, monitoring and a city selection ratio of 0.697712. | This falls below the 0.80 review trigger. |

A supplies B with order splits. C uses cleaned orders, separate profiles and ratings. D uses tickets and policies. E serves B and D. Only the time estimate, cancellation score and support answer have business POST routes. Use the [flow diagrams](04_ARCHITECTURE.md) to distinguish these paths.

### Is a cheaper classifier a profitable intervention?

The exercise prices a missed cancellation at INR 120 and a false flag at INR 15. Missing one cancellation therefore costs as much as eight false flags under this assumption. At the saved rule, 85 misses and 310 false flags imply INR 14,850 for 2,392 orders. Multiplying by 1,000 / 2,392 gives INR 6,208.19 per thousand, compared with INR 6,440.22 at the default cutoff. The difference is a modelling result. No message cost, staff time or prevented cancellation was observed.

**Proposed human policy.** Below 0.62, take no action. From 0.62 to below 0.66, offer confirmation. At or above 0.66, offer a human call. The estimated volumes are 840.3010, 33.8629 and 125.8361 per thousand. The service returns a single binary flag. It neither schedules calls nor cancels orders.

## Data dictionary

A CSV is a text table. A row represents one observation at a specified level of detail, called its grain. A JSON file here contains an array of records or a configuration object. A primary key uniquely identifies a row. A foreign key points to a key in another table. These are logical relationships in files, without a database enforcing them. Blank values are unknown. An integer or decimal below describes the intended value after parsing.

### How the data was made

Read [the generator](../../data/generate_data.py#L10-L167). A seed fixes a sequence of pseudo-random draws. Seed 2026 makes synthetic restaurants and three hidden types of customer. Orders sample customers and restaurants, then draw quantities, distances, loads and payment choices. Kitchen time depends on the restaurant. Delivery minutes combine distance, preparation, rider load, time, weather and random noise. A logistic rule creates a cancellation chance and a random draw produces the label.

The script then assigns refunds, enlarges 120 baskets and deliberately corrupts some rows. **Sequence matters.** The enlarged values were inserted after outcomes were drawn. A huge basket therefore need not have a cancellation label consistent with the inflated price. All orders have simulated delivery targets, including cancelled orders. A real dataset may have no completed delivery time for such cases. The generator contains its own sampling seeds 1 and 3 for copying and shuffling. Subsequent project randomisation generally uses 42.

### Order records

[orders.csv](../../data/orders.csv) has 12,400 rows for 12,000 distinct order IDs. Examples below are from the same synthetic order. The four derived splits share these fields and add the last flag.

| Field | Type and example | Meaning, relationship and use |
| --- | --- | --- |
| `order_id` | integer 100376 | Unique after cleaning. Reference for tracking errors and truth labels. Excluded from inference. |
| `customer_id` | integer 724 | Links the customer profile. Excluded from the production predictors. |
| `restaurant_id` | integer 61 | Merchant lookup and training frequency. Numerical order carries no rank. |
| `order_ts` | text → datetime, 2026-01-22 18:56 | Also accepts day/month/year in raw data. Supplies checkout hour. |
| `city` | category Hyderabad | Five cleaned cities. Used for prediction and subgroup comparisons. |
| `items` | integer 3 | Basket quantity. Zero is an injected invalid value. |
| `order_value_inr` | mixed text → decimal 566.0 | Basket value in rupees. A raw example elsewhere is `INR 1,805`. |
| `distance_km` | nullable decimal 3.63 | Restaurant-to-customer distance. Negative values are impossible. |
| `prep_time_min` | nullable decimal 15.9 | Realised kitchen time, unavailable at checkout. Monitored separately. |
| `rider_load` | nullable count 1 | Assigned rider workload. CSV readers may load it as 1.0 due to blanks. Unavailable at checkout. |
| `weather` | nullable category rain | clear, rain or heavy_rain. The literal NA becomes missing. |
| `payment_mode` | category card | upi, card, cod or wallet. COD means cash on delivery. |
| `promo_used` | binary integer 0 | 1 means a promotion was used. |
| `delivery_time_min` | decimal 44.0 | Regression target, the minutes to predict. |
| `cancelled` | binary integer 0 | Classification target. 1 is a cancellation. |
| `refund_issued` | binary integer 0 | Recorded after outcome. Using it would leak the answer. |
| `is_value_outlier` | derived binary integer 0 | Part A value-fence flag on split files only. It is neither a confirmed fraud label nor a model input. |

### Customer and restaurant sources

| File and grain | Field | Type and example | Meaning |
| --- | --- | --- | --- |
| [customers.csv](../../data/customers.csv), 1,800 profiles | customer_id | integer 1 | Primary account key. One profile can be associated with many orders. |
| customers | city | category Delhi | Profile location, used to generate order city. |
| customers | monthly_orders | decimal 8.87 | Simulated monthly activity level. Fractional because it is a generated behavioural measure. |
| customers | avg_order_value_inr | decimal 492.26 | Typical basket spend, a clustering input. |
| customers | promo_share | fraction 0.50 | Share of orders using promotions. 0.50 means half. |
| customers | late_night_share | fraction 0.12 | Late ordering tendency. This profile was generated separately from sampled order timestamps. |
| [restaurants.csv](../../data/restaurants.csv), 240 merchants | restaurant_id | integer 1 | Primary merchant key. |
| restaurants | cuisine | category Desserts | One of six cuisines. Drives taste groups in the rating simulation. |
| restaurants | rating | decimal 3.9 | Restaurant-level score, distinct from an individual's panel rating. |
| restaurants | avg_prep_min | decimal 21.8 | Restaurant average available for estimating time at checkout. |
| restaurants | price_tier | integer 2 | Ordered tier from 1 to 3, affects generated price. |
| [anomaly_truth.csv](../../data/anomaly_truth.csv), 120 injections | order_id | integer 100333 | Reference to an injected order. Only for evaluating detection. |
| [interactions.csv](../../data/interactions.csv), 19,694 ratings | user_id | integer 1 | Independent panel member. Combined with restaurant_id this identifies a rating. |
| interactions | restaurant_id | integer 18 | One of the first 80 merchants in the simulation. |
| interactions | rating | integer 2 | Individual score from 1 to 5. Missing pairs mean unobserved preferences. |

The panel draws from 3,000 possible users, of whom 2,996 actually appear. Never join `user_id` to `customer_id` just because both contain small integers. [Relationship diagram](04_ARCHITECTURE.md#data-and-training) shows the independent branches.

### Language and support sources

| File | Field | Type and example | Role |
| --- | --- | --- | --- |
| [tickets.csv](../../data/tickets.csv), 600 cases | ticket_id | integer 1 | Case key. |
| tickets | text | string “how do I get a refund for cancelled order urgent” | Template plus optional suffix. Only 172 distinct texts across the file. |
| tickets | category | string refund | Expected routing label among delivery_delay, refund, wrong_item, payment_failure, food_quality and account. |
| [help_center.json](../../data/help_center.json), 18 policies | doc_id | string ZPOL-RF-01 | Unique policy key, also supplies category metadata. |
| help_center | text | string, refund policy for wrong or missing items | Fictional source passage for retrieval. |
| [golden_set.json](../../data/golden_set.json), 16 questions | question | string “What does ZPOL-GC-04 say?” | In-scope query used to test search and answers. No separate numeric question ID in this file. |
| golden_set | expected_doc_id | string ZPOL-GC-04 | Correct policy reference, withheld from ordinary retrieval. |
| [oos_questions.json](../../data/oos_questions.json), 8 additional cases | domain | string near or far | Four related and four unrelated cases outside the policy scope. |
| oos_questions | question | string “How do I tune a violin?” | Negative example for refusal tests. No expected policy key. |

The first eight source files across these sections come from the generator. The out-of-scope file was added for evaluation. None of the profile, merchant, panel, truth or support sources has the order table's injected missing cells.

### Which split should I open?

| File | Rows | Missing distance / prep / load / weather | Cancellations | Purpose |
| --- | ---: | --- | ---: | --- |
| [train.csv](../../data/train.csv) | 9,568 | 388 / 286 / 281 / 193 | 626 | Fit and compare models. Derive reference distributions. |
| [test.csv](../../data/test.csv) | 2,392 | 91 / 74 / 78 / 46 | 157 | Final evaluation of fixed models. |
| [train_imputed.csv](../../data/train_imputed.csv) | 9,568 | 0 / 0 / 0 / 0 | 626 | Part A summaries and tests after filling unknowns. |
| [test_imputed.csv](../../data/test_imputed.csv) | 2,392 | 0 / 0 / 0 / 0 | 157 | Verify training-derived fills on held-out data. |

The raw reader counts 493, 376 and 376 numeric blanks respectively plus 246 literal weather markers before deduplication. [Cleaning](../../src/cleaning.py#L31-L92) strips spaces, standardises cities, parses dates and prices and filters impossible rows. Training medians 3.56, 18.2 and 2 fill the three numeric fields. The most frequent weather is clear. Training quartiles 404 and 1,066 give an upper outlier fence of INR 2,059. The flags retain the values.

The [split](../../scripts/partA_clean_and_audit.py#L232-L266) keeps cancellation shares similar. A validation subset inside training helps compare choices. ETA uses 7,654 fit and 1,914 validation orders plus five-fold comparison on training. A fold is a block held aside in turn. Classification uses five stratified folds, each with similar class proportions. The neural challenger uses its own stratified validation partition. No extra permanent validation CSV is needed. Splitting by order allows repeating customers across partitions. This tests new orders rather than entirely new customer populations.

### Experiment files and configuration

Use these as a lab notebook. An empty cell can mean a metric was intentionally withheld.

| File and grain | Fields, types and interpretation |
| --- | --- |
| [ETA experiment log](../../experiments/experiment_log.csv), 86 trials and records in total | `run_id` text key such as ETA-001 or FINAL. `model` text family. `data_version` text SHA-256 fingerprint of train.csv. `params_json` JSON text of settings. `cv_rmse_mean`, `cv_rmse_std` decimal fold mean and spread, absent for the separate early-stopping trial. `val_rmse` decimal validation error. `test_rmse`, `test_mae`, `test_r2` decimal final errors and fit, populated only on FINAL. `notes` text on procedure. |
| [Classifier experiments](../../experiments/cancel_experiment_log.csv), 14 rows | Same meanings for `run_id`, `model`, `data_version`, `params_json`. `precision`, `recall`, `f1`, `roc_auc` are decimal metrics for the five candidates and blank for pruning trials. `pr_auc` and `pr_auc_sd` are mean average precision and fold spread. `scope` text candidate_cv or pruning_cv. `selected` Boolean identifies a winner within each scope. |
| [Cost sweep](../../experiments/cancel_cost_sweep.csv), 91 rows | `threshold` decimal row key. Integer counts `tn`, `fp`, `fn`, `tp` represent correct negatives, false alerts, missed cancellations and correct alerts. `precision`, `recall`, `f1` are ratios. `cost_per_1000_inr` is the decimal normalised error cost. At 0.62 the counts are 7,783 / 1,159 / 338 / 288. |
| [Saved operating rule](../../models/cancel_threshold.json), one JSON object | `model` and `run_id` identify Weighted XGBoost and weighted_xgb. `data_version` is the training fingerprint. Integers `cv_seed` 42, `folds` 5, `training_orders` 9568, `false_negative_cost_inr` 120 and `false_positive_cost_inr` 15 record the assumptions. `threshold` 0.62 and `oof_cost_per_1000_inr` 6056.1246 rounded are decimals. `flag_rule` and `tie_break` specify at least the threshold and lowest threshold on ties. |

The ignored runtime log is JSON Lines, one object per line. `timestamp`, `model_version` and `endpoint` are strings. `prediction` is minutes or a binary flag, `confidence` is a numerical proxy, and `latency_ms` is elapsed milliseconds. Errors have null prediction and confidence. No account key belongs in this log. See [monitoring](../../mlops/monitoring.py) and the [verification record](../verification_log.md).

## Glossary

| Term | Plain meaning | Example here |
| --- | --- | --- |
| API | A contract for one program to ask another for a result | Send checkout fields to a route |
| Baseline | Simple comparison rule | Always predict the training mean |
| Classification | Predict a category | Cancellation yes or no |
| Drift | A change in the distribution of inputs | Longer distances after a simulated shift |
| Embedding | Coordinates representing text | A policy becomes 384 numbers |
| Feature | A fact the model can use | Hour derived from order time |
| Flag | A decision made by comparing a score to a cutoff | Score equal to 0.62 triggers 1 |
| Grounding | Basing an answer on evidence | Read retrieved policies before writing |
| Imputation | Fill an unknown using a learned rule | Median distance |
| Leakage | Information unavailable at the intended decision sneaks into learning | A refund predicts an earlier cancellation |
| Model | A rule learned from examples | Saved Lasso estimator |
| MLOps | Practices for testing and operating models | Gates, logs and drift checks |
| Out of fold (OOF) | A training row scored by a model fitted on other folds | Choosing the cancellation cutoff |
| Pipeline | Ordered transformations plus estimator | Prepare inputs and predict consistently |
| Precision | Share of flags that are true positives | 72 of 382 |
| RAG | Retrieval-augmented generation | Search, then draft a policy answer |
| Recall | Share of actual positives detected | 72 of 157 |
| Regression | Predict a number | Minutes to delivery |
| Seed | Starting value for reproducible random choices | 42 for the split |
| Target | Outcome to learn | Delivery time or cancellation |
| Validation | Feedback for comparing candidate settings | Hold out part of training |

## Study plans

Before starting, practise reading one CSV row, using Python lists and dictionaries, multiplying percentages and opening a terminal in the correct folder. For each session, predict the answer, inspect the evidence, then explain one discrepancy aloud.

**Seven days for a beginner.** Day 1 tell the order story. Day 2 draw relationships and clean a row. Day 3 compare time and cancellation errors. Day 4 explain the neural challenger and customer analysis. Day 5 retrieve a policy. Day 6 run the local demo and inspect a refusal. Day 7 rehearse a three-minute explanation and defend one limitation.

**Fifteen days for an intermediate learner.** Complete one row of the timetable each day. Spend 20 minutes on each task and ten minutes explaining the connection.

**Thirty days for mastery.** Complete one numbered task per day. On every even day add a five-minute explanation without notes. Use the handbook for calculations, the walkthrough for code, the manual for practice and the viva collection for self-testing.

| Fifteen-day session | Thirty-day first task | Thirty-day second task |
| ---: | --- | --- |
| 1 | 1. Locate the repository root and read the pitch | 2. Trace order 100376 on paper |
| 2 | 3. Map the eight generated sources | 4. Explain the independent rating panel |
| 3 | 5. Compare the raw and cleaned order | 6. Reconcile the missing-cell log |
| 4 | 7. Rebuild the training split logic on paper | 8. Explain why test medians are forbidden |
| 5 | 9. Draw the customer and restaurant joins | 10. Explain a p-value and one limitation |
| 6 | 11. Calculate baseline error | 12. Trace all nine inputs to 18 constructed features |
| 7 | 13. Contrast Ridge and Lasso | 14. Read the FINAL row and justify the choice |
| 8 | 15. Make a confusion matrix | 16. Compute precision and recall without Python |
| 9 | 17. Compare weights and SMOTE | 18. Check a threshold cost by hand |
| 10 | 19. Explain the neural weights and best checkpoint | 20. Compare K-means profiles and PCA |
| 11 | 21. Detect and score unusual baskets | 22. Predict a rating and exclude seen restaurants |
| 12 | 23. Compare prompts and policy vectors | 24. Combine lexical and dense search |
| 13 | 25. Trace refusals and review a missed attack | 26. Start the local service and demonstrate it |
| 14 | 27. Audit gates, telemetry and drift | 28. Defend the proposed contact policy by city |
| 15 | 29. Rehearse viva questions with a partner | 30. Deliver the ten-minute talk and reproduce one result |

**Knowledge check.** Why is the merchant average usable when actual prep is excluded? Why might a high-accuracy classifier fail support staff? Why does a policy lookup require a separate evaluation from cancellation prediction? A strong answer identifies the decision time, the relevant denominator and the evidence source before quoting a metric.

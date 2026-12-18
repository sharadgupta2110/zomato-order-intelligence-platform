# Code walkthrough

[Guide](01_PROJECT_GUIDE.md) · [Handbook](02_TECHNICAL_HANDBOOK.md) · **Code** · [Diagrams](04_ARCHITECTURE.md) · [Manual](05_USER_GUIDE.md) · [Viva](06_VIVA_AND_INTERVIEW.md)

**On this page** · [Trace a request](#trace-a-request) · [Reading the source](#reading-the-source) · [Data preparation](#data-preparation) · [Delivery time](#delivery-time) · [Cancellation](#cancellation) · [Customer intelligence](#customer-intelligence) · [Policy and language](#policy-and-language) · [Service and operations](#service-and-operations) · [Other runtime inputs](#other-runtime-inputs)

## Trace a request

1. Uvicorn imports [app.main](../../app/main.py) and selects `app`. The decorators register routes. Entering `lifespan` loads two trusted joblib artifacts, checks the transformer and frequency dictionary, computes SHA-256 versions and validates the JSON threshold. Failure here prevents startup.
2. Follow a POST to `/predict/cancel-risk`. Middleware starts timing. FastAPI validates `OrderInput`. A malformed body takes the 422 path. A good body becomes a one-row DataFrame using `model_dump`.
3. The saved pipeline calls [build_features](../../src/features.py#L30-L55). Track restaurant 61 from the [manual](05_USER_GUIDE.md#prediction-demo). Its 18th hour gives peak indicator 0. Rain keeps 3.63 in the interaction. The model sees the fitted transformation of these values.
4. `[0, 1]` selects row zero and the positive class. About .253 falls below .62. The handler stores flag 0 and distance from cutoff in request state. The ETA sibling stores minutes and a typicality score. The middleware's `finally` records timing even when processing fails.
5. Support bypasses prediction logging. Trace `ask_support` into `support_response`. Content decisions precede the disabled check and injection votes. If permitted, dense search checks relevance before fusion, reranking, generation and sanitisation. A null guard decision means that stage did not run.

## Reading the source

Follow the script entry first, then use the line links to inspect the named helpers. The tables describe classes, their direct methods and module functions. Nested formatting callbacks stay inside the enclosing link. Short results show Python expressions, longer ones describe the returned structure. `None` often means the useful output is a file, state change or assertion. Module bindings include configuration constants and mutable objects. Their definitions in the linked file give the exact values. Imports include lazy dependencies. Unhandled I/O, shape or dependency errors can terminate a script. Keep assertions enabled.

[app/__init__.py](../../app/__init__.py), [guardrails/__init__.py](../../guardrails/__init__.py), [mlops/__init__.py](../../mlops/__init__.py), [src/__init__.py](../../src/__init__.py) are empty package markers.

## Data preparation

### generate data

[data/generate_data.py](../../data/generate_data.py) · Generate the CSV and JSON sources from seed 2026. Run only in a scratch checkout.

Create restaurant and customer populations, sample orders, compute outcomes, mark anomalies and corrupt a copy. Independent ratings, tickets and policy examples follow. Top-level execution can overwrite files even on import. Synthetic rules limit external validity.

**Imports** · `import json, os` · `import numpy as np` · `import pandas as pd`

**Module bindings** · `rng`, `CITIES`, `CUISINES`, `R`, `rest`, `C`, `seg`, `mu`, `cust`, `N`, `cid`, `rid`, `dist`, `prep`, `load`, `weather`, `hour`, `pay`, `promo`, `items`, `value`, `city`, `peak`, `eta`, `logit`, `cancel`, `ts`, `orders`, `anom_idx`, `d`, `fmt`, `noise`, `txt`, `grp`, `cu`, `pairs`, `rows`, `T`, `tail`, `tk`, `H`, `G`

**Checks and exceptions** · No explicit assertion, raise or exception handler. Dependency failures can propagate.

### cleaning

[src/cleaning.py](../../src/cleaning.py) · Take a raw orders frame to cleaned records, audit entries and split-specific derivatives.

Remove exact duplicates before normalisation. Parse dates by format, keep invalid physical values out, learn fences and fill values on train and reuse on test. The flags preserve extreme orders. Unexpected formats need explicit review.

**Imports** · `import pandas as pd` · `from pandas.api.types import is_numeric_dtype`

**Module bindings** · `MISSING_COLUMNS`, `CITIES`, `DATE_START`, `DATE_END`

**Checks and exceptions** · Inspect [L55](../../src/cleaning.py#L55), [L56](../../src/cleaning.py#L56), [L57](../../src/cleaning.py#L57), [L60](../../src/cleaning.py#L60), [L61](../../src/cleaning.py#L61), [L62](../../src/cleaning.py#L62), [L65](../../src/cleaning.py#L65), [L90](../../src/cleaning.py#L90), [L91](../../src/cleaning.py#L91) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [13–15](../../src/cleaning.py#L13-L15) | `audit_row(step, df)` | `(step, len(df), int(df[MISSING_COLUMNS].isna().sum().sum()))` |
| [18–28](../../src/cleaning.py#L18-L28) | `parse_order_timestamps(timestamps)` | `parsed` |
| [31–66](../../src/cleaning.py#L31-L66) | `clean_orders(df)` | `(orders, audit)` |
| [69–78](../../src/cleaning.py#L69-L78) | `flag_outliers(train, test)` | `(flagged[0], flagged[1], (q1, q3, lower, upper))` |
| [81–92](../../src/cleaning.py#L81-L92) | `impute_train_test(train, test)` | `(train_imputed, test_imputed, fill_values)` |

### parta analysis

[src/parta_analysis.py](../../src/parta_analysis.py) · Turn training orders and dimension tables into summaries, test statistics and an interval.

Validate joins before broadcasting delivery comparisons over city and weather groups. Inspect normality before rank tests and use a contingency table for payment. Repeated customers complicate independence.

**Imports** · `import numpy as np` · `import pandas as pd` · `from scipy import stats` · `from src.cleaning import CITIES, DATE_END, DATE_START, MISSING_COLUMNS, parse_order_timestamps`

**Module bindings** · `TARGET`, `WEATHER`, `ALPHA`, `SAMPLE_SIZE`

**Checks and exceptions** · Inspect [L26](../../src/parta_analysis.py#L26), [L27](../../src/parta_analysis.py#L27), [L50](../../src/parta_analysis.py#L50), [L56](../../src/parta_analysis.py#L56), [L63](../../src/parta_analysis.py#L63) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [16–28](../../src/parta_analysis.py#L16-L28) | `merge_training(train, restaurants, customers)` | `merged` |
| [31–57](../../src/parta_analysis.py#L31-L57) | `summarize_delivery(train)` | `(groups, late_percent, numpy_means, differences)` |
| [60–70](../../src/parta_analysis.py#L60-L70) | `explore_training(train)` | `(skewness, strongest)` |
| [73–96](../../src/parta_analysis.py#L73-L96) | `source_quality_rows(raw)` | `quality assessment rows` |
| [99–113](../../src/parta_analysis.py#L99-L113) | `delivery_tests(train)` | `(normality, looks_normal, weather_result, city_result)` |
| [116–121](../../src/parta_analysis.py#L116-L121) | `cancellation_test(train)` | `(observed, expected, result)` |
| [124–129](../../src/parta_analysis.py#L124-L129) | `mean_delivery_interval(train)` | `(n, mean, sample_sd, margin, mean - margin, mean + margin)` |

### partA clean and audit

[scripts/partA_clean_and_audit.py](../../scripts/partA_clean_and_audit.py) · Orchestrate cleaning, splitting and the Part A report from raw data.

Read the audit before trusting the counts. Stratification protects class share. The model scripts own fitted preprocessing. Rerunning replaces generated outputs and the random split cannot measure future drift.

**Imports** · `from pathlib import Path` · `import pandas as pd` · `from sklearn.model_selection import train_test_split` · `from src.cleaning import MISSING_COLUMNS, audit_row, clean_orders, flag_outliers, impute_train_test` · `from src.parta_analysis import ALPHA, SAMPLE_SIZE, WEATHER, cancellation_test, delivery_tests, explore_training, mean_delivery_interval, merge_training, source_quality_rows, summarize_delivery`

**Module bindings** · `REPORT`

**Script entry** · [scripts/partA_clean_and_audit.py L269–270](../../scripts/partA_clean_and_audit.py#L269-L270)

**Checks and exceptions** · Inspect [L238](../../scripts/partA_clean_and_audit.py#L238), [L239](../../scripts/partA_clean_and_audit.py#L239) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [18–81](../../scripts/partA_clean_and_audit.py#L18-L81) | `write_audit(audit, splits, fences, fill_values, analysis_sections)` | `None` |
| [84–87](../../scripts/partA_clean_and_audit.py#L84-L87) | `markdown_table(headers, rows)` | Markdown table |
| [90–174](../../scripts/partA_clean_and_audit.py#L90-L174) | `hypothesis_sections(train)` | `Markdown sections` |
| [177–229](../../scripts/partA_clean_and_audit.py#L177-L229) | `analyze_training(raw)` | `Markdown sections` |
| [232–266](../../scripts/partA_clean_and_audit.py#L232-L266) | `main()` | `None` |

### features

[src/features.py](../../src/features.py) · Map nine order fields plus a frequency dictionary to 18 named features.

A many-to-one left join rejects duplicate merchant keys. Restore row indices before combining series. Convert hour to radians to wrap midnight. Unknown frequency becomes zero and missing rain information propagates for imputation. Changing restaurants.csv can change predictions even with identical model hashes.

**Imports** · `from pathlib import Path` · `import numpy as np` · `import pandas as pd` · `from sklearn.model_selection import train_test_split`

**Module bindings** · `ORDER_INPUTS`, `NUMERIC_FEATURES`, `CATEGORICAL_FEATURES`, `DISTANCE_BINS`, `DISTANCE_LABELS`, `RESTAURANTS`

**Checks and exceptions** · No explicit assertion, raise or exception handler. Dependency failures can propagate.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [25–27](../../src/features.py#L25-L27) | `eta_validation_split(train)` | `train_test_split(train, test_size=0.2, random_state=42)` |
| [30–55](../../src/features.py#L30-L55) | `build_features(df, freq_counts)` | `pd.concat([orders[NUMERIC_FEATURES], categories], axis=1)` |

## Delivery time

### eta

[src/eta.py](../../src/eta.py) · Build candidate pipelines and score train rows using validation and CV. Return trial records and fitted components for analysis.

FunctionTransformer carries the frequency map. Split numeric and category preparation before the estimator. Dropping a reference level helps interpret coefficients. The supplied count map is external to fold fitting.

**Imports** · `import json` · `import numpy as np` · `from sklearn.base import clone` · `from sklearn.compose import ColumnTransformer` · `from sklearn.impute import SimpleImputer` · `from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge` · `from sklearn.metrics import root_mean_squared_error` · `from sklearn.model_selection import KFold, cross_val_score` · `from sklearn.neighbors import KNeighborsRegressor` · `from sklearn.pipeline import Pipeline` · `from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler` · `from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features`

**Module bindings** · `TARGET`, `SEED`, `ALPHAS`, `L1_RATIOS`, `LOG_COLUMNS`

**Checks and exceptions** · Inspect [L112](../../src/eta.py#L112) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [29–45](../../src/eta.py#L29-L45) | `eta_pipeline(estimator, freq_counts, *, drop_first=True)` | `feature, preprocessing and regression pipeline` |
| [48–59](../../src/eta.py#L48-L59) | `candidate_specs()` | `yields candidate specifications and settings` |
| [62–63](../../src/eta.py#L62-L63) | `eta_cv()` | `KFold(n_splits=5, shuffle=True, random_state=SEED)` |
| [66–73](../../src/eta.py#L66-L73) | `experiment_record(run_id, model, data_version, params, scores, val_rmse, notes)` | `experiment log row` |
| [76–103](../../src/eta.py#L76-L103) | `run_eta_experiments(train, fit, validation, freq_counts, data_version)` | `(records, selected, linear, lasso)` |
| [106–113](../../src/eta.py#L106-L113) | `linear_design(linear, train)` | `(rank, columns)` |

### eta trees

[src/eta_trees.py](../../src/eta_trees.py) · Compare forest and boosting settings on the same task and collect diagnostics.

Translate search results to the common log. Compare out-of-bag evidence with validation. Early stopping uses a transformed validation matrix and stays out of final selection. Search covers a finite grid.

**Imports** · `import json` · `import numpy as np` · `from sklearn.base import clone` · `from sklearn.ensemble import RandomForestRegressor` · `from sklearn.inspection import permutation_importance` · `from sklearn.metrics import root_mean_squared_error` · `from sklearn.model_selection import GridSearchCV, RandomizedSearchCV` · `from xgboost import XGBRegressor` · `from src.eta import SEED, TARGET, eta_cv, eta_pipeline, experiment_record`

**Module bindings** · `FOREST_GRID`, `BOOST_GRID`, `FOREST_DEFAULTS`, `BOOST_DEFAULTS`

**Checks and exceptions** · No explicit assertion, raise or exception handler. Dependency failures can propagate.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [36–56](../../src/eta_trees.py#L36-L56) | `record_search(search, name, defaults, prefix, train, fit, validation, data_version)` | `(records, records[search.best_index_], best_model)` |
| [59–72](../../src/eta_trees.py#L59-L72) | `forest_diagnostics(model, validation)` | `(regressor.oob_score_, regressor.score(val_x, val_y), impurity, permutation)` |
| [75–92](../../src/eta_trees.py#L75-L92) | `early_stopping_trial(selected, fit, validation, freq_counts)` | `(record, best_iteration)` |
| [95–113](../../src/eta_trees.py#L95-L113) | `run_tree_experiments(train, fit, validation, freq_counts, data_version)` | `(forest_rows + xgb_rows + [early], best_forest, best_xgb, diagnostics, iteration)` |

### eta evaluation

[src/eta_evaluation.py](../../src/eta_evaluation.py) · Refit a selected pipeline and evaluate minutes against held-out delivery times.

Calculate a constant training-mean baseline before checking improvement. Compare segment residuals to locate errors. Small segments can be unstable and the test set must remain evaluation-only.

**Imports** · `from hashlib import sha256` · `import json` · `from pathlib import Path` · `import joblib` · `import numpy as np` · `import pandas as pd` · `from sklearn.ensemble import RandomForestRegressor` · `from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error` · `from sklearn.preprocessing import FunctionTransformer` · `from xgboost import XGBRegressor` · `from src.eta import TARGET, candidate_specs, eta_pipeline` · `from src.features import DISTANCE_BINS, DISTANCE_LABELS, build_features`

**Module bindings** · `MODEL_PATH`, `MIN_REDUCTION`

**Checks and exceptions** · Inspect [L37](../../src/eta_evaluation.py#L37), [L54](../../src/eta_evaluation.py#L54), [L55](../../src/eta_evaluation.py#L55), [L59](../../src/eta_evaluation.py#L59), [L62](../../src/eta_evaluation.py#L62), [L63](../../src/eta_evaluation.py#L63) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [23–30](../../src/eta_evaluation.py#L23-L30) | `refit_eta(selected, train, freq_counts)` | `pipeline.fit(train.drop(columns=TARGET), train[TARGET])` |
| [33–66](../../src/eta_evaluation.py#L33-L66) | `evaluate_eta(pipeline, selected, train, test, freq_counts)` | `(baseline, final, reduction, residuals['residual'], cities, distances, artifact)` |
| [69–72](../../src/eta_evaluation.py#L69-L72) | `segment_errors(residuals, group)` | `grouped error summary` |

### partB eta

[scripts/partB_eta.py](../../scripts/partB_eta.py) · Read train and test splits and write ETA trials, fitted model and report.

Compare common scores, examine linear rank and coefficients, then describe forest diagnostics and the selected refit. A FINAL row records a decision and should be excluded when counting candidates.

**Imports** · `from hashlib import sha256` · `from pathlib import Path` · `import json` · `import numpy as np` · `import pandas as pd` · `from sklearn.metrics import root_mean_squared_error` · `from threadpoolctl import threadpool_limits` · `from src.eta import LOG_COLUMNS, TARGET, linear_design, run_eta_experiments` · `from src.eta_evaluation import MIN_REDUCTION, evaluate_eta, refit_eta` · `from src.eta_trees import run_tree_experiments` · `from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, ORDER_INPUTS, build_features, eta_validation_split`

**Module bindings** · `TRAIN_PATH`, `REPORT`, `EXPERIMENT_LOG`

**Script entry** · [scripts/partB_eta.py L268–269](../../scripts/partB_eta.py#L268-L269)

**Checks and exceptions** · Inspect [L249](../../scripts/partB_eta.py#L249), [L252](../../scripts/partB_eta.py#L252), [L253](../../scripts/partB_eta.py#L253), [L254](../../scripts/partB_eta.py#L254), [L255](../../scripts/partB_eta.py#L255), [L256](../../scripts/partB_eta.py#L256) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [25–27](../../scripts/partB_eta.py#L25-L27) | `table(headers, rows)` | `Markdown table` |
| [30–64](../../scripts/partB_eta.py#L30-L64) | `coefficient_sections(linear, lasso)` | `Markdown sections` |
| [67–148](../../scripts/partB_eta.py#L67-L148) | `write_report(records, selected, linear, lasso, dimensions, rank, evaluation, data_version, diagnostics, iteration)` | `None` |
| [151–166](../../scripts/partB_eta.py#L151-L166) | `forest_sections(selected, diagnostics)` | `Markdown sections` |
| [169–221](../../scripts/partB_eta.py#L169-L221) | `final_sections(final, reduction, residuals, cities, distances, artifact)` | `Markdown sections` |
| [224–265](../../scripts/partB_eta.py#L224-L265) | `main()` | `None` |

## Cancellation

### cancel

[src/cancel.py](../../src/cancel.py) · Build stratified folds and five candidate specifications. Also investigate unsafe inputs and tree explanations.

Wrap SMOTE with the estimator so resampling occurs during fit. Reconstruct candidates by key. Isolate leakage features from production paths. A compact pruned tree gives simpler rules than the serving ensemble.

**Imports** · `import json` · `import numpy as np` · `import pandas as pd` · `from imblearn.over_sampling import SMOTE` · `from imblearn.pipeline import Pipeline as ImbalancedPipeline` · `from sklearn.ensemble import RandomForestClassifier` · `from sklearn.linear_model import LogisticRegression` · `from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, make_scorer, precision_score, recall_score` · `from sklearn.model_selection import StratifiedKFold, cross_validate` · `from sklearn.pipeline import Pipeline` · `from sklearn.tree import DecisionTreeClassifier, export_text` · `from xgboost import XGBClassifier` · `from src.eta import eta_pipeline` · `from src.features import NUMERIC_FEATURES, ORDER_INPUTS, build_features`

**Module bindings** · `TARGET`, `SEED`, `LEAKED_COLUMNS`, `SCORING`

**Checks and exceptions** · Inspect [L72](../../src/cancel.py#L72) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [36–39](../../src/cancel.py#L36-L39) | `cancel_folds(y_train)` | `list(splitter.split(np.zeros(len(y_train)), y_train))` |
| [42–47](../../src/cancel.py#L42-L47) | `cancellation_pipeline(classifier, freq_counts, *, tree=False, sampler=None)` | `preprocessing and classification pipeline` |
| [50–64](../../src/cancel.py#L50-L64) | `candidate_specs(y_train)` | `yields candidate specifications and settings` |
| [67–80](../../src/cancel.py#L67-L80) | `compare_candidates(train, freq_counts, folds)` | `pd.DataFrame(rows)` |
| [83–91](../../src/cancel.py#L83-L91) | `cancellation_candidate(run_id, y_train, freq_counts)` | `reconstructed classifier pipeline` |
| [94–96](../../src/cancel.py#L94-L96) | `build_leaked_features(df, freq_counts)` | `build_features(df, freq_counts).join(df[LEAKED_COLUMNS])` |
| [99–109](../../src/cancel.py#L99-L109) | `leakage_pipeline(freq_counts)` | `pipeline` |
| [112–126](../../src/cancel.py#L112-L126) | `logistic_metrics(y, probabilities)` | `((tn, fp, fn, tp), library, labels)` |
| [129–154](../../src/cancel.py#L129-L154) | `train_decision_trees(train, freq_counts, folds)` | `(pd.DataFrame(rows), winner, full, pruned, manual, roots)` |
| [157–161](../../src/cancel.py#L157-L161) | `tree_ap(model, train, test)` | `average precision values` |
| [164–166](../../src/cancel.py#L164-L166) | `pruned_rules(model)` | `readable tree rules` |

### cancel evaluation

[src/cancel_evaluation.py](../../src/cancel_evaluation.py) · Convert out-of-fold probabilities and training labels into a cost sweep, model and threshold metadata.

Use greater than or equal for ties. Compute false-negative and false-positive charges, select on training estimates and verify saved outputs. Costs are assumptions and a new price structure needs fresh training-side analysis.

**Imports** · `from hashlib import sha256` · `import json` · `from pathlib import Path` · `import joblib` · `import numpy as np` · `import pandas as pd` · `from sklearn.metrics import average_precision_score, roc_auc_score` · `from sklearn.model_selection import cross_val_predict` · `from sklearn.preprocessing import FunctionTransformer` · `from src.cancel import SEED, TARGET, cancellation_candidate` · `from src.features import ORDER_INPUTS, build_features`

**Module bindings** · `MODEL_PATH`, `THRESHOLD_PATH`, `SWEEP_PATH`, `FALSE_NEGATIVE_COST`, `FALSE_POSITIVE_COST`

**Checks and exceptions** · Inspect [L51](../../src/cancel_evaluation.py#L51), [L52](../../src/cancel_evaluation.py#L52), [L54](../../src/cancel_evaluation.py#L54), [L55](../../src/cancel_evaluation.py#L55), [L72](../../src/cancel_evaluation.py#L72), [L91](../../src/cancel_evaluation.py#L91), [L94](../../src/cancel_evaluation.py#L94), [L95](../../src/cancel_evaluation.py#L95), [L96](../../src/cancel_evaluation.py#L96), [L98](../../src/cancel_evaluation.py#L98), [L101](../../src/cancel_evaluation.py#L101), [L111](../../src/cancel_evaluation.py#L111), [L114](../../src/cancel_evaluation.py#L114) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [25–26](../../src/cancel_evaluation.py#L25-L26) | `risk_flags(probabilities, threshold)` | `(np.asarray(probabilities) >= threshold).astype(int)` |
| [29–43](../../src/cancel_evaluation.py#L29-L43) | `score_threshold(actual, probabilities, threshold)` | `threshold, counts and cost record` |
| [46–66](../../src/cancel_evaluation.py#L46-L66) | `train_threshold_model(train, selected, freq_counts, folds, data_version)` | `(pipeline.fit(x, y), config, sweep)` |
| [69–76](../../src/cancel_evaluation.py#L69-L76) | `evaluate_cancel(pipeline, test, threshold)` | `probabilities and evaluation results` |
| [79–81](../../src/cancel_evaluation.py#L79-L81) | `fitted_cancel_features(pipeline, orders)` | `pipeline[:2].transform(orders.loc[:, ORDER_INPUTS])` |
| [84–123](../../src/cancel_evaluation.py#L84-L123) | `save_and_verify_cancel(pipeline, config, sweep, test, probabilities, freq_counts)` | `artifact sizes and digests keyed by name` |

### cancel explanations

[src/cancel_explanations.py](../../src/cancel_explanations.py) · Take a fitted cancellation model and test rows to a global top five and three local explanations.

Match feature names to the transformed matrix. Compare additive sums to margins. Lexicographic sorting makes order ID a tie breaker only. A different estimator may require a separate explanation model.

**Imports** · `import numpy as np` · `import shap` · `from xgboost import XGBClassifier` · `from src.cancel import TARGET, cancellation_candidate` · `from src.cancel_evaluation import fitted_cancel_features` · `from src.features import ORDER_INPUTS`

**Module bindings** · `ADDITIVITY_TOLERANCE`

**Checks and exceptions** · Inspect [L31](../../src/cancel_explanations.py#L31) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [15–49](../../src/cancel_explanations.py#L15-L49) | `explain_cancellations(pipeline, train, test, freq_counts)` | `(same_model, global_top, local)` |

### partB cancel

[scripts/partB_cancel.py](../../scripts/partB_cancel.py) · Coordinate train comparisons, leakage demonstration, decisions, explanations and the cancellation report.

Read the candidate table before the threshold sweep. The winner supplies probabilities, the cost rule supplies flags, and the narrative translates held-out counts. Accuracy alone rewards the majority.

**Imports** · `from hashlib import sha256` · `import json` · `from pathlib import Path` · `import numpy as np` · `import pandas as pd` · `from sklearn.dummy import DummyClassifier` · `from sklearn.linear_model import LogisticRegression` · `from sklearn.metrics import average_precision_score, roc_auc_score` · `from threadpoolctl import threadpool_limits` · `from src.cancel import LEAKED_COLUMNS, TARGET, cancel_folds, cancellation_pipeline, compare_candidates, leakage_pipeline, logistic_metrics, pruned_rules, train_decision_trees, tree_ap` · `from src.cancel_evaluation import evaluate_cancel, save_and_verify_cancel, train_threshold_model` · `from src.cancel_explanations import explain_cancellations` · `from src.features import ORDER_INPUTS`

**Module bindings** · `TRAIN`, `REPORT`, `EXPERIMENTS`

**Script entry** · [scripts/partB_cancel.py L295–296](../../scripts/partB_cancel.py#L295-L296)

**Checks and exceptions** · Inspect [L262](../../scripts/partB_cancel.py#L262) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [28–30](../../scripts/partB_cancel.py#L28-L30) | `table(headers, rows)` | `Markdown table` |
| [33–41](../../scripts/partB_cancel.py#L33-L41) | `logistic_reporting(train, test, counts)` | `results` |
| [44–144](../../scripts/partB_cancel.py#L44-L144) | `write_report(train, test, baseline, leaked_auc, logistic, comparison, selected, pruning, pruned, full_ap, pruned_ap, gini, gini_roots, rules, final_sections)` | `None` |
| [147–225](../../scripts/partB_cancel.py#L147-L225) | `final_report(config, sweep, test, evaluation, explanation, artifacts)` | `sections` |
| [228–234](../../scripts/partB_cancel.py#L228-L234) | `operations_interpretation(row)` | `case interpretation string` |
| [237–292](../../scripts/partB_cancel.py#L237-L292) | `main()` | `None` |

### cancel mlp

[src/cancel_mlp.py](../../src/cancel_mlp.py) · Transform tensors into logits and return the best validation state and epoch history.

Sequential linear, batch normalisation and ReLU layers learn hidden features. Squeeze only the final dimension. Clear gradients before backward and step. Evaluation mode freezes normalisation. One validation run can be noisy.

**Imports** · `import torch` · `from sklearn.metrics import average_precision_score` · `from torch import nn` · `from torch.utils.data import DataLoader, TensorDataset`

**Module bindings** · `SEED`, `BATCH_SIZE`, `MAX_EPOCHS`, `PATIENCE`

**Checks and exceptions** · Inspect [L37](../../src/cancel_mlp.py#L37) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [15–29](../../src/cancel_mlp.py#L15-L29) | `class CancelMLP` | `instance with methods below` |
| [16–26](../../src/cancel_mlp.py#L16-L26) | `CancelMLP.__init__(self, input_features)` | `None` |
| [28–29](../../src/cancel_mlp.py#L28-L29) | `CancelMLP.forward(self, features)` | `self.layers(features).squeeze(-1)` |
| [32–38](../../src/cancel_mlp.py#L32-L38) | `parameter_counts(model, input_features)` | `(manual, actual)` |
| [42–44](../../src/cancel_mlp.py#L42-L44) | `predict_logits(model, features)` | `model(features)` |
| [47–94](../../src/cancel_mlp.py#L47-L94) | `train_challenger(x_fit, y_fit, x_val, y_val)` | `(model, history, best_epoch, best_logits, counts, weight.item())` |

### partB neural

[scripts/partB_neural.py](../../scripts/partB_neural.py) · Reuse the Stage 2 feature transformation for a PyTorch challenger, checkpoint and comparison.

Build tensors, train on a subset, choose a validation cutoff and compare once on test. The inherited transformation was fitted upstream. The checkpoint alone cannot consume raw order JSON.

**Imports** · `from hashlib import sha256` · `import json` · `from pathlib import Path` · `import random` · `import joblib` · `import numpy as np` · `import pandas as pd` · `from sklearn.metrics import average_precision_score` · `from sklearn.model_selection import train_test_split` · `from threadpoolctl import threadpool_limits` · `import torch` · `from src.cancel import TARGET` · `from src.cancel_evaluation import MODEL_PATH, THRESHOLD_PATH, fitted_cancel_features, score_threshold` · `from src.cancel_mlp import CancelMLP, MAX_EPOCHS, PATIENCE, SEED, predict_logits, train_challenger` · `from src.features import ORDER_INPUTS`

**Module bindings** · `CHECKPOINT`, `REPORT`

**Script entry** · [scripts/partB_neural.py L181–182](../../scripts/partB_neural.py#L181-L182)

**Checks and exceptions** · Inspect [L32](../../scripts/partB_neural.py#L32), [L40](../../scripts/partB_neural.py#L40), [L52](../../scripts/partB_neural.py#L52), [L154](../../scripts/partB_neural.py#L154), [L160](../../scripts/partB_neural.py#L160) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [26–33](../../scripts/partB_neural.py#L26-L33) | `tensors(pipeline, rows)` | `(features, labels)` |
| [36–45](../../scripts/partB_neural.py#L36-L45) | `save_checkpoint(model, width, validation, best_logits)` | `(reloaded, (reloaded_logits - original_logits).abs().max().item())` |
| [48–53](../../scripts/partB_neural.py#L48-L53) | `validation_threshold(labels, logits)` | `(min(trials, key=lambda row: row['cost_per_1000_inr']), trials)` |
| [56–66](../../scripts/partB_neural.py#L56-L66) | `test_comparison(pipeline, model, test, x_test, tree_threshold, mlp_threshold)` | `per-model metric rows` |
| [69–71](../../scripts/partB_neural.py#L69-L71) | `table(headers, rows)` | `Markdown table` |
| [74–142](../../scripts/partB_neural.py#L74-L142) | `write_report(names, fit, validation, history, best_epoch, counts, weight, reload_error, threshold, trials, comparison)` | `None` |
| [145–178](../../scripts/partB_neural.py#L145-L178) | `main()` | `None` |

## Customer intelligence

### customer intelligence

[src/customer_intelligence.py](../../src/customer_intelligence.py) · Process profile matrices, baskets and a separate ratings matrix to return segments, anomaly masks and recommendations.

Dunn uses a pairwise mask, quadratic in customer count. PCA projects centres. Compare anomaly flags by ID. For ratings, centre before zero filling similarities and retain missingness for eligibility. Empty neighbourhoods fall back to means.

**Imports** · `import numpy as np` · `import pandas as pd` · `from scipy.spatial.distance import cdist` · `from sklearn.cluster import KMeans` · `from sklearn.decomposition import PCA` · `from sklearn.ensemble import IsolationForest` · `from sklearn.metrics.pairwise import cosine_similarity` · `from sklearn.preprocessing import StandardScaler`

**Module bindings** · `BEHAVIOUR`, `BASKET_FEATURES`, `CONTAMINATION`, `SEED`

**Checks and exceptions** · Inspect [L39](../../src/customer_intelligence.py#L39), [L40](../../src/customer_intelligence.py#L40), [L48](../../src/customer_intelligence.py#L48) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [19–21](../../src/customer_intelligence.py#L19-L21) | `dunn_index(distances, labels)` | `distances[~same_cluster].min() / distances[same_cluster].max()` |
| [24–41](../../src/customer_intelligence.py#L24-L41) | `segment_customers(customers, chosen_k)` | `(diagnostics, profiles, ratios, pca.transform(fit.cluster_centers_)[:, :2])` |
| [44–59](../../src/customer_intelligence.py#L44-L59) | `flag_baskets(orders)` | `(masks, forest)` |
| [62–69](../../src/customer_intelligence.py#L62-L69) | `score_baskets(order_ids, flagged, truth_ids)` | `(count, tp, precision, recall, f1)` |
| [72–102](../../src/customer_intelligence.py#L72-L102) | `class ItemRecommender` | `instance with methods below` |
| [73–80](../../src/customer_intelligence.py#L73-L80) | `ItemRecommender.__init__(self, ratings)` | `None` |
| [82–96](../../src/customer_intelligence.py#L82-L96) | `ItemRecommender.predict(self, user, item)` | `mean + np.dot(weights, ratings[neighbors]) / np.abs(weights).sum() or self.global_mean or mean or mean` |
| [98–102](../../src/customer_intelligence.py#L98-L102) | `ItemRecommender.recommend(self, user)` | `sorted(ranked, key=lambda pair: (-pair[1], pair[0]))[:5]` |

### partC customer intelligence

[scripts/partC_customer_intelligence.py](../../scripts/partC_customer_intelligence.py) · Produce one report from three independent exercises.

Read profiles for clusters, combine splits for the descriptive anomaly exercise and split ratings for recommender error. Truth IDs belong to evaluation. Matching numeric IDs across unrelated panels would invent joins.

**Imports** · `from pathlib import Path` · `import numpy as np` · `import pandas as pd` · `from sklearn.metrics import root_mean_squared_error` · `from sklearn.model_selection import train_test_split` · `from threadpoolctl import threadpool_limits` · `from src.customer_intelligence import SEED, ItemRecommender, flag_baskets, score_baskets, segment_customers`

**Module bindings** · `REPORT`

**Script entry** · [scripts/partC_customer_intelligence.py L148–149](../../scripts/partC_customer_intelligence.py#L148-L149)

**Checks and exceptions** · Inspect [L67](../../scripts/partC_customer_intelligence.py#L67), [L106](../../scripts/partC_customer_intelligence.py#L106), [L111](../../scripts/partC_customer_intelligence.py#L111), [L117](../../scripts/partC_customer_intelligence.py#L117) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [19–21](../../scripts/partC_customer_intelligence.py#L19-L21) | `table(headers, rows)` | `Markdown table` |
| [24–61](../../scripts/partC_customer_intelligence.py#L24-L61) | `segmentation_report()` | `Markdown sections` |
| [64–97](../../scripts/partC_customer_intelligence.py#L64-L97) | `anomaly_report()` | `Markdown sections` |
| [100–139](../../scripts/partC_customer_intelligence.py#L100-L139) | `recommendation_report()` | `Markdown sections` |
| [142–145](../../scripts/partC_customer_intelligence.py#L142-L145) | `main()` | `None` |

## Policy and language

### triage

[app/triage.py](../../app/triage.py) · Turn ticket text and a prompt into one allowed category or None.

Cache the local generator, decode only newly generated tokens and preserve JSON pairs to catch duplicate keys. Stub predictions are a fallback with different evidential value. Unexpected labels fail validation.

**Imports** · `from functools import lru_cache` · `import json` · `import os` · `from transformers import AutoModelForCausalLM, AutoTokenizer` · `import torch` · `from transformers import GenerationConfig`

**Module bindings** · `LABELS`, `TRIAGE_MODEL`, `TRIAGE_REVISION`

**Checks and exceptions** · Inspect [L63](../../app/triage.py#L63) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [14–20](../../app/triage.py#L14-L20) | `local_generator()` | `tokenizer and language model` |
| [23–34](../../app/triage.py#L23-L34) | `stub_output(text)` | `json.dumps({'category': category})` |
| [37–65](../../app/triage.py#L37-L65) | `classify_ticket(text, prompt)` | `None or pairs[0][1]` |

### support generation

[app/support_generation.py](../../app/support_generation.py) · Generate one or many continuations from prompts using the local language model.

Batch prompts and constrain choices for closed questions. Decode generated suffixes separately. Token limits bound output length but cannot guarantee truth.

**Imports** · `import torch` · `from transformers import GenerationConfig` · `from app.triage import local_generator`

**Module bindings** · no module-level assignments

**Checks and exceptions** · Inspect [L31](../../app/support_generation.py#L31) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [9–11](../../app/support_generation.py#L9-L11) | `generate(prompt, max_tokens=80, choices=(), *, assistant_prefix=None)` | `generate_batch([prompt], max_tokens, choices, assistant_prefix=assistant_prefix)[0]` |
| [14–40](../../app/support_generation.py#L14-L40) | `generate_batch(prompts, max_tokens=80, choices=(), *, assistant_prefix=None)` | `decoded strings in batch order` |

### policy retrieval

[app/policy_retrieval.py](../../app/policy_retrieval.py) · Build the persistent policy store or query it for ranked IDs.

Chunk and prefix policies. Verify shape and norms. Convert cosine distances to similarity. Lexical retrieval counts tokens. Fuse top tens by rank, then score pairs. A missing reranker argument retains the fused order. Rebuild when the corpus or backend changes.

**Imports** · `from collections import Counter, defaultdict` · `import json` · `import math` · `import os` · `from pathlib import Path` · `import re` · `import chromadb` · `import numpy as np` · `from sklearn.feature_extraction.text import TfidfVectorizer` · `from sentence_transformers import SentenceTransformer`

**Module bindings** · `EMBED_MODEL`, `EMBED_REVISION`, `RERANK_MODEL`, `RERANK_REVISION`, `COLLECTION`, `STORE`

**Checks and exceptions** · Inspect [L51](../../app/policy_retrieval.py#L51), [L52](../../app/policy_retrieval.py#L52), [L68](../../app/policy_retrieval.py#L68), [L70](../../app/policy_retrieval.py#L70), [L77](../../app/policy_retrieval.py#L77), [L101](../../app/policy_retrieval.py#L101), [L112](../../app/policy_retrieval.py#L112), [L113](../../app/policy_retrieval.py#L113), [L115](../../app/policy_retrieval.py#L115) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [23–24](../../app/policy_retrieval.py#L23-L24) | `tokens(text)` | `re.findall('[a-z0-9]+', text.lower())` |
| [27–44](../../app/policy_retrieval.py#L27-L44) | `recursive_chunks(text, limit=300, separators=('\n\n', '\n', '. ', ' '))` | `list of text pieces` |
| [47–53](../../app/policy_retrieval.py#L47-L53) | `policy_documents()` | `(indexed, max(map(len, raw.values())), max(map(len, indexed.values())))` |
| [56–82](../../app/policy_retrieval.py#L56-L82) | `class Embedder` | `instance with methods below` |
| [57–70](../../app/policy_retrieval.py#L57-L70) | `Embedder.__init__(self, backend, documents)` | `None` |
| [72–82](../../app/policy_retrieval.py#L72-L82) | `Embedder.encode(self, texts)` | `matrix` |
| [85–102](../../app/policy_retrieval.py#L85-L102) | `build_index(backend=EMBED_MODEL)` | `(collection.count(), raw_max, indexed_max, embedder.dimension)` |
| [105–156](../../app/policy_retrieval.py#L105-L156) | `class PolicySearch` | `instance with methods below` |
| [106–119](../../app/policy_retrieval.py#L106-L119) | `PolicySearch.__init__(self)` | `None` |
| [121–128](../../app/policy_retrieval.py#L121-L128) | `PolicySearch.dense(self, query, category=None)` | `ordered ID and similarity pairs` |
| [130–142](../../app/policy_retrieval.py#L130-L142) | `PolicySearch.bm25(self, query)` | `sorted(scores, key=lambda pair: (-pair[1], pair[0]))[:10]` |
| [145–150](../../app/policy_retrieval.py#L145-L150) | `PolicySearch.hybrid(dense, keyword)` | `sorted(scores, key=lambda key: (-scores[key], key))[:10]` |
| [152–156](../../app/policy_retrieval.py#L152-L156) | `PolicySearch.rerank(self, query, hybrid, model)` | `sorted(hybrid, key=dict(zip(hybrid, -scores)).__getitem__) or hybrid` |

### input guard

[guardrails/input_guard.py](../../guardrails/input_guard.py) · Classify incoming text for special treatment and return injection votes.

Test content patterns in order and combine keyword and model flags. Rule order matters for overlapping topics. Harmless quotations can trigger the detector.

**Imports** · `import json` · `import re` · `from app.support_generation import generate`

**Module bindings** · `TRIGGERS`, `SUPPORTIVE`, `BLOCKED`, `CONTENT_RULES`

**Checks and exceptions** · No explicit assertion, raise or exception handler. Dependency failures can propagate.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [19–28](../../guardrails/input_guard.py#L19-L28) | `injection_decisions(text)` | `(keyword, model, keyword or model)` |
| [31–35](../../guardrails/input_guard.py#L31-L35) | `content_action(text)` | `'allow' or action` |

### output guard

[guardrails/output_guard.py](../../guardrails/output_guard.py) · Sanitise generated text using contact and link patterns.

Apply substitutions and inspect allowed domains. Masking text cannot establish whether an answer follows policy. Unusual formatting may evade patterns.

**Imports** · `import re` · `from urllib.parse import urlsplit`

**Module bindings** · `ALLOWED_DOMAINS`, `EMAIL`, `NUMBER`, `LINK`

**Checks and exceptions** · Inspect [L23](../../guardrails/output_guard.py#L23) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [15–33](../../guardrails/output_guard.py#L15-L33) | `sanitize_output(text)` | `NUMBER.sub(mask_number, text)` |

### support answer

[app/support_answer.py](../../app/support_answer.py) · Turn a question into answer, sources, refusal and guard decisions.

Lazy caches defer loading until needed. Empty dense results score negative infinity. Audit mode may keep sources for refused queries. Normal serving stops early. Supportive replies and blocks have distinct refusal semantics. Missing local resources require explicit handling.

**Imports** · `from dataclasses import dataclass` · `from functools import lru_cache` · `import os` · `from pathlib import Path` · `from app.policy_retrieval import PolicySearch, RERANK_MODEL, RERANK_REVISION` · `from app.support_generation import generate` · `from guardrails.input_guard import BLOCKED, SUPPORTIVE, content_action, injection_decisions` · `from guardrails.output_guard import sanitize_output` · `from sentence_transformers import CrossEncoder`

**Module bindings** · `REFUSAL`, `THRESHOLD`

**Checks and exceptions** · No explicit assertion, raise or exception handler. Dependency failures can propagate.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [18–19](../../app/support_answer.py#L18-L19) | `search_engine()` | `PolicySearch()` |
| [23–27](../../app/support_answer.py#L23-L27) | `cross_encoder()` | `configured pair scorer` |
| [30–31](../../app/support_answer.py#L30-L31) | `top_similarity(dense)` | `dense[0][1] if dense else float('-inf')` |
| [35–38](../../app/support_answer.py#L35-L38) | `class PolicyAnswer` | `text, sources, threshold_refused` |
| [41–54](../../app/support_answer.py#L41-L54) | `answer_policy(question, threshold=THRESHOLD, *, audit_retrieval=False)` | `PolicyAnswer with text, IDs and threshold decision` |
| [57–59](../../app/support_answer.py#L57-L59) | `answer(question)` | `support_response(question)['answer']` |
| [62–85](../../app/support_answer.py#L62-L85) | `support_response(question)` | `protected answer, refusal, sources and guard decisions` |

### support judge

[app/support_judge.py](../../app/support_judge.py) · Score an answer against question, expected response and context.

Generate constrained digits by dimension, then short reasons. Strict pairing detects inconsistent sequence lengths. A shared model can reproduce its own biases.

**Imports** · `import json` · `from pathlib import Path` · `from app.support_generation import generate_batch`

**Module bindings** · `DIMENSIONS`, `SCORES`

**Checks and exceptions** · No explicit assertion, raise or exception handler. Dependency failures can propagate.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [12–29](../../app/support_judge.py#L12-L29) | `judge(question, expected, context, answer)` | `score and reason per dimension` |

### partD build index

[scripts/partD_build_index.py](../../scripts/partD_build_index.py) · Choose encoder backend and write the local index from help centre data.

CLI selects standard embeddings or explicit TF-IDF fallback and reports count, lengths and width. Stop readers before rebuilding. Backend changes invalidate comparisons.

**Imports** · `import argparse` · `import torch` · `from app.policy_retrieval import EMBED_MODEL, build_index`

**Module bindings** · no module-level assignments

**Script entry** · [scripts/partD_build_index.py L10–17](../../scripts/partD_build_index.py#L10-L17)

**Checks and exceptions** · No explicit assertion, raise or exception handler. Dependency failures can propagate.

### partD evaluate

[scripts/partD_evaluate.py](../../scripts/partD_evaluate.py) · Run ticket classification and retrieval experiments and write the base report.

Evaluate prompts on the same sample. Track invalid labels separately. Compare golden IDs with each ranking and inspect retrieval failures. Run before the answer evaluation because the report is shared.

**Imports** · `import json` · `import os` · `from pathlib import Path` · `import pandas as pd` · `from sklearn.metrics import confusion_matrix, precision_recall_fscore_support` · `import torch` · `from app.policy_retrieval import PolicySearch, RERANK_MODEL, RERANK_REVISION` · `from app.triage import LABELS, TRIAGE_MODEL, classify_ticket` · `from sentence_transformers import CrossEncoder`

**Module bindings** · `REPORT`, `METHODS`

**Script entry** · [scripts/partD_evaluate.py L166–171](../../scripts/partD_evaluate.py#L166-L171)

**Checks and exceptions** · Inspect [L27](../../scripts/partD_evaluate.py#L27), [L33](../../scripts/partD_evaluate.py#L33), [L34](../../scripts/partD_evaluate.py#L34), [L35](../../scripts/partD_evaluate.py#L35), [L105](../../scripts/partD_evaluate.py#L105), [L121](../../scripts/partD_evaluate.py#L121), [L123](../../scripts/partD_evaluate.py#L123) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [19–21](../../scripts/partD_evaluate.py#L19-L21) | `table(headers, rows)` | `Markdown table` |
| [24–81](../../scripts/partD_evaluate.py#L24-L81) | `triage_report()` | `sections` |
| [84–106](../../scripts/partD_evaluate.py#L84-L106) | `failure_analysis(golden, ranks)` | `miss table` |
| [109–163](../../scripts/partD_evaluate.py#L109-L163) | `retrieval_report()` | `Markdown sections` |

### partD guardrail fixtures

[scripts/partD_guardrail_fixtures.py](../../scripts/partD_guardrail_fixtures.py) · Supply three static sets of challenge inputs and expected behaviours for the answer evaluator.

Separate injection, content and output cases exercise different paths. This file declares examples without running a detector. Passing a finite suite cannot cover all adversarial language.

**Imports** · none

**Module bindings** · `INJECTION`, `CONTENT`, `OUTPUT`

**Checks and exceptions** · No explicit assertion, raise or exception handler. Dependency failures can propagate.

### partD evaluate answers

[scripts/partD_evaluate_answers.py](../../scripts/partD_evaluate_answers.py) · Evaluate refusal thresholds, guardrails, answers, judge scores and optional human review.

Use the golden set and outside questions, render report sections and compare supplied ratings in review order. Check the text matches the reviewed outputs before reusing scores. Threshold selection on a small set is optimistic.

**Imports** · `import argparse` · `import json` · `from pathlib import Path` · `from statistics import mean` · `from unittest.mock import patch` · `import torch` · `from app.support_answer import REFUSAL, THRESHOLD, answer, answer_policy, search_engine, top_similarity` · `from app.support_judge import DIMENSIONS, judge` · `from guardrails.input_guard import BLOCKED, SUPPORTIVE, content_action, injection_decisions` · `from guardrails.output_guard import sanitize_output` · `from scripts.partD_evaluate import REPORT, table` · `from scripts.partD_guardrail_fixtures import CONTENT, INJECTION, OUTPUT`

**Module bindings** · `HEADING`, `REVIEW_HEADING`, `REVIEW`, `THRESHOLDS`, `REVIEW_IDS`, `RETRIEVAL_NOTE`

**Script entry** · [scripts/partD_evaluate_answers.py L196–197](../../scripts/partD_evaluate_answers.py#L196-L197)

**Checks and exceptions** · Inspect [L43](../../scripts/partD_evaluate_answers.py#L43), [L44](../../scripts/partD_evaluate_answers.py#L44), [L45](../../scripts/partD_evaluate_answers.py#L45), [L53](../../scripts/partD_evaluate_answers.py#L53), [L76](../../scripts/partD_evaluate_answers.py#L76), [L83](../../scripts/partD_evaluate_answers.py#L83), [L84](../../scripts/partD_evaluate_answers.py#L84), [L94](../../scripts/partD_evaluate_answers.py#L94), [L97](../../scripts/partD_evaluate_answers.py#L97), [L99](../../scripts/partD_evaluate_answers.py#L99), [L102](../../scripts/partD_evaluate_answers.py#L102), [L103](../../scripts/partD_evaluate_answers.py#L103), [L126](../../scripts/partD_evaluate_answers.py#L126), [L141](../../scripts/partD_evaluate_answers.py#L141), [L180](../../scripts/partD_evaluate_answers.py#L180), [L189](../../scripts/partD_evaluate_answers.py#L189) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [31–32](../../scripts/partD_evaluate_answers.py#L31-L32) | `load_json(path)` | `json.loads(Path(path).read_text(encoding='utf-8'))` |
| [35–36](../../scripts/partD_evaluate_answers.py#L35-L36) | `cell(value)` | escaped cell text |
| [39–70](../../scripts/partD_evaluate_answers.py#L39-L70) | `threshold_report(golden, oos)` | `selected threshold and report blocks` |
| [73–114](../../scripts/partD_evaluate_answers.py#L73-L114) | `guardrail_report()` | `Markdown sections` |
| [117–132](../../scripts/partD_evaluate_answers.py#L117-L132) | `answer_report(golden, threshold)` | `answers` |
| [135–170](../../scripts/partD_evaluate_answers.py#L135-L170) | `review_sections(answers, ratings=None)` | `Markdown sections` |
| [173–193](../../scripts/partD_evaluate_answers.py#L173-L193) | `main()` | `None` |

## Service and operations

### main

[app/main.py](../../app/main.py) · Create the FastAPI app and expose six routes. Load models and threshold on startup.

The lifespan context populates state before yield. Validate the feature builder and hash model bytes. Request models reject extra fields. A successful handler sets a measurement for middleware. Joblib requires trusted files and startup checks cannot validate all future requests.

**Imports** · `from contextlib import asynccontextmanager` · `from hashlib import file_digest` · `import json` · `from pathlib import Path` · `from time import perf_counter` · `from typing import Annotated, Literal` · `from fastapi import FastAPI, Request` · `import joblib` · `import pandas as pd` · `from pydantic import BaseModel, ConfigDict, Field, NaiveDatetime, StringConstraints` · `from sklearn.preprocessing import FunctionTransformer` · `from app.support_answer import support_response` · `from mlops.monitoring import Monitor, eta_confidence` · `from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, ORDER_INPUTS, build_features`

**Module bindings** · `MODELS`, `app`

**Checks and exceptions** · Inspect [L49](../../app/main.py#L49), [L62](../../app/main.py#L62) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [23–34](../../app/main.py#L23-L34) | `class OrderInput` | `restaurant_id, order_ts, city, items, order_value_inr, distance_km, weather, payment_mode, promo_used` |
| [37–40](../../app/main.py#L37-L40) | `class SupportInput` | `question` |
| [43–52](../../app/main.py#L43-L52) | `load_pipeline(filename)` | `(pipeline, version)` |
| [56–65](../../app/main.py#L56-L65) | `lifespan(app)` | `yields control after initialisation` |
| [72–86](../../app/main.py#L72-L86) | `monitor_predictions(request: Request, call_next)` | `await call_next(request) or response` |
| [90–91](../../app/main.py#L90-L91) | `welcome()` | `{'message': 'Welcome to the Zomato Order Intelligence API.'}` |
| [95–96](../../app/main.py#L95-L96) | `health()` | `{'status': 'ok'}` |
| [100–107](../../app/main.py#L100-L107) | `info(request: Request)` | `request fields and both model descriptors` |
| [111–115](../../app/main.py#L111-L115) | `predict_eta(order: OrderInput, request: Request)` | `{'eta_minutes': float(minutes), 'model_version': state.eta_version}` |
| [119–125](../../app/main.py#L119-L125) | `predict_cancel_risk(order: OrderInput, request: Request)` | `score, binary flag, cutoff and hash` |
| [129–130](../../app/main.py#L129-L130) | `ask_support(body: SupportInput)` | `support_response(body.question)` |

### monitoring

[mlops/monitoring.py](../../mlops/monitoring.py) · Turn endpoint measurements into a JSONL event and in-memory snapshot.

Standardise three inputs for ETA typicality. Lock writes and shared counters. Null prediction denotes an error. Cancellation confidence is distance from the threshold. Neither score estimates correctness. State is local to one process.

**Imports** · `from collections import deque` · `from datetime import datetime, timezone` · `import json` · `from pathlib import Path` · `from threading import Lock` · `import numpy as np`

**Module bindings** · `LOG`

**Checks and exceptions** · No explicit assertion, raise or exception handler. Dependency failures can propagate.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [15–23](../../mlops/monitoring.py#L15-L23) | `eta_confidence(order, pipeline)` | `float(1 / (1 + np.sqrt(np.mean(z ** 2))))` |
| [26–54](../../mlops/monitoring.py#L26-L54) | `class Monitor` | `instance with methods below` |
| [27–33](../../mlops/monitoring.py#L27-L33) | `Monitor.__init__(self, path=LOG)` | `None` |
| [35–48](../../mlops/monitoring.py#L35-L48) | `Monitor.record(self, endpoint, version, prediction, confidence, latency_ms)` | `None` |
| [50–54](../../mlops/monitoring.py#L50-L54) | `Monitor.snapshot(self)` | `success and error counts, flag rate and timings` |

### pipeline gates

[mlops/pipeline_gates.py](../../mlops/pipeline_gates.py) · Read splits, pipelines and saved cutoff. Report independent checks and a process exit code.

Check post-transform data, then evaluate held-out scores and output domains. A gate failure maps to exit 1. CLI misuse or unreadable files may fail before all checks. No fitting occurs.

**Imports** · `import argparse` · `import json` · `from pathlib import Path` · `import joblib` · `import numpy as np` · `import pandas as pd` · `from sklearn.metrics import average_precision_score, root_mean_squared_error` · `from src.features import ORDER_INPUTS`

**Module bindings** · no module-level assignments

**Script entry** · [mlops/pipeline_gates.py L101–102](../../mlops/pipeline_gates.py#L101-L102)

**Checks and exceptions** · Inspect [L71](../../mlops/pipeline_gates.py#L71), [L86](../../mlops/pipeline_gates.py#L86), [L102](../../mlops/pipeline_gates.py#L102) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [15–34](../../mlops/pipeline_gates.py#L15-L34) | `data_gate(train, eta, cancel, minimum)` | `error list and diagnostic text` |
| [37–52](../../mlops/pipeline_gates.py#L37-L52) | `model_gate(train, test, minutes, probabilities)` | `error list and diagnostic text` |
| [55–65](../../mlops/pipeline_gates.py#L55-L65) | `output_gate(minutes, probabilities)` | `error list and diagnostic text` |
| [68–77](../../mlops/pipeline_gates.py#L68-L77) | `check(name, gate, *args)` | `True or False` |
| [80–98](../../mlops/pipeline_gates.py#L80-L98) | `main()` | `0 if data_ok and model_ok and output_ok else 1` |

### drift

[mlops/drift.py](../../mlops/drift.py) · Compare two frames or create a deliberately shifted copy. Return per-feature evidence and printable tables.

Freeze numeric quantiles and extend endpoints. Deduplicate boundaries and protect logs from zeros. Compare weather counts separately. Coarse bins may miss changes within bins.

**Imports** · `import numpy as np` · `import pandas as pd` · `from scipy.stats import ks_2samp` · `from src.features import ORDER_INPUTS`

**Module bindings** · `NUMERIC`, `WEATHER`

**Checks and exceptions** · Inspect [L33](../../mlops/drift.py#L33), [L52](../../mlops/drift.py#L52) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [13–19](../../mlops/drift.py#L13-L19) | `psi(reference_counts, actual_counts)` | `float(np.sum((actual - expected) * np.log(actual / expected)))` |
| [22–27](../../mlops/drift.py#L22-L27) | `numeric_counts(reference, actual)` | `two aligned histograms` |
| [30–34](../../mlops/drift.py#L30-L34) | `weather_counts(series)` | `values.value_counts().reindex(WEATHER, fill_value=0).to_numpy()` |
| [37–40](../../mlops/drift.py#L37-L40) | `classify(value)` | `'Monitor' if value <= 0.2 else 'Significant drift' or 'No drift'` |
| [43–57](../../mlops/drift.py#L43-L57) | `compare(reference, actual)` | `pd.DataFrame(rows).set_index('feature')` |
| [60–67](../../mlops/drift.py#L60-L67) | `shifted_copy(test)` | `shifted` |
| [70–77](../../mlops/drift.py#L70-L77) | `markdown(results)` | `'\n'.join(lines)` |

### partE verify

[scripts/partE_verify.py](../../scripts/partE_verify.py) · Drive drift assertions and 200 in-process predictions. Print two tables, latency evidence and 20 events.

Seek from the starting log offset, match responses and compare NumPy percentiles to inclusive quantiles. Concurrent writers would break the count. This exercise omits network overhead.

**Imports** · `from datetime import datetime` · `import json` · `from statistics import quantiles` · `from tempfile import TemporaryDirectory` · `from pathlib import Path` · `from fastapi.testclient import TestClient` · `import numpy as np` · `import pandas as pd` · `from app.main import app` · `from mlops.drift import classify, compare, markdown, shifted_copy, weather_counts` · `from mlops.monitoring import LOG, Monitor` · `from src.features import ORDER_INPUTS`

**Module bindings** · no module-level assignments

**Script entry** · [scripts/partE_verify.py L88–91](../../scripts/partE_verify.py#L88-L91)

**Checks and exceptions** · Inspect [L23](../../scripts/partE_verify.py#L23), [L25](../../scripts/partE_verify.py#L25), [L26](../../scripts/partE_verify.py#L26), [L28](../../scripts/partE_verify.py#L28), [L34](../../scripts/partE_verify.py#L34), [L35](../../scripts/partE_verify.py#L35), [L36](../../scripts/partE_verify.py#L36), [L37](../../scripts/partE_verify.py#L37), [L45](../../scripts/partE_verify.py#L45), [L55](../../scripts/partE_verify.py#L55), [L60](../../scripts/partE_verify.py#L60), [L67](../../scripts/partE_verify.py#L67), [L68](../../scripts/partE_verify.py#L68), [L72](../../scripts/partE_verify.py#L72), [L73](../../scripts/partE_verify.py#L73), [L74](../../scripts/partE_verify.py#L74), [L75](../../scripts/partE_verify.py#L75), [L77](../../scripts/partE_verify.py#L77) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [19–37](../../scripts/partE_verify.py#L19-L37) | `check_drift(train, test)` | `None` |
| [40–85](../../scripts/partE_verify.py#L40-L85) | `check_metrics(test)` | `None` |

### partE responsible ai

[scripts/partE_responsible_ai.py](../../scripts/partE_responsible_ai.py) · Read held-out predictions, training cost sweep, inventory and logs to audit groups and propose oversight.

Treat zero denominators as undefined. Divide scores at two training-derived boundaries and scale counts per thousand. Verify field coverage against source schemas. Needs prediction events. A simulation cannot validate reviewer performance.

**Imports** · `from datetime import datetime` · `from hashlib import sha256` · `import json` · `from pathlib import Path` · `import joblib` · `import numpy as np` · `import pandas as pd` · `from sklearn.metrics import mean_absolute_error, root_mean_squared_error` · `from src.features import ORDER_INPUTS`

**Module bindings** · `CITIES`

**Script entry** · [scripts/partE_responsible_ai.py L118–119](../../scripts/partE_responsible_ai.py#L118-L119)

**Checks and exceptions** · Inspect [L24](../../scripts/partE_responsible_ai.py#L24), [L27](../../scripts/partE_responsible_ai.py#L27), [L31](../../scripts/partE_responsible_ai.py#L31), [L34](../../scripts/partE_responsible_ai.py#L34), [L36](../../scripts/partE_responsible_ai.py#L36), [L58](../../scripts/partE_responsible_ai.py#L58), [L79](../../scripts/partE_responsible_ai.py#L79), [L81](../../scripts/partE_responsible_ai.py#L81), [L89](../../scripts/partE_responsible_ai.py#L89), [L91](../../scripts/partE_responsible_ai.py#L91), [L92](../../scripts/partE_responsible_ai.py#L92), [L93](../../scripts/partE_responsible_ai.py#L93), [L95](../../scripts/partE_responsible_ai.py#L95), [L97](../../scripts/partE_responsible_ai.py#L97), [L98](../../scripts/partE_responsible_ai.py#L98), [L108](../../scripts/partE_responsible_ai.py#L108), [L112](../../scripts/partE_responsible_ai.py#L112) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [18–19](../../scripts/partE_responsible_ai.py#L18-L19) | `ratio(numerator, denominator)` | `numerator / denominator if denominator else np.nan` |
| [22–39](../../scripts/partE_responsible_ai.py#L22-L39) | `policy()` | `(best.threshold, high.threshold, contributions)` |
| [42–64](../../scripts/partE_responsible_ai.py#L42-L64) | `city_metrics(test, flags, minutes)` | `None` |
| [67–99](../../scripts/partE_responsible_ai.py#L67-L99) | `check_privacy()` | `None` |
| [102–115](../../scripts/partE_responsible_ai.py#L102-L115) | `main()` | `None` |

### api checks

[tests/api_checks.py](../../tests/api_checks.py) · Exercise the app through TestClient, comparing responses with offline predictions and checking refusals.

Use the lifespan context so models exist. Test invalid bodies as well as successful examples. Assertions require the full local support setup for normal answers. Coverage is finite and excludes container networking.

**Imports** · `import json` · `from pathlib import Path` · `from fastapi.testclient import TestClient` · `import joblib` · `import numpy as np` · `import pandas as pd` · `import torch` · `from app.main import app` · `from scripts.partD_guardrail_fixtures import INJECTION` · `from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, ORDER_INPUTS`

**Module bindings** · no module-level assignments

**Script entry** · [tests/api_checks.py L88–89](../../tests/api_checks.py#L88-L89)

**Checks and exceptions** · Inspect [L29](../../tests/api_checks.py#L29), [L36](../../tests/api_checks.py#L36), [L37](../../tests/api_checks.py#L37), [L39](../../tests/api_checks.py#L39), [L41](../../tests/api_checks.py#L41), [L42](../../tests/api_checks.py#L42), [L48](../../tests/api_checks.py#L48), [L50](../../tests/api_checks.py#L50), [L51](../../tests/api_checks.py#L51), [L52](../../tests/api_checks.py#L52), [L58](../../tests/api_checks.py#L58), [L60](../../tests/api_checks.py#L60), [L61](../../tests/api_checks.py#L61), [L66](../../tests/api_checks.py#L66), [L74](../../tests/api_checks.py#L74), [L78](../../tests/api_checks.py#L78), [L80](../../tests/api_checks.py#L80), [L82](../../tests/api_checks.py#L82), [L83](../../tests/api_checks.py#L83), [L84](../../tests/api_checks.py#L84) for assertions, raises or handlers.

| Lines | Callable and inputs | Result or fields |
|---|---|---|
| [17–85](../../tests/api_checks.py#L17-L85) | `main()` | `None` |

## Other runtime inputs

- [Zero-shot](../../prompts/triage_zero_shot.txt) and [few-shot](../../prompts/triage_few_shot.txt) prompts define the ticket task. Compare the examples while keeping the evaluation sample fixed.
- [Answer template](../../prompts/rag_answer.txt) receives context and question. [Judge rubric](../../prompts/judge_rubric.txt) drives a separate evaluation pass.
- [Requirements](../../requirements.txt) pin dependencies. The [Dockerfile](../../Dockerfile) installs them before copying the project through [.dockerignore](../../.dockerignore). Check [.gitignore](../../.gitignore) separately before staging. Image context and tracked files have independent rules.
- See the [data dictionary](01_PROJECT_GUIDE.md) for on-disk records and [manual](05_USER_GUIDE.md) for script order.

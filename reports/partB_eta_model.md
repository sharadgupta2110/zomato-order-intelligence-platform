# Part B Stage 1 delivery-time regression

## Problem and baseline

| Item | Definition or measured result |
| --- | --- |
| Business goal | Give customers an estimated delivery duration when they place an order. |
| Regression target | `delivery_time_min`, a continuous duration in minutes. |
| RMSE | Take the square root of the average squared prediction error. The result is in minutes and gives larger misses more weight. |
| Mean baseline | Predict the training mean of **53.916607 minutes** for every order. |
| Baseline test RMSE | **14.749624 minutes**, reported for future comparison. |
| Success criterion | The final test RMSE must be at least 30% lower, at most **10.324737 minutes**. |

## Features and preprocessing

| Step | How it works |
| --- | --- |
| Order-time inputs | `restaurant_id`, `order_ts`, `city`, `items`, `order_value_inr`, `distance_km`, `weather`, `payment_mode`, `promo_used` |
| Restaurant lookup | Left join by restaurant ID for cuisine, historical rating, average prep time and price tier. This assumes the catalogue is available at prediction time. |
| Clock features | Extract local order hour. Mark 19–21 inclusive as peak. Use sine and cosine so consecutive hours remain close across midnight. |
| Restaurant frequency | Count orders per restaurant once over the full original training split, as allowed by the brief because the lookup uses no target. Store the dictionary in FunctionTransformer. A restaurant absent from the lookup receives zero. |
| Interaction | Multiply distance by an indicator for rain or heavy rain. Missing inputs leave the interaction missing. |
| Distance band | Short is ≤3 km, medium is >3 to 7 km, and long is >7 km. These fixed boundaries use no fitted statistics. |
| Pipeline | Use the same build_features function each time. Fit median imputation and standard scaling for numeric inputs, and mode imputation and one-hot encoding for categorical inputs, inside each fit. Drop the first category and ignore unfamiliar categories. |
| Serving assumption | The API will need the same restaurant catalogue and order-time inputs. A missing restaurant lookup produces missing catalogue features for the fitted imputers to fill. |

## Leakage register

| Original column or derived field | Decision and reason |
| --- | --- |
| `order_id` | Exclude. Identifier used to track rows. |
| `customer_id` | Exclude. Raw customer identifier can encourage memorization. |
| `restaurant_id` | Exclude the raw ID. Use it as the catalogue join key and training-frequency lookup key. |
| `order_ts` | Exclude raw timestamp after extracting hour, peak and cyclical features. |
| `prep_time_min` | Exclude. The current order's actual preparation time is unknown at checkout. Historical restaurant average prep time is available from the catalogue. |
| `rider_load` | Exclude. Load for the assigned rider is unavailable at checkout before rider assignment. |
| `delivery_time_min` | Exclude from features. This is the observed target. |
| `cancelled` | Exclude. The cancellation outcome becomes known after placement. |
| `refund_issued` | Exclude. The refund decision follows the order outcome. |
| `is_value_outlier` (derived in Part A) | Exclude. The available order value already describes basket size directly. |

## Validation protocol and rank

| Check | Protocol or result |
| --- | --- |
| Training version | `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411` is the SHA-256 of `data/train.csv`. |
| Five-fold CV | Shuffle with seed 42, use the same folds on the full Part A training split for each configuration, and select each family’s lowest mean CV RMSE. Report the population standard deviation across fold scores. |
| Fixed validation split | Split Part A training once with test_size=0.2 and seed 42. Refit each configuration on 7,654 orders and score on 1,914 orders. |
| How to read the scores | The ETA validation orders also participate in full-training cross-validation. These two measures share data. The held-out Part A test set supplies the final generalization estimate. |
| Design rank with intercept | **30 of 30 columns**, full rank. Dropping a reference category removes the exact redundancy between a complete set of dummies and the intercept. |

## Selected by mean cross-validation RMSE

| Run | Model | Parameters | Mean CV RMSE | CV RMSE SD | Validation RMSE |
| --- | --- | --- | --- | --- | --- |
| ETA-001 | LinearRegression | Defaults | 5.996508 | 0.155839 | 6.023954 |
| ETA-008 | KNN | n_neighbors=15 | 7.677038 | 0.205631 | 7.621326 |
| ETA-047 | Ridge | alpha=1.9306977 | 5.996439 | 0.155805 | 6.023011 |
| ETA-033 | Lasso | alpha=0.013894955, max_iter=20000, tol=1e-06 | 5.991236 | 0.154442 | 6.012470 |
| ETA-031 | ElasticNet | alpha=0.0026826958, l1_ratio=0.8, max_iter=20000, tol=1e-06 | 5.995308 | 0.155635 | 6.019855 |
| RF-002 | RandomForest | max_depth=9, min_samples_leaf=5, n_estimators=160, n_jobs=1, oob_score=True, random_state=42 | 6.237049 | 0.138233 | 6.203402 |
| XGB-009 | XGBoost | eval_metric=rmse, learning_rate=0.08, max_depth=2, min_child_weight=15, n_estimators=400, n_jobs=1, objective=reg:squarederror, random_state=42, reg_lambda=15.0, subsample=1.0, tree_method=hist | 6.067553 | 0.164760 | 6.058275 |

## KNN grid

| Run | Model | Parameters | Mean CV RMSE | CV RMSE SD | Validation RMSE |
| --- | --- | --- | --- | --- | --- |
| ETA-002 | KNN | n_neighbors=3 | 8.437558 | 0.160236 | 8.347381 |
| ETA-003 | KNN | n_neighbors=5 | 7.959461 | 0.205505 | 7.807350 |
| ETA-004 | KNN | n_neighbors=7 | 7.797823 | 0.215364 | 7.692011 |
| ETA-005 | KNN | n_neighbors=9 | 7.729529 | 0.219140 | 7.646981 |
| ETA-006 | KNN | n_neighbors=11 | 7.683952 | 0.208353 | 7.608950 |
| ETA-007 | KNN | n_neighbors=13 | 7.679412 | 0.199461 | 7.600487 |
| ETA-008 | KNN | n_neighbors=15 | 7.677038 | 0.205631 | 7.621326 |
| ETA-009 | KNN | n_neighbors=17 | 7.679783 | 0.201905 | 7.616335 |
| ETA-010 | KNN | n_neighbors=19 | 7.695507 | 0.211163 | 7.631124 |
| ETA-011 | KNN | n_neighbors=21 | 7.700184 | 0.215331 | 7.647323 |
| ETA-012 | KNN | n_neighbors=23 | 7.716566 | 0.220788 | 7.665669 |
| ETA-013 | KNN | n_neighbors=25 | 7.731245 | 0.216810 | 7.668151 |
| ETA-014 | KNN | n_neighbors=27 | 7.743568 | 0.225902 | 7.660821 |
| ETA-015 | KNN | n_neighbors=29 | 7.767462 | 0.226616 | 7.683447 |
| ETA-016 | KNN | n_neighbors=31 | 7.778349 | 0.225533 | 7.705564 |

## Regularisation grids

| Grid | Method |
| --- | --- |
| Ridge and Lasso | Eight alpha values spaced logarithmically from 0.0001 to 10. |
| ElasticNet | The same eight alpha values crossed with L1 ratios 0.2, 0.5 and 0.8. |

| Run | Model | Parameters | Mean CV RMSE | CV RMSE SD | Validation RMSE |
| --- | --- | --- | --- | --- | --- |
| ETA-017 | Ridge | alpha=0.0001 | 5.996508 | 0.155839 | 6.023954 |
| ETA-018 | Lasso | alpha=0.0001, max_iter=20000, tol=1e-06 | 5.996423 | 0.155833 | 6.023795 |
| ETA-019 | ElasticNet | alpha=0.0001, l1_ratio=0.2, max_iter=20000, tol=1e-06 | 5.996459 | 0.155826 | 6.023613 |
| ETA-020 | ElasticNet | alpha=0.0001, l1_ratio=0.5, max_iter=20000, tol=1e-06 | 5.996445 | 0.155829 | 6.023680 |
| ETA-021 | ElasticNet | alpha=0.0001, l1_ratio=0.8, max_iter=20000, tol=1e-06 | 5.996432 | 0.155831 | 6.023748 |
| ETA-022 | Ridge | alpha=0.00051794747 | 5.996508 | 0.155839 | 6.023954 |
| ETA-023 | Lasso | alpha=0.00051794747, max_iter=20000, tol=1e-06 | 5.996134 | 0.155824 | 6.023238 |
| ETA-024 | ElasticNet | alpha=0.00051794747, l1_ratio=0.2, max_iter=20000, tol=1e-06 | 5.996363 | 0.155777 | 6.022304 |
| ETA-025 | ElasticNet | alpha=0.00051794747, l1_ratio=0.5, max_iter=20000, tol=1e-06 | 5.996248 | 0.155791 | 6.022627 |
| ETA-026 | ElasticNet | alpha=0.00051794747, l1_ratio=0.8, max_iter=20000, tol=1e-06 | 5.996171 | 0.155809 | 6.022984 |
| ETA-027 | Ridge | alpha=0.0026826958 | 5.996508 | 0.155839 | 6.023953 |
| ETA-028 | Lasso | alpha=0.0026826958, max_iter=20000, tol=1e-06 | 5.994651 | 0.155494 | 6.020681 |
| ETA-029 | ElasticNet | alpha=0.0026826958, l1_ratio=0.2, max_iter=20000, tol=1e-06 | 5.998268 | 0.155688 | 6.018408 |
| ETA-030 | ElasticNet | alpha=0.0026826958, l1_ratio=0.5, max_iter=20000, tol=1e-06 | 5.996528 | 0.155698 | 6.018861 |
| ETA-031 | ElasticNet | alpha=0.0026826958, l1_ratio=0.8, max_iter=20000, tol=1e-06 | 5.995308 | 0.155635 | 6.019855 |
| ETA-032 | Ridge | alpha=0.013894955 | 5.996507 | 0.155838 | 6.023947 |
| ETA-033 | Lasso | alpha=0.013894955, max_iter=20000, tol=1e-06 | 5.991236 | 0.154442 | 6.012470 |
| ETA-034 | ElasticNet | alpha=0.013894955, l1_ratio=0.2, max_iter=20000, tol=1e-06 | 6.039897 | 0.156586 | 6.038041 |
| ETA-035 | ElasticNet | alpha=0.013894955, l1_ratio=0.5, max_iter=20000, tol=1e-06 | 6.017227 | 0.155963 | 6.022471 |
| ETA-036 | ElasticNet | alpha=0.013894955, l1_ratio=0.8, max_iter=20000, tol=1e-06 | 5.998851 | 0.154819 | 6.012580 |
| ETA-037 | Ridge | alpha=0.071968567 | 5.996504 | 0.155837 | 6.023917 |
| ETA-038 | Lasso | alpha=0.071968567, max_iter=20000, tol=1e-06 | 6.012759 | 0.155439 | 6.020802 |
| ETA-039 | ElasticNet | alpha=0.071968567, l1_ratio=0.2, max_iter=20000, tol=1e-06 | 6.291690 | 0.158322 | 6.251573 |
| ETA-040 | ElasticNet | alpha=0.071968567, l1_ratio=0.5, max_iter=20000, tol=1e-06 | 6.211017 | 0.158551 | 6.178051 |
| ETA-041 | ElasticNet | alpha=0.071968567, l1_ratio=0.8, max_iter=20000, tol=1e-06 | 6.100462 | 0.157887 | 6.082868 |
| ETA-042 | Ridge | alpha=0.37275937 | 5.996488 | 0.155832 | 6.023764 |
| ETA-043 | Lasso | alpha=0.37275937, max_iter=20000, tol=1e-06 | 6.365638 | 0.159110 | 6.340573 |
| ETA-044 | ElasticNet | alpha=0.37275937, l1_ratio=0.2, max_iter=20000, tol=1e-06 | 7.055052 | 0.167307 | 6.977386 |
| ETA-045 | ElasticNet | alpha=0.37275937, l1_ratio=0.5, max_iter=20000, tol=1e-06 | 6.811083 | 0.161134 | 6.749160 |
| ETA-046 | ElasticNet | alpha=0.37275937, l1_ratio=0.8, max_iter=20000, tol=1e-06 | 6.565706 | 0.157522 | 6.527103 |
| ETA-047 | Ridge | alpha=1.9306977 | 5.996439 | 0.155805 | 6.023011 |
| ETA-048 | Lasso | alpha=1.9306977, max_iter=20000, tol=1e-06 | 7.570486 | 0.160399 | 7.587369 |
| ETA-049 | ElasticNet | alpha=1.9306977, l1_ratio=0.2, max_iter=20000, tol=1e-06 | 9.941360 | 0.228674 | 9.793638 |
| ETA-050 | ElasticNet | alpha=1.9306977, l1_ratio=0.5, max_iter=20000, tol=1e-06 | 9.367141 | 0.215033 | 9.244969 |
| ETA-051 | ElasticNet | alpha=1.9306977, l1_ratio=0.8, max_iter=20000, tol=1e-06 | 8.441916 | 0.188032 | 8.380030 |
| ETA-052 | Ridge | alpha=10.0 | 5.997058 | 0.155719 | 6.020099 |
| ETA-053 | Lasso | alpha=10.0, max_iter=20000, tol=1e-06 | 13.503126 | 0.313048 | 13.268822 |
| ETA-054 | ElasticNet | alpha=10.0, l1_ratio=0.2, max_iter=20000, tol=1e-06 | 13.397343 | 0.275364 | 13.182269 |
| ETA-055 | ElasticNet | alpha=10.0, l1_ratio=0.5, max_iter=20000, tol=1e-06 | 13.647943 | 0.276996 | 13.443621 |
| ETA-056 | ElasticNet | alpha=10.0, l1_ratio=0.8, max_iter=20000, tol=1e-06 | 13.691970 | 0.283356 | 13.483435 |

## Linear coefficients and Lasso feature selection

| Feature | Coefficient (min) | Change in prediction with other inputs held fixed |
| --- | --- | --- |
| `weather_heavy_rain` | +14.0068 | +14.0068 min for heavy_rain versus clear |
| `distance_km` | +11.0980 | +11.0980 min per training standard deviation (2.7114 input units) |
| `weather_rain` | +5.9079 | +5.9079 min for rain versus clear |

| Categorical feature | Dropped baseline |
| --- | --- |
| city | Bengaluru |
| weather | clear |
| payment_mode | card |
| cuisine | Biryani |
| distance_band | long |

| Result | Explanation |
| --- | --- |
| Interpreting units | Numeric coefficients use standard deviations because the inputs are scaled. Each dummy compares its category with the dropped baseline. Coefficients describe the fitted model, and correlated or derived inputs can limit their interpretation. |
| Exact Lasso zeros | 8 of 29 coefficients. `items`, `hour_sin`, `hour_cos`, `city_Mumbai`, `city_Pune`, `payment_mode_cod`, `payment_mode_wallet`, `distance_band_medium`. |
| Why Lasso selects features | Lasso adds an absolute-value (L1) penalty whose corner at zero can set a coefficient exactly to zero. Ridge uses a smooth squared (L2) penalty that generally shrinks coefficients without selecting features this way. A zeroed dummy gives its category the same fitted contribution as its baseline. |

## Tree search results

| Search | Protocol |
| --- | --- |
| Random forest | Exhaustive grid over 100 or 160 trees, maximum depth 9 or 15, and minimum leaf size 5 or 10. |
| XGBoost | Seed 42 randomized search of 20 configurations without replacement over tree count, depth, learning rate, minimum child weight, row subsampling, and L2 penalty. |
| Validation-only early stopping | Start from the XGBoost CV winner's settings, allow up to 800 trees, and stop after 30 rounds without improvement. Best iteration **206** (zero-based, 207 trees). The same validation set guides stopping and measures its diagnostic RMSE, so this row is excluded from final selection. |

| Run | Model | Parameters | Mean CV RMSE | CV RMSE SD | Validation RMSE |
| --- | --- | --- | --- | --- | --- |
| RF-001 | RandomForest | max_depth=9, min_samples_leaf=5, n_estimators=100, n_jobs=1, oob_score=True, random_state=42 | 6.241794 | 0.138703 | 6.213043 |
| RF-002 | RandomForest | max_depth=9, min_samples_leaf=5, n_estimators=160, n_jobs=1, oob_score=True, random_state=42 | 6.237049 | 0.138233 | 6.203402 |
| RF-003 | RandomForest | max_depth=9, min_samples_leaf=10, n_estimators=100, n_jobs=1, oob_score=True, random_state=42 | 6.257569 | 0.135883 | 6.224534 |
| RF-004 | RandomForest | max_depth=9, min_samples_leaf=10, n_estimators=160, n_jobs=1, oob_score=True, random_state=42 | 6.253864 | 0.132235 | 6.220317 |
| RF-005 | RandomForest | max_depth=15, min_samples_leaf=5, n_estimators=100, n_jobs=1, oob_score=True, random_state=42 | 6.300302 | 0.146055 | 6.267516 |
| RF-006 | RandomForest | max_depth=15, min_samples_leaf=5, n_estimators=160, n_jobs=1, oob_score=True, random_state=42 | 6.291717 | 0.140998 | 6.260482 |
| RF-007 | RandomForest | max_depth=15, min_samples_leaf=10, n_estimators=100, n_jobs=1, oob_score=True, random_state=42 | 6.274143 | 0.135588 | 6.243434 |
| RF-008 | RandomForest | max_depth=15, min_samples_leaf=10, n_estimators=160, n_jobs=1, oob_score=True, random_state=42 | 6.271637 | 0.130300 | 6.238936 |
| XGB-001 | XGBoost | eval_metric=rmse, learning_rate=0.03, max_depth=5, min_child_weight=15, n_estimators=150, n_jobs=1, objective=reg:squarederror, random_state=42, reg_lambda=1.0, subsample=0.8, tree_method=hist | 6.107531 | 0.150108 | 6.082803 |
| XGB-002 | XGBoost | eval_metric=rmse, learning_rate=0.1, max_depth=3, min_child_weight=8, n_estimators=150, n_jobs=1, objective=reg:squarederror, random_state=42, reg_lambda=1.0, subsample=0.8, tree_method=hist | 6.090681 | 0.152054 | 6.099936 |
| XGB-003 | XGBoost | eval_metric=rmse, learning_rate=0.08, max_depth=5, min_child_weight=15, n_estimators=150, n_jobs=1, objective=reg:squarederror, random_state=42, reg_lambda=15.0, subsample=1.0, tree_method=hist | 6.143730 | 0.151545 | 6.117305 |
| XGB-004 | XGBoost | eval_metric=rmse, learning_rate=0.05, max_depth=3, min_child_weight=15, n_estimators=150, n_jobs=1, objective=reg:squarederror, random_state=42, reg_lambda=5.0, subsample=1.0, tree_method=hist | 6.091526 | 0.163114 | 6.059187 |
| XGB-005 | XGBoost | eval_metric=rmse, learning_rate=0.03, max_depth=2, min_child_weight=8, n_estimators=150, n_jobs=1, objective=reg:squarederror, random_state=42, reg_lambda=15.0, subsample=1.0, tree_method=hist | 6.718635 | 0.217507 | 6.631920 |
| XGB-006 | XGBoost | eval_metric=rmse, learning_rate=0.05, max_depth=3, min_child_weight=8, n_estimators=250, n_jobs=1, objective=reg:squarederror, random_state=42, reg_lambda=15.0, subsample=1.0, tree_method=hist | 6.079369 | 0.153202 | 6.037775 |
| XGB-007 | XGBoost | eval_metric=rmse, learning_rate=0.08, max_depth=4, min_child_weight=15, n_estimators=400, n_jobs=1, objective=reg:squarederror, random_state=42, reg_lambda=15.0, subsample=1.0, tree_method=hist | 6.172454 | 0.138234 | 6.163690 |
| XGB-008 | XGBoost | eval_metric=rmse, learning_rate=0.05, max_depth=3, min_child_weight=8, n_estimators=250, n_jobs=1, objective=reg:squarederror, random_state=42, reg_lambda=15.0, subsample=0.8, tree_method=hist | 6.071271 | 0.157767 | 6.044250 |
| XGB-009 | XGBoost | eval_metric=rmse, learning_rate=0.08, max_depth=2, min_child_weight=15, n_estimators=400, n_jobs=1, objective=reg:squarederror, random_state=42, reg_lambda=15.0, subsample=1.0, tree_method=hist | 6.067553 | 0.164760 | 6.058275 |
| XGB-010 | XGBoost | eval_metric=rmse, learning_rate=0.08, max_depth=5, min_child_weight=8, n_estimators=400, n_jobs=1, objective=reg:squarederror, random_state=42, reg_lambda=1.0, subsample=1.0, tree_method=hist | 6.295237 | 0.150829 | 6.282282 |
| XGB-011 | XGBoost | eval_metric=rmse, learning_rate=0.05, max_depth=5, min_child_weight=3, n_estimators=400, n_jobs=1, objective=reg:squarederror, random_state=42, reg_lambda=5.0, subsample=1.0, tree_method=hist | 6.210874 | 0.128417 | 6.201323 |
| XGB-012 | XGBoost | eval_metric=rmse, learning_rate=0.1, max_depth=4, min_child_weight=8, n_estimators=150, n_jobs=1, objective=reg:squarederror, random_state=42, reg_lambda=15.0, subsample=0.8, tree_method=hist | 6.121564 | 0.154793 | 6.083977 |
| XGB-013 | XGBoost | eval_metric=rmse, learning_rate=0.08, max_depth=5, min_child_weight=15, n_estimators=150, n_jobs=1, objective=reg:squarederror, random_state=42, reg_lambda=1.0, subsample=1.0, tree_method=hist | 6.173062 | 0.144394 | 6.175269 |
| XGB-014 | XGBoost | eval_metric=rmse, learning_rate=0.08, max_depth=2, min_child_weight=8, n_estimators=400, n_jobs=1, objective=reg:squarederror, random_state=42, reg_lambda=5.0, subsample=0.8, tree_method=hist | 6.076290 | 0.162063 | 6.074975 |
| XGB-015 | XGBoost | eval_metric=rmse, learning_rate=0.1, max_depth=2, min_child_weight=8, n_estimators=400, n_jobs=1, objective=reg:squarederror, random_state=42, reg_lambda=15.0, subsample=0.8, tree_method=hist | 6.084873 | 0.158783 | 6.083906 |
| XGB-016 | XGBoost | eval_metric=rmse, learning_rate=0.1, max_depth=3, min_child_weight=15, n_estimators=250, n_jobs=1, objective=reg:squarederror, random_state=42, reg_lambda=1.0, subsample=1.0, tree_method=hist | 6.117809 | 0.158172 | 6.080711 |
| XGB-017 | XGBoost | eval_metric=rmse, learning_rate=0.03, max_depth=3, min_child_weight=3, n_estimators=400, n_jobs=1, objective=reg:squarederror, random_state=42, reg_lambda=1.0, subsample=1.0, tree_method=hist | 6.084526 | 0.158871 | 6.086675 |
| XGB-018 | XGBoost | eval_metric=rmse, learning_rate=0.1, max_depth=5, min_child_weight=15, n_estimators=150, n_jobs=1, objective=reg:squarederror, random_state=42, reg_lambda=5.0, subsample=1.0, tree_method=hist | 6.170755 | 0.135640 | 6.138965 |
| XGB-019 | XGBoost | eval_metric=rmse, learning_rate=0.1, max_depth=3, min_child_weight=3, n_estimators=400, n_jobs=1, objective=reg:squarederror, random_state=42, reg_lambda=5.0, subsample=0.8, tree_method=hist | 6.164877 | 0.151508 | 6.145066 |
| XGB-020 | XGBoost | eval_metric=rmse, learning_rate=0.03, max_depth=3, min_child_weight=15, n_estimators=250, n_jobs=1, objective=reg:squarederror, random_state=42, reg_lambda=1.0, subsample=0.8, tree_method=hist | 6.076472 | 0.155663 | 6.044002 |
| XGB-EARLY | XGBoost | early_stopping_rounds=30, eval_metric=rmse, learning_rate=0.08, max_depth=2, min_child_weight=15, n_estimators=800, n_jobs=1, objective=reg:squarederror, random_state=42, reg_lambda=15.0, subsample=1.0, tree_method=hist | — | — | 6.049058 |

## Random forest diagnostics

| Run | Out-of-bag R² | ETA validation R² |
| --- | --- | --- |
| RF-002 | 0.816154 | 0.812023 |

| Feature | Impurity importance |
| --- | --- |
| distance_km | 0.708144 |
| avg_prep_min | 0.132591 |
| distance_in_rain | 0.060642 |
| peak_hour | 0.026631 |
| weather_clear | 0.017914 |

| Feature | Mean validation RMSE increase (min) | Permutation SD |
| --- | --- | --- |
| distance_km | 9.698658 | 0.139112 |
| avg_prep_min | 2.714220 | 0.104751 |
| distance_in_rain | 1.356631 | 0.075923 |
| peak_hour | 0.735260 | 0.041675 |
| weather_clear | 0.352918 | 0.019238 |

Out-of-bag predictions use trees that skipped a training order when drawing their bootstrap samples. Impurity scores reward split gains during fitting and can favour variables with many split points, while validation permutation measures how much predictions suffer when a transformed column is shuffled and can assign less importance to predictors that have correlated substitutes.

## Final selection and held-out evaluation

Select the lowest mean CV RMSE configuration within each model family. Among those family winners, select the lowest fixed validation RMSE, breaking ties by mean CV RMSE. Refit that configuration on the full training split before reading the test set.

| Result | Value |
| --- | --- |
| Selected model | Lasso. Selected ETA-033 on training-only evidence. Refit on full Part A train. |
| Parameters | `{"alpha": 0.013894955, "max_iter": 20000, "tol": 1e-06}` |
| Pre-refit validation RMSE | 6.012470 min |
| Test RMSE | 6.110596 min |
| Test MAE | 4.652503 min |
| Test R² | 0.828352 |
| RMSE reduction | **58.57%** versus the mean baseline. **Met** the 30% target. |
| Test residual mean (actual − predicted) | +0.006595 min |
| Test residual sample SD | 6.111870 min |

The average absolute miss was 4.65 minutes. RMSE gives larger misses extra weight.

### Test errors by city

| Segment | Orders | RMSE (min) | Residual SD (min) |
| --- | --- | --- | --- |
| Bengaluru | 518 | 5.864242 | 5.869303 |
| Delhi | 450 | 5.963712 | 5.968055 |
| Hyderabad | 426 | 5.890268 | 5.895393 |
| Mumbai | 525 | 6.101537 | 6.106972 |
| Pune | 473 | 6.690407 | 6.684066 |

### Test errors by distance

Short covers up to 3 km, medium covers over 3 through 7 km, and long covers over 7 km. Orders with missing distance have a separate row. Spread uses the sample standard deviation.

| Segment | Orders | RMSE (min) | Residual SD (min) |
| --- | --- | --- | --- |
| short | 950 | 5.072401 | 5.073340 |
| medium | 1021 | 5.501759 | 5.493598 |
| long | 330 | 6.840059 | 6.839850 |
| distance missing | 91 | 14.269191 | 14.289863 |

Residual spread increased in each band from short to medium to long trips (5.07, 5.49, 6.84 minutes). ETA ranges should reflect the observed spread in each segment.

The least reliable segments by RMSE were Pune by city and distance missing by distance grouping, so the overall error understates uncertainty for those orders. The evaluation uses synthetic orders and cannot establish accuracy on a live delivery network.

## Saved pipeline

| Check | Result |
| --- | --- |
| Path | `models/eta_pipeline.joblib` |
| Size | 3,426 bytes, below 25 MB |
| SHA-256 | `6dc8570f2ab16b4d077327918978d4ffdbe99d0fda31ce59515eb0f8341b3223` |
| Reload | The first step was FunctionTransformer with build_features and the training restaurant frequencies. Five reloaded test predictions matched the original fit within 1e-9 minutes. |
| Safe loading | Never load an untrusted joblib file because deserialization can execute arbitrary code. |

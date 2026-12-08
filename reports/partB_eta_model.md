# Part B Stage 1 delivery-time regression

## Problem and baseline

| Item | Definition or measured result |
| --- | --- |
| Business goal | Give customers an estimated delivery duration when they place an order. |
| Regression target | `delivery_time_min`, a continuous duration in minutes. |
| RMSE | Take the square root of the average squared prediction error. The result is in minutes and gives larger misses more weight. |
| Mean baseline | Predict the training mean of **53.916607 minutes** for every order. |
| Baseline test RMSE | **14.749624 minutes**, reported for future comparison. |
| Success criterion | The final test RMSE must be at least 30% lower, at most **10.324737 minutes**. Final-model performance is pending. |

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
| How to read the scores | The ETA validation orders also participate in full-training cross-validation. The two measures are complementary checks on the training data. Final generalization will be measured on the separate Part A test set. |
| Design rank with intercept | **30 of 30 columns**, full rank. Dropping a reference category removes the exact redundancy between a complete set of dummies and the intercept. |

## Selected by mean cross-validation RMSE

| Run | Model | Parameters | Mean CV RMSE | CV RMSE SD | Validation RMSE |
| --- | --- | --- | --- | --- | --- |
| ETA-001 | LinearRegression | Defaults | 5.996508 | 0.155839 | 6.023954 |
| ETA-008 | KNN | n_neighbors=15 | 7.677038 | 0.205631 | 7.621326 |
| ETA-047 | Ridge | alpha=1.9306977 | 5.996439 | 0.155805 | 6.023011 |
| ETA-033 | Lasso | alpha=0.013894955, max_iter=20000, tol=1e-06 | 5.991236 | 0.154442 | 6.012470 |
| ETA-031 | ElasticNet | alpha=0.0026826958, l1_ratio=0.8, max_iter=20000, tol=1e-06 | 5.995308 | 0.155635 | 6.019855 |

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

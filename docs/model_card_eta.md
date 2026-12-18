# Delivery time model card

**Lasso ETA-033** · scikit-learn 1.6.1 · `models/eta_pipeline.joblib`

Version (SHA-256) `6dc8570f2ab16b4d077327918978d4ffdbe99d0fda31ce59515eb0f8341b3223`

## Scope and training

Estimate minutes at checkout for synthetic orders in five Indian cities. Show the value as an estimate.
Exclude guarantees, driver discipline, pay decisions and decisions about individual restaurants.
The seed-2026 generator and Part A cleaning produced 9,568 training orders and 2,392 held-out orders.
The target is delivery_time_min. The random split does not measure future-season performance.

Inputs are timestamp, restaurant key, city, basket count and value, distance, weather, payment mode and promotion use.
The key joins restaurant metadata and training-only counts. The model uses time cycles, distance bands and rain interactions.
Kitchen duration and assigned rider load are unavailable at checkout. Order and customer keys, outcomes and refunds are excluded.
Imputation, scaling and category encoding are fitted inside training folds.

Five shuffled folds (seed 42) compared mean RMSE across configurations. A fixed 80/20 training split supplied validation scores.
Lasso with alpha 0.013894955 achieved mean CV RMSE 5.991236 and validation RMSE 6.012470.
The final estimator was refitted on all training orders. See [ETA experiments](../reports/partB_eta_model.md).

## Held-out results

Training-mean baseline RMSE was 14.749624 minutes. Lasso achieved RMSE 6.110596, MAE 4.652503 and R² 0.828352, reducing RMSE by 58.57%.

| City | Orders | RMSE minutes | MAE minutes |
| --- | ---: | ---: | ---: |
| Bengaluru | 518 | 5.864242 | 4.639639 |
| Mumbai | 525 | 6.101537 | 4.692995 |
| Delhi | 450 | 5.963712 | 4.553732 |
| Hyderabad | 426 | 5.890268 | 4.255590 |
| Pune | 473 | 6.690407 | 5.073087 |

## Limitations, ethics and monitoring

Pune has the largest observed error. A single synthetic split cannot establish the cause or guarantee service quality.
Linear estimates may extrapolate poorly during unusual weather or long trips. The logged typicality score cannot quantify prediction error.
Underestimates may encourage unsafe delivery pressure. Allow staff to revise estimates and explain delays.
Track positive outputs, P99 latency, errors and input PSI. With authorised outcomes, review RMSE and MAE by city and weather.
Investigate PSI above 0.2 and require fresh labelled evaluation and release gates before replacing the model.

# Part B Stage 3 neural cancellation challenger

## Architecture and training

The CPU network uses 34 inputs, hidden widths 64 and 32, and one output logit. Each hidden linear layer is followed by batch normalisation and ReLU. Every linear layer uses He initialisation. The output linear layer produces a raw score.

| Position | Fitted Stage 2 feature |
| --- | --- |
| 1 | items |
| 2 | order_value_inr |
| 3 | distance_km |
| 4 | promo_used |
| 5 | rating |
| 6 | avg_prep_min |
| 7 | price_tier |
| 8 | restaurant_frequency |
| 9 | hour |
| 10 | peak_hour |
| 11 | hour_sin |
| 12 | hour_cos |
| 13 | distance_in_rain |
| 14 | city_Bengaluru |
| 15 | city_Delhi |
| 16 | city_Hyderabad |
| 17 | city_Mumbai |
| 18 | city_Pune |
| 19 | weather_clear |
| 20 | weather_heavy_rain |
| 21 | weather_rain |
| 22 | payment_mode_card |
| 23 | payment_mode_cod |
| 24 | payment_mode_upi |
| 25 | payment_mode_wallet |
| 26 | cuisine_Biryani |
| 27 | cuisine_Chinese |
| 28 | cuisine_Desserts |
| 29 | cuisine_North Indian |
| 30 | cuisine_Pizza |
| 31 | cuisine_South Indian |
| 32 | distance_band_long |
| 33 | distance_band_medium |
| 34 | distance_band_short |

Manual parameters: (34 × 64 + 64) + (64 × 32 + 32) + (32 × 1 + 1) + 2 × (64 + 32) = **4,545**. PyTorch counted **4,545**. Assertion passed.

The stratified seed-42 split uses 7,654 training rows with 501 cancellations and 1,914 validation rows with 125 cancellations. Both splits reuse the frozen Stage 2 feature builder and fitted preprocessing as required by the brief. Those preprocessing statistics were fitted on all Part A training rows, including this validation subset, and used no labels. Network weights and positive loss weighting use only the 80% fit partition.

| Partition | Completed | Cancelled |
| --- | --- | --- |
| Training | 7,153 | 501 |
| Validation | 1,789 | 125 |

Training uses Adam, BCEWithLogitsLoss with positive weight 14.277445, and shuffled mini-batches of 256. A singleton final batch is dropped when present because batch normalisation needs multiple rows. Adam starts at 0.001, a conservative default for scaled features. BCEWithLogitsLoss combines sigmoid and binary cross-entropy in a numerically stable operation for large positive or negative logits. The standalone sigmoid is used only for probability estimates. Python, NumPy and PyTorch use seed 42.

Validation runs in inference mode. ReduceLROnPlateau halves the learning rate after a plateau in validation average precision. The learning rate shown is the rate used during that epoch.

## Epoch history

| Epoch | Weighted train loss | Weighted validation loss | Validation PR-AUC | Learning rate |
| --- | --- | --- | --- | --- |
| 1 | 1.352874 | 1.250627 | 0.135056 | 0.001 |
| 2 | 1.214685 | 1.207552 | 0.161435 | 0.001 |
| 3 | 1.155245 | 1.183692 | 0.175849 | 0.001 |
| 4 | 1.116174 | 1.165852 | 0.184184 | 0.001 |
| 5 | 1.079711 | 1.156872 | 0.189763 | 0.001 |
| 6 | 1.053083 | 1.144815 | 0.202336 | 0.001 |
| 7 | 1.030143 | 1.147732 | 0.196799 | 0.001 |
| 8 | 1.016437 | 1.149788 | 0.199568 | 0.001 |
| 9 | 0.995252 | 1.149324 | 0.205666 | 0.001 |
| 10 | 0.978904 | 1.158545 | 0.200401 | 0.001 |
| 11 | 0.971247 | 1.154537 | 0.203416 | 0.001 |
| 12 | 0.953471 | 1.172890 | 0.203367 | 0.001 |
| 13 | 0.934195 | 1.174121 | 0.206467 | 0.0005 |
| 14 | 0.928498 | 1.180753 | 0.202898 | 0.0005 |
| 15 | 0.925670 | 1.184090 | 0.200785 | 0.0005 |
| 16 | 0.920193 | 1.195613 | 0.196498 | 0.0005 |
| 17 | 0.906299 | 1.196997 | 0.198275 | 0.00025 |
| 18 | 0.904282 | 1.200212 | 0.196075 | 0.00025 |
| 19 | 0.898976 | 1.202884 | 0.196095 | 0.00025 |
| 20 | 0.896345 | 1.200277 | 0.198358 | 0.000125 |
| 21 | 0.892249 | 1.203487 | 0.197061 | 0.000125 |

Best epoch was **13**, with validation PR-AUC **0.206467**. Early stopping triggered at epoch 21 after 8 epochs without an improvement.

## Checkpoint and operating threshold

`models/cancel_mlp.pt` stores the best state dictionary (24,821 bytes, SHA-256 `b86ae9741b70ddda8d815b69723a0959d633b43ab6b4285efc4bb6a05a1bd1ed`). A fresh model reloaded it and matched the original best epoch validation logits within 1e-6 (maximum absolute difference 0).

The MLP threshold **0.64** minimized validation cost (INR 5,987.46 per 1,000 orders). Both models use the Stage 2 cost rule (INR 120 per false negative and INR 15 per false positive), sweeping 0.05–0.95 in increments of 0.01 and breaking ties toward the lower threshold. XGBoost retains its saved training out-of-fold threshold. The test orders were scored after the choices were fixed.

| Threshold | TN | FP | FN | TP | Validation cost (INR per 1,000) |
| --- | --- | --- | --- | --- | --- |
| 0.05 | 65 | 1724 | 1 | 124 | 13573.667712 |
| 0.06 | 86 | 1703 | 2 | 123 | 13471.786834 |
| 0.07 | 119 | 1670 | 2 | 123 | 13213.166144 |
| 0.08 | 151 | 1638 | 2 | 123 | 12962.382445 |
| 0.09 | 190 | 1599 | 3 | 122 | 12719.435737 |
| 0.10 | 226 | 1563 | 3 | 122 | 12437.304075 |
| 0.11 | 265 | 1524 | 5 | 120 | 12257.053292 |
| 0.12 | 292 | 1497 | 6 | 119 | 12108.150470 |
| 0.13 | 330 | 1459 | 6 | 119 | 11810.344828 |
| 0.14 | 357 | 1432 | 7 | 118 | 11661.442006 |
| 0.15 | 389 | 1400 | 7 | 118 | 11410.658307 |
| 0.16 | 432 | 1357 | 9 | 116 | 11199.059561 |
| 0.17 | 465 | 1324 | 10 | 115 | 11003.134796 |
| 0.18 | 488 | 1301 | 11 | 114 | 10885.579937 |
| 0.19 | 519 | 1270 | 15 | 110 | 10893.416928 |
| 0.20 | 551 | 1238 | 16 | 109 | 10705.329154 |
| 0.21 | 588 | 1201 | 18 | 107 | 10540.752351 |
| 0.22 | 619 | 1170 | 20 | 105 | 10423.197492 |
| 0.23 | 645 | 1144 | 22 | 103 | 10344.827586 |
| 0.24 | 672 | 1117 | 23 | 102 | 10195.924765 |
| 0.25 | 692 | 1097 | 24 | 101 | 10101.880878 |
| 0.26 | 717 | 1072 | 24 | 101 | 9905.956113 |
| 0.27 | 747 | 1042 | 24 | 101 | 9670.846395 |
| 0.28 | 771 | 1018 | 24 | 101 | 9482.758621 |
| 0.29 | 799 | 990 | 24 | 101 | 9263.322884 |
| 0.30 | 819 | 970 | 26 | 99 | 9231.974922 |
| 0.31 | 845 | 944 | 26 | 99 | 9028.213166 |
| 0.32 | 874 | 915 | 26 | 99 | 8800.940439 |
| 0.33 | 903 | 886 | 27 | 98 | 8636.363636 |
| 0.34 | 931 | 858 | 27 | 98 | 8416.927900 |
| 0.35 | 964 | 825 | 28 | 97 | 8221.003135 |
| 0.36 | 990 | 799 | 28 | 97 | 8017.241379 |
| 0.37 | 1024 | 765 | 29 | 96 | 7813.479624 |
| 0.38 | 1042 | 747 | 31 | 94 | 7797.805643 |
| 0.39 | 1065 | 724 | 34 | 91 | 7805.642633 |
| 0.40 | 1097 | 692 | 34 | 91 | 7554.858934 |
| 0.41 | 1119 | 670 | 38 | 87 | 7633.228840 |
| 0.42 | 1144 | 645 | 40 | 85 | 7562.695925 |
| 0.43 | 1171 | 618 | 42 | 83 | 7476.489028 |
| 0.44 | 1198 | 591 | 44 | 81 | 7390.282132 |
| 0.45 | 1219 | 570 | 46 | 79 | 7351.097179 |
| 0.46 | 1243 | 546 | 47 | 78 | 7225.705329 |
| 0.47 | 1269 | 520 | 48 | 77 | 7084.639498 |
| 0.48 | 1290 | 499 | 49 | 76 | 6982.758621 |
| 0.49 | 1309 | 480 | 50 | 75 | 6896.551724 |
| 0.50 | 1327 | 462 | 52 | 73 | 6880.877743 |
| 0.51 | 1349 | 440 | 53 | 72 | 6771.159875 |
| 0.52 | 1368 | 421 | 54 | 71 | 6684.952978 |
| 0.53 | 1384 | 405 | 55 | 70 | 6622.257053 |
| 0.54 | 1414 | 375 | 57 | 68 | 6512.539185 |
| 0.55 | 1443 | 346 | 58 | 67 | 6347.962382 |
| 0.56 | 1467 | 322 | 60 | 65 | 6285.266458 |
| 0.57 | 1481 | 308 | 61 | 64 | 6238.244514 |
| 0.58 | 1491 | 298 | 63 | 62 | 6285.266458 |
| 0.59 | 1508 | 281 | 63 | 62 | 6152.037618 |
| 0.60 | 1524 | 265 | 64 | 61 | 6089.341693 |
| 0.61 | 1541 | 248 | 67 | 58 | 6144.200627 |
| 0.62 | 1555 | 234 | 69 | 56 | 6159.874608 |
| 0.63 | 1571 | 218 | 70 | 55 | 6097.178683 |
| 0.64 | 1585 | 204 | 70 | 55 | 5987.460815 |
| 0.65 | 1597 | 192 | 73 | 52 | 6081.504702 |
| 0.66 | 1611 | 178 | 75 | 50 | 6097.178683 |
| 0.67 | 1624 | 165 | 77 | 48 | 6120.689655 |
| 0.68 | 1635 | 154 | 78 | 47 | 6097.178683 |
| 0.69 | 1649 | 140 | 80 | 45 | 6112.852665 |
| 0.70 | 1659 | 130 | 83 | 42 | 6222.570533 |
| 0.71 | 1675 | 114 | 83 | 42 | 6097.178683 |
| 0.72 | 1684 | 105 | 84 | 41 | 6089.341693 |
| 0.73 | 1697 | 92 | 84 | 41 | 5987.460815 |
| 0.74 | 1704 | 85 | 87 | 38 | 6120.689655 |
| 0.75 | 1709 | 80 | 90 | 35 | 6269.592476 |
| 0.76 | 1713 | 76 | 92 | 33 | 6363.636364 |
| 0.77 | 1722 | 67 | 95 | 30 | 6481.191223 |
| 0.78 | 1728 | 61 | 99 | 26 | 6684.952978 |
| 0.79 | 1733 | 56 | 100 | 25 | 6708.463950 |
| 0.80 | 1735 | 54 | 102 | 23 | 6818.181818 |
| 0.81 | 1743 | 46 | 105 | 20 | 6943.573668 |
| 0.82 | 1747 | 42 | 105 | 20 | 6912.225705 |
| 0.83 | 1750 | 39 | 105 | 20 | 6888.714734 |
| 0.84 | 1757 | 32 | 105 | 20 | 6833.855799 |
| 0.85 | 1759 | 30 | 106 | 19 | 6880.877743 |
| 0.86 | 1764 | 25 | 110 | 15 | 7092.476489 |
| 0.87 | 1768 | 21 | 111 | 14 | 7123.824451 |
| 0.88 | 1773 | 16 | 115 | 10 | 7335.423197 |
| 0.89 | 1775 | 14 | 117 | 8 | 7445.141066 |
| 0.90 | 1777 | 12 | 121 | 4 | 7680.250784 |
| 0.91 | 1781 | 8 | 123 | 2 | 7774.294671 |
| 0.92 | 1784 | 5 | 124 | 1 | 7813.479624 |
| 0.93 | 1786 | 3 | 124 | 1 | 7797.805643 |
| 0.94 | 1788 | 1 | 124 | 1 | 7782.131661 |
| 0.95 | 1789 | 0 | 124 | 1 | 7774.294671 |

## Held-out comparison

PR-AUC is scikit-learn average precision. Precision and recall use each model's fixed cost-selected threshold.

| Model | Threshold | PR-AUC | Recall | Precision | Cost (INR per 1,000 orders) |
| --- | --- | --- | --- | --- | --- |
| Stage 2 Weighted XGBoost | 0.62 | 0.253664 | 0.458599 | 0.188482 | 6208.19 |
| PyTorch MLP | 0.64 | 0.204874 | 0.458599 | 0.191489 | 6170.57 |

## Serving recommendation

Keep serving **Stage 2 Weighted XGBoost**. Its test PR-AUC was 0.254 versus 0.205 for the MLP, and it already supports verified SHAP explanations for individual orders. The MLP matched recall and lowered modeled cost by INR 37.63 per 1,000 orders. That small saving on one synthetic test split is limited evidence for switching. Keep the MLP as a challenger.

## Reproduction

| Environment | Repository-root command |
| --- | --- |
| Windows PowerShell | `$env:PYTHONPATH = "."` then `.\.venv\Scripts\python.exe -W error scripts/partB_neural.py` |
| Activated environment | `PYTHONPATH=. python scripts/partB_neural.py` |

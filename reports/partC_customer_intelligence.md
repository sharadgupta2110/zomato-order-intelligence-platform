# Part C customer intelligence

## Customer segmentation

K-Means uses the four standardized behavioral features, 10 initializations, and seed 42. Dunn divides the shortest Euclidean distance between clusters by the longest distance within a cluster.

| K | WCSS | Dunn |
| --- | --- | --- |
| 2 | 3587.042519 | 0.174048 |
| 3 | 900.642647 | 0.334182 |
| 4 | 811.790502 | 0.010842 |
| 5 | 741.751326 | 0.013770 |
| 6 | 702.148664 | 0.028165 |
| 7 | 667.213076 | 0.028165 |

Choose **K=3**. WCSS fell by 74.9% from K=2 to K=3 and by 9.9% from K=3 to K=4, showing an elbow at three. K=3 also gives the highest Dunn index (0.334182), indicating the best separation relative to spread among these fits.

| Segment | Customers | Monthly orders | Mean basket (INR) | Promo share | Late-night share | Action |
| --- | --- | --- | --- | --- | --- | --- |
| Late-night premium diners | 338 | 5.08 | 647.27 | 15.01% | 40.16% | Feature premium restaurants that deliver late. |
| Occasional value diners | 842 | 3.06 | 280.62 | 10.08% | 5.45% | Send a reorder reminder with affordable nearby options. |
| Frequent deal seekers | 620 | 9.01 | 421.31 | 45.08% | 9.74% | Offer a repeat-order reward after a set number of purchases. |

### PCA

| Component | Explained variance ratio | Cumulative ratio |
| --- | --- | --- |
| 1 | 0.534105293 | 0.534105293 |
| 2 | 0.404573496 | 0.938678789 |
| 3 | 0.033699143 | 0.972377932 |
| 4 | 0.027622068 | 1.000000000 |

The ratios sum to 1.000000000. **3 components** retain at least 95% of variance.

| Segment | PC1 centroid | PC2 centroid |
| --- | --- | --- |
| Late-night premium diners | 1.433960 | 2.230463 |
| Occasional value diners | -1.510578 | 0.039807 |
| Frequent deal seekers | 1.269723 | -1.270023 |

The two-component view drops some variance and can obscure differences between customers. PCA captures linear directions of variation, so component scores may mix behaviors that have distinct business meanings.

## Abnormal basket detection

The combined cleaned data contain 11,960 orders. Missing numeric detector inputs use medians from this combined dataset. The Z-score rule uses population standard deviation and flags absolute scores above 3. IQR uses the 1.5-IQR fences. Isolation Forest uses item count, basket value, distance, prep time, and rider load. The anomaly IDs are used only to score the flags.

| Method | Flagged | True positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Z-score | 120 | 120 | 1.000000 | 1.000000 | 1.000000 |
| IQR | 156 | 120 | 0.769231 | 1.000000 | 0.869565 |
| Isolation Forest (0.01) | 120 | 117 | 0.975000 | 0.975000 | 0.975000 |

### Isolation Forest contamination sensitivity

| Contamination | Flagged | True positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| 0.005 | 60 | 60 | 1.000000 | 0.500000 | 0.666667 |
| 0.01 | 120 | 117 | 0.975000 | 0.975000 | 0.975000 |
| 0.02 | 240 | 120 | 0.500000 | 1.000000 | 0.666667 |

I would deploy the Z-score rule for this synthetic basket check. It found 120 of 120 injected baskets with 0 false positives, compared with 117 true positives from Isolation Forest at 0.01. Part A basket-value skewness was 10.58, so strong right skew is present. Many extreme values can raise the mean and standard deviation enough to hide moderate anomalies. That masking did not prevent detection of these injected baskets. Their large values make this result specific to the synthetic data.

## Item-based restaurant recommendations

19,694 ratings cover 2,996 users and 80 restaurants. Matrix sparsity is **91.783211%**. The random seed-42 split uses 15,755 training and 3,939 held-out ratings. Panel user IDs are separate from customer IDs.

For evaluation, user means and item similarities are fitted on training ratings. Item-item cosine similarities use mean-centered ratings and zeros for missing entries. Each prediction adds the similarity-weighted centered ratings of up to ten positively similar rated neighbors to the user mean, dividing by the sum of absolute similarities. Similarity ties favor smaller restaurant IDs. The user mean is the fallback without eligible neighbors. Unseen users get the global training mean.

| Predictor | Test RMSE (rating points) |
| --- | --- |
| Global training mean | 1.175105 |
| Item-based | 1.005450 |

The item-based RMSE is lower. With 91.8% of cells empty, the global average ignores the few ratings each user did provide. The item-based predictor uses that evidence where positive neighbors overlap.

### Example recommendations

The examples refit on all ratings and exclude every already rated restaurant. Ranking uses predictions rounded to six decimals, with restaurant ID breaking ties in ascending order.

| User | Rank | Restaurant | Predicted rating |
| --- | --- | --- | --- |
| 1 | 1 | 71 | 2.469076 |
| 1 | 2 | 58 | 2.343936 |
| 1 | 3 | 56 | 2.288605 |
| 1 | 4 | 46 | 2.282392 |
| 1 | 5 | 6 | 2.278685 |
| 2 | 1 | 42 | 4.781524 |
| 2 | 2 | 68 | 4.723649 |
| 2 | 3 | 10 | 4.698831 |
| 2 | 4 | 8 | 4.680101 |
| 2 | 5 | 59 | 4.644614 |
| 3 | 1 | 1 | 4.000000 |
| 3 | 2 | 11 | 4.000000 |
| 3 | 3 | 12 | 4.000000 |
| 3 | 4 | 13 | 4.000000 |
| 3 | 5 | 14 | 4.000000 |

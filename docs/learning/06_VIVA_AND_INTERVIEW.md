# Viva and interview practice

[Guide](01_PROJECT_GUIDE.md) · [Handbook](02_TECHNICAL_HANDBOOK.md) · [Code](03_CODE_WALKTHROUGH.md) · [Diagrams](04_ARCHITECTURE.md) · [Manual](05_USER_GUIDE.md) · **Viva**

**On this page** · [Business purpose](#business-purpose) · [Generating data](#generating-data) · [Python data structures](#python-data-structures) · [Cleaning orders](#cleaning-orders) · [Statistical evidence](#statistical-evidence) · [Feature engineering](#feature-engineering) · [Validation discipline](#validation-discipline) · [Regression](#regression) · [Regularisation](#regularisation) · [Tree experiments](#tree-experiments) · [Imbalanced classification](#imbalanced-classification) · [XGBoost and candidates](#xgboost-and-candidates) · [Business costs](#business-costs) · [Explaining risk](#explaining-risk) · [Neural challenger](#neural-challenger) · [Customer clusters](#customer-clusters) · [PCA interpretation](#pca-interpretation) · [Anomaly evaluation](#anomaly-evaluation) · [Restaurant recommendation](#restaurant-recommendation) · [Ticket language models](#ticket-language-models) · [Embeddings and storage](#embeddings-and-storage) · [Hybrid ranking](#hybrid-ranking) · [Retrieval evaluation](#retrieval-evaluation) · [Answer generation and guardrails](#answer-generation-and-guardrails) · [Safety evaluation](#safety-evaluation) · [FastAPI lifecycle](#fastapi-lifecycle) · [Docker packaging](#docker-packaging) · [Release controls](#release-controls) · [Monitoring and drift](#monitoring-and-drift) · [Responsible operation](#responsible-operation) · [Git and reproducibility](#git-and-reproducibility) · [Practical exercises](#practical-exercises) · [Presentation](#presentation) · [Slide outline](#slide-outline) · [Resume and quick revision](#resume-and-quick-revision) · [Challenging evaluator questions](#challenging-evaluator-questions)

Use the topic links to choose a round. Answer aloud before reading the technical answer, then use the follow-up to check understanding. Each group progresses from beginner to advanced. The [exercises](#practical-exercises) have expandable solutions. For proposed changes, distinguish the recommendation from measured results.

## Business purpose

### Q1 · Beginner

**What does a customer get at checkout?** An estimated wait.

**Technical answer** · The ETA pipeline predicts minutes from nine order fields plus merchant information. [reports/partE_serving_and_responsible_ai.md](../../reports/partE_serving_and_responsible_ai.md)

**Follow-up** · Why avoid a promised deadline?

### Q2 · Beginner

**Who might use cancellation risk?** A team deciding where to offer help.

**Technical answer** · A score reaching .62 raises a flag for possible follow-up. [reports/partE_serving_and_responsible_ai.md](../../reports/partE_serving_and_responsible_ai.md)

**Follow-up** · What happens at equality?

### Q3 · Intermediate

**Can this system cancel orders?** No.

**Technical answer** · The endpoint returns a decision signal without a cancellation transaction. [reports/partE_serving_and_responsible_ai.md](../../reports/partE_serving_and_responsible_ai.md)

**Follow-up** · Which human action is proposed?

### Q4 · Intermediate

**Why separate policies from prediction?** They answer different questions.

**Technical answer** · Support retrieves text while tabular models estimate outcomes. [reports/partE_serving_and_responsible_ai.md](../../reports/partE_serving_and_responsible_ai.md)

**Follow-up** · How would a policy change propagate?

### Q5 · Advanced

**Can we claim business savings?** Only simulated costs are known.

**Technical answer** · A causal estimate needs intervention outcomes and a comparison group. [reports/partE_serving_and_responsible_ai.md](../../reports/partE_serving_and_responsible_ai.md)

**Follow-up** · What would a pilot measure?

## Generating data

### Q6 · Beginner

**Whose orders are these?** Synthetic customers' orders.

**Technical answer** · A seeded generator creates fictional people, merchants and outcomes. [data/generate_data.py](../../data/generate_data.py)

**Follow-up** · Why use synthetic examples?

### Q7 · Beginner

**Why seed 2026?** Preserve the supplied experiment.

**Technical answer** · The generator uses a reproducible random stream distinct from analysis seed 42. [data/generate_data.py](../../data/generate_data.py)

**Follow-up** · Would replacing one draw matter?

### Q8 · Intermediate

**What is a Bernoulli target here?** One cancellation draw per order.

**Technical answer** · The binomial call uses one trial with a logistic probability. [data/generate_data.py](../../data/generate_data.py)

**Follow-up** · Why can similar orders differ?

### Q9 · Intermediate

**Why keep injected anomaly IDs?** They supply known answers.

**Technical answer** · Truth IDs measure detector precision and recall after scoring. [data/generate_data.py](../../data/generate_data.py)

**Follow-up** · Would they be safe predictors?

### Q10 · Advanced

**Can the test set establish external validity?** No.

**Technical answer** · Train and test share a synthetic mechanism and limited geography. [data/generate_data.py](../../data/generate_data.py)

**Follow-up** · Which outside dataset would help?

## Python data structures

### Q11 · Beginner

**What holds orders in Python?** A labelled table.

**Technical answer** · Pandas columns represent variables and rows represent observations. [src/parta_analysis.py](../../src/parta_analysis.py)

**Follow-up** · How do you inspect types?

### Q12 · Beginner

**What does a Boolean mask do?** Selects matching rows.

**Technical answer** · Vector comparisons produce one truth value per matching position. [src/parta_analysis.py](../../src/parta_analysis.py)

**Follow-up** · What happens with missing entries?

### Q13 · Intermediate

**Why create an extra array axis?** Compare each row against several labels.

**Technical answer** · Broadcasting aligns a column vector with a list of group names. [src/parta_analysis.py](../../src/parta_analysis.py)

**Follow-up** · Which dimension counts orders?

### Q14 · Intermediate

**Why use group counts?** Rates require denominators.

**Technical answer** · Summing matching indicators by column yields group sizes. [src/parta_analysis.py](../../src/parta_analysis.py)

**Follow-up** · How can a tiny group mislead?

### Q15 · Advanced

**What risk comes with array conversion?** Row labels disappear.

**Technical answer** · NumPy arithmetic relies on positional alignment after leaving pandas. [src/parta_analysis.py](../../src/parta_analysis.py)

**Follow-up** · How would you detect a shuffle?

## Cleaning orders

### Q16 · Beginner

**Which records leave first?** Exact duplicates.

**Technical answer** · Keeping the first copy removes 400 redundant rows. [src/cleaning.py](../../src/cleaning.py)

**Follow-up** · Why before splitting?

### Q17 · Beginner

**How are city aliases handled?** Standardise spelling and case.

**Technical answer** · Trim strings and map Bangalore to Bengaluru after title casing. [src/cleaning.py](../../src/cleaning.py)

**Follow-up** · Why check the resulting set?

### Q18 · Intermediate

**How is currency made numeric?** Remove formatting.

**Technical answer** · Strip INR and commas before numeric conversion. [src/cleaning.py](../../src/cleaning.py)

**Follow-up** · How should unexpected tokens surface?

### Q19 · Intermediate

**Are extreme baskets deleted?** No.

**Technical answer** · Training quartiles set fences for flags on both splits. [src/cleaning.py](../../src/cleaning.py)

**Follow-up** · Why retain genuine extremes?

### Q20 · Advanced

**Why avoid filling from all orders?** Future rows would affect preparation.

**Technical answer** · Learn fill values on training observations and reuse them for comparisons. [src/cleaning.py](../../src/cleaning.py)

**Follow-up** · How does CV refine this?

## Statistical evidence

### Q21 · Beginner

**What does the mean interval estimate?** Average delivery time.

**Technical answer** · The reported interval is 53.6249 to 54.2083 minutes. [reports/partA_data_audit.md](../../reports/partA_data_audit.md)

**Follow-up** · Does it cover individual orders?

### Q22 · Beginner

**Why inspect normality?** To guide test choice.

**Technical answer** · Small Shapiro p-values challenged the normal assumption in both weather samples. [reports/partA_data_audit.md](../../reports/partA_data_audit.md)

**Follow-up** · How does sample size matter?

### Q23 · Intermediate

**What did the weather comparison show?** Evidence of a difference.

**Technical answer** · Mann–Whitney U was 5216525 with p about 3.27e-65. [reports/partA_data_audit.md](../../reports/partA_data_audit.md)

**Follow-up** · Does that quantify the delay?

### Q24 · Intermediate

**Are all cities identical?** The evidence cannot establish that.

**Technical answer** · Kruskal–Wallis p .558898 fails to reject the null. [reports/partA_data_audit.md](../../reports/partA_data_audit.md)

**Follow-up** · How could equivalence be tested?

### Q25 · Advanced

**Does payment cause cancellations?** An association alone cannot show that.

**Technical answer** · Chi-square 182.224912 with three degrees of freedom supports dependence. [reports/partA_data_audit.md](../../reports/partA_data_audit.md)

**Follow-up** · What could confound it?

## Feature engineering

### Q26 · Beginner

**Why keep the restaurant key?** To look up merchant details.

**Technical answer** · A left join enriches the row before the model columns are selected. [src/features.py](../../src/features.py)

**Follow-up** · Why avoid treating IDs as distances?

### Q27 · Beginner

**What is peak hour?** An evening indicator.

**Technical answer** · Hours 19 through 21 inclusive receive one. [src/features.py](../../src/features.py)

**Follow-up** · What happens at 22?

### Q28 · Intermediate

**Why two circular features?** Midnight wraps around.

**Technical answer** · Sine and cosine use the angle two pi times hour divided by 24. [src/features.py](../../src/features.py)

**Follow-up** · Why is sine alone ambiguous?

### Q29 · Intermediate

**How is rain combined with distance?** Keep distance only during wet weather.

**Technical answer** · Rain and heavy rain map to one, clear to zero and unknown stays missing. [src/features.py](../../src/features.py)

**Follow-up** · Which step handles missingness?

### Q30 · Advanced

**What happens to an unseen frequency?** It becomes zero.

**Technical answer** · The saved dictionary lookup uses fillna while merchant attributes may still be missing. [src/features.py](../../src/features.py)

**Follow-up** · How would you monitor unknown keys?

## Validation discipline

### Q31 · Beginner

**What stays unseen during selection?** The test split.

**Technical answer** · 2392 orders are reserved for final evaluation. [scripts/partB_eta.py](../../scripts/partB_eta.py)

**Follow-up** · When is it safe to inspect errors?

### Q32 · Beginner

**What is the smaller validation split for?** Development comparisons.

**Technical answer** · 7654 fit rows and 1914 validation rows come from training. [scripts/partB_eta.py](../../scripts/partB_eta.py)

**Follow-up** · How many rows are left out of training permanently?

### Q33 · Intermediate

**What does five-fold validation repeat?** Fit on four portions and score the fifth.

**Technical answer** · Rotating the validation portion produces five estimates on training data. [scripts/partB_eta.py](../../scripts/partB_eta.py)

**Follow-up** · Why average across folds?

### Q34 · Intermediate

**Why refit after selection?** Learn from all available training orders.

**Technical answer** · Freeze settings before fitting the chosen pipeline on 9568 rows. [scripts/partB_eta.py](../../scripts/partB_eta.py)

**Follow-up** · What can still vary?

### Q35 · Advanced

**Would a random split test seasonality?** Poorly.

**Technical answer** · A forward time split would expose changing delivery conditions more directly. [scripts/partB_eta.py](../../scripts/partB_eta.py)

**Follow-up** · How would you order folds?

## Regression

### Q36 · Beginner

**What does MAE tell a dispatcher?** Typical absolute error in minutes as a mean.

**Technical answer** · The test average absolute residual is 4.652503. [reports/partB_eta_model.md](../../reports/partB_eta_model.md)

**Follow-up** · Does it show error direction?

### Q37 · Beginner

**Why quote RMSE too?** Large misses receive more weight.

**Technical answer** · Squaring residuals before averaging yields 6.110596 minutes after the root. [reports/partB_eta_model.md](../../reports/partB_eta_model.md)

**Follow-up** · What kind of error raises it sharply?

### Q38 · Intermediate

**Why use a training mean baseline?** It is an available constant forecast.

**Technical answer** · It gives 14.749624 test RMSE without using test labels to fit. [reports/partB_eta_model.md](../../reports/partB_eta_model.md)

**Follow-up** · Why avoid the test mean?

### Q39 · Intermediate

**What is R squared here?** A comparison with outcome variation.

**Technical answer** · .828352 measures the reduction in squared error relative to the evaluation mean. [reports/partB_eta_model.md](../../reports/partB_eta_model.md)

**Follow-up** · Can it be negative?

### Q40 · Advanced

**Does a lower overall RMSE protect every city?** No.

**Technical answer** · Aggregate squared errors weight large groups more heavily. [reports/partB_eta_model.md](../../reports/partB_eta_model.md)

**Follow-up** · Which segment table would you show?

## Regularisation

### Q41 · Beginner

**Which linear method was retained?** Lasso.

**Technical answer** · A penalty on absolute coefficient size supports sparse solutions. [src/eta.py](../../src/eta.py)

**Follow-up** · Which setting controls it?

### Q42 · Beginner

**Why scale numeric features?** Put penalties on comparable scales.

**Technical answer** · StandardScaler uses fitted means and scales after imputation. [src/eta.py](../../src/eta.py)

**Follow-up** · What if units change?

### Q43 · Intermediate

**How does Ridge differ?** It shrinks smoothly.

**Technical answer** · Squared coefficients penalise large weights without Lasso's usual exact zeros. [src/eta.py](../../src/eta.py)

**Follow-up** · Which handles correlated variables better?

### Q44 · Intermediate

**What does Elastic Net combine?** Two penalty types.

**Technical answer** · Its mixing ratio trades L1 sparsity against L2 shrinkage. [src/eta.py](../../src/eta.py)

**Follow-up** · How is the ratio chosen?

### Q45 · Advanced

**Why drop a level for linear models?** Avoid a redundant indicator.

**Technical answer** · A full set of dummies sums to the intercept column. [src/eta.py](../../src/eta.py)

**Follow-up** · How does this affect interpretation?

## Tree experiments

### Q46 · Beginner

**What does a forest average?** Several tree predictions.

**Technical answer** · Different bootstrap samples and feature choices diversify regression trees. [src/eta_trees.py](../../src/eta_trees.py)

**Follow-up** · Why does correlation matter?

### Q47 · Beginner

**What is out-of-bag evidence?** Results on rows a tree missed during fitting.

**Technical answer** · Aggregate predictions from trees whose bootstrap samples excluded each row. [src/eta_trees.py](../../src/eta_trees.py)

**Follow-up** · Why still use validation?

### Q48 · Intermediate

**How do searches differ?** Grid enumerates and random search samples.

**Technical answer** · Eight forest settings and twenty sampled boosting settings enter the log. [src/eta_trees.py](../../src/eta_trees.py)

**Follow-up** · How do seeds help?

### Q49 · Intermediate

**What does best iteration 206 mean?** It is zero based.

**Technical answer** · The diagnostic identified round 207 as best on validation. [src/eta_trees.py](../../src/eta_trees.py)

**Follow-up** · Was it promoted to production?

### Q50 · Advanced

**Why exclude the early stopping trial?** It used a different comparison protocol.

**Technical answer** · Validation-directed stopping differs from the common CV ranking. [src/eta_trees.py](../../src/eta_trees.py)

**Follow-up** · How could you compare it fairly?

## Imbalanced classification

### Q51 · Beginner

**What is the positive outcome?** Cancellation.

**Technical answer** · 157 of 2392 test orders have label one. [reports/partB_cancel_risk.md](../../reports/partB_cancel_risk.md)

**Follow-up** · How common is it?

### Q52 · Beginner

**Why distrust 93 percent accuracy?** Always predicting zero gets that much.

**Technical answer** · 2235 negatives divided by 2392 is .934365 with zero positive recall. [reports/partB_cancel_risk.md](../../reports/partB_cancel_risk.md)

**Follow-up** · What metric emphasises positives?

### Q53 · Intermediate

**How do precision and recall differ?** Reliability of flags versus coverage of cancellations.

**Technical answer** · At .62 precision uses 72 of 382 and recall uses 72 of 157. [reports/partB_cancel_risk.md](../../reports/partB_cancel_risk.md)

**Follow-up** · Which affects customer interruptions?

### Q54 · Intermediate

**Why report AP alongside ROC area?** Rare positives need direct attention.

**Technical answer** · AP .253664 summarises precision over recall increments while ROC area .752955 compares ranks. [reports/partB_cancel_risk.md](../../reports/partB_cancel_risk.md)

**Follow-up** · What is the AP reference?

### Q55 · Advanced

**Why reject the leaked model?** It knows later events.

**Technical answer** · An apparent .997729 ranking result depends on unavailable information. [reports/partB_cancel_risk.md](../../reports/partB_cancel_risk.md)

**Follow-up** · How do you enforce a feature cutoff?

## XGBoost and candidates

### Q56 · Beginner

**Which classifier won?** Weighted XGBoost.

**Technical answer** · Its mean training CV AP was .213858. [src/cancel.py](../../src/cancel.py)

**Follow-up** · What was its nearest competition?

### Q57 · Beginner

**What sets positive weight?** Class imbalance.

**Technical answer** · The negative count divided by the positive count sets scale_pos_weight. [src/cancel.py](../../src/cancel.py)

**Follow-up** · Will probabilities be calibrated?

### Q58 · Intermediate

**How large is this ensemble?** 150 boosting rounds.

**Technical answer** · Depth 3, learning rate .05 and minimum child weight 5 constrain learning. [src/cancel.py](../../src/cancel.py)

**Follow-up** · What does depth restrict?

### Q59 · Intermediate

**Why put SMOTE inside a pipeline?** Keep synthetic rows in training.

**Technical answer** · Fit-time sampling prevents validation examples participating in interpolation. [src/cancel.py](../../src/cancel.py)

**Follow-up** · Why can dummy interpolation be awkward?

### Q60 · Advanced

**How convincing is the ranking lead?** Small enough to warrant caution.

**Technical answer** · The AP gap .213858 minus .206583 is only .007275. [src/cancel.py](../../src/cancel.py)

**Follow-up** · How would repeated CV help?

## Business costs

### Q61 · Beginner

**Why not use .50 automatically?** The two mistakes cost different amounts.

**Technical answer** · An assumed miss costs INR 120 versus INR 15 for an unnecessary flag. [src/cancel_evaluation.py](../../src/cancel_evaluation.py)

**Follow-up** · What costs are omitted?

### Q62 · Beginner

**Where do tuning scores come from?** Held-out portions of training.

**Technical answer** · cross_val_predict supplies one out-of-fold positive score per training row. [src/cancel_evaluation.py](../../src/cancel_evaluation.py)

**Follow-up** · Why avoid in-sample scores?

### Q63 · Intermediate

**How many thresholds compete?** 91.

**Technical answer** · Five through 95 inclusive are divided by 100. [src/cancel_evaluation.py](../../src/cancel_evaluation.py)

**Follow-up** · What does the grid omit?

### Q64 · Intermediate

**Which tie wins?** The lower threshold.

**Technical answer** · Ascending sweep order and idxmin select the first minimum. [src/cancel_evaluation.py](../../src/cancel_evaluation.py)

**Follow-up** · What would change with a capacity limit?

### Q65 · Advanced

**Does .62 minimise test cost by design?** No.

**Technical answer** · .62 minimised OOF cost and was fixed before test comparison. [src/cancel_evaluation.py](../../src/cancel_evaluation.py)

**Follow-up** · How would retuning on test bias evidence?

## Explaining risk

### Q66 · Beginner

**What is a SHAP value?** One feature's contribution to a prediction.

**Technical answer** · TreeExplainer returns attributions on the raw output scale. [src/cancel_explanations.py](../../src/cancel_explanations.py)

**Follow-up** · What is the base value?

### Q67 · Beginner

**How are global features ranked?** By average contribution size.

**Technical answer** · Take absolute values before averaging over rows and selecting five. [src/cancel_explanations.py](../../src/cancel_explanations.py)

**Follow-up** · Why remove signs?

### Q68 · Intermediate

**How are cases selected?** Inspect two extremes and a middle case.

**Technical answer** · Sort scores with order ID resolving ties and use the upper middle observation. [src/cancel_explanations.py](../../src/cancel_explanations.py)

**Follow-up** · Why choose an observed row?

### Q69 · Intermediate

**How can additivity be checked?** Add the pieces back.

**Technical answer** · The base margin plus feature contributions should reconstruct the model margin within tolerance. [src/cancel_explanations.py](../../src/cancel_explanations.py)

**Follow-up** · Why compare margins?

### Q70 · Advanced

**Does a positive attribution prove causality?** No.

**Technical answer** · Contributions describe a fitted function with correlated and encoded inputs. [src/cancel_explanations.py](../../src/cancel_explanations.py)

**Follow-up** · What would causal evidence require?

## Neural challenger

### Q71 · Beginner

**What goes into the MLP?** 34 transformed features.

**Technical answer** · Two hidden layers reduce the representation from 64 to 32 units before a scalar output. [src/cancel_mlp.py](../../src/cancel_mlp.py)

**Follow-up** · Where do the raw fields go?

### Q72 · Beginner

**Why return logits?** Keep the loss stable.

**Technical answer** · BCEWithLogitsLoss combines sigmoid and weighted cross entropy. [src/cancel_mlp.py](../../src/cancel_mlp.py)

**Follow-up** · When do you apply sigmoid explicitly?

### Q73 · Intermediate

**What does backward do?** Computes gradients.

**Technical answer** · Autograd propagates loss derivatives to parameters before Adam updates them. [src/cancel_mlp.py](../../src/cancel_mlp.py)

**Follow-up** · Why clear gradients?

### Q74 · Intermediate

**Why switch to evaluation mode?** Freeze batch-dependent behaviour.

**Technical answer** · Batch normalisation uses running estimates for validation. [src/cancel_mlp.py](../../src/cancel_mlp.py)

**Follow-up** · Does disabling gradients alone do this?

### Q75 · Advanced

**Why restore epoch 13?** It had the best validation AP.

**Technical answer** · Eight stale epochs ended training at 21 and the best state was retained. [src/cancel_mlp.py](../../src/cancel_mlp.py)

**Follow-up** · Why compare AP instead of loss?

## Customer clusters

### Q76 · Beginner

**Which profiles are clustered?** 1800 customer profiles.

**Technical answer** · Monthly orders, average basket, promo share and late-night share describe behaviour. [src/customer_intelligence.py](../../src/customer_intelligence.py)

**Follow-up** · Why omit customer ID?

### Q77 · Beginner

**Why standardise first?** Avoid letting currency dominate.

**Technical answer** · K-means minimises squared Euclidean distances on scaled features. [src/customer_intelligence.py](../../src/customer_intelligence.py)

**Follow-up** · What happens to extreme rows?

### Q78 · Intermediate

**Which cluster counts were tried?** Two through seven.

**Technical answer** · The comparison uses within-cluster dispersion and Dunn separation. [src/customer_intelligence.py](../../src/customer_intelligence.py)

**Follow-up** · Why does dispersion decrease?

### Q79 · Intermediate

**How is Dunn defined?** Closest separation divided by widest diameter.

**Technical answer** · A Boolean pair mask separates between-cluster and within-cluster distances. [src/customer_intelligence.py](../../src/customer_intelligence.py)

**Follow-up** · Why is memory quadratic?

### Q80 · Advanced

**Are the groups permanent customer types?** No.

**Technical answer** · Three clusters summarise this scaled sample and labels can permute. [src/customer_intelligence.py](../../src/customer_intelligence.py)

**Follow-up** · How would you assess stability?

## PCA interpretation

### Q81 · Beginner

**What does PCA simplify?** A four-dimensional view.

**Technical answer** · Linear components give coordinates for summarising centres. [reports/partC_customer_intelligence.md](../../reports/partC_customer_intelligence.md)

**Follow-up** · How many are shown together?

### Q82 · Beginner

**How much does PC1 explain?** About 53.41 percent.

**Technical answer** · The first variance ratio is .534105293. [reports/partC_customer_intelligence.md](../../reports/partC_customer_intelligence.md)

**Follow-up** · What variation remains?

### Q83 · Intermediate

**Does PCA assign segments?** No.

**Technical answer** · The cluster fit uses all four scaled behaviours before centre projection. [reports/partC_customer_intelligence.md](../../reports/partC_customer_intelligence.md)

**Follow-up** · How would fitting in 2D differ?

### Q84 · Intermediate

**Why can two visible centres look close?** Projection loses information.

**Technical answer** · The final two components contain about 6.13 percent of variance. [reports/partC_customer_intelligence.md](../../reports/partC_customer_intelligence.md)

**Follow-up** · Can low variance matter?

### Q85 · Advanced

**Would reversed axis signs invalidate a run?** No.

**Technical answer** · Negating a component and all its scores preserves explained variance and distances. [reports/partC_customer_intelligence.md](../../reports/partC_customer_intelligence.md)

**Follow-up** · How would you align plots?

## Anomaly evaluation

### Q86 · Beginner

**What counts as truth?** Injected abnormal order IDs.

**Technical answer** · Compare detector sets with 120 known anomalies. [src/customer_intelligence.py](../../src/customer_intelligence.py)

**Follow-up** · Why isolate truth from fitting?

### Q87 · Beginner

**What does Z flag?** Extreme order values.

**Technical answer** · The absolute population-standardised basket score must exceed three. [src/customer_intelligence.py](../../src/customer_intelligence.py)

**Follow-up** · Is equality included?

### Q88 · Intermediate

**How does isolation differ?** It considers multiple attributes.

**Technical answer** · Five median-filled columns feed a random partition model at several contamination levels. [src/customer_intelligence.py](../../src/customer_intelligence.py)

**Follow-up** · Which fields are unavailable at checkout?

### Q89 · Intermediate

**Why combine train and test here?** This is descriptive anomaly analysis.

**Technical answer** · Rules fit on the combined cleaned population and measure recovery of injected extremes. [src/customer_intelligence.py](../../src/customer_intelligence.py)

**Follow-up** · Can it estimate future precision?

### Q90 · Advanced

**Does perfect Z F1 prove fraud detection?** No.

**Technical answer** · The generator supplies conspicuous extremes and no real fraud investigation outcomes. [src/customer_intelligence.py](../../src/customer_intelligence.py)

**Follow-up** · How would subtle anomalies change it?

## Restaurant recommendation

### Q91 · Beginner

**What is an item?** A restaurant in the rating panel.

**Technical answer** · Panel identifiers belong to a separate synthetic user-item system. [src/customer_intelligence.py](../../src/customer_intelligence.py)

**Follow-up** · Can you join them to order history?

### Q92 · Beginner

**Why centre ratings?** Users have different habits.

**Technical answer** · Subtract each user's observed mean before comparing restaurant vectors. [src/customer_intelligence.py](../../src/customer_intelligence.py)

**Follow-up** · What does a zero deviation mean?

### Q93 · Intermediate

**Which neighbours contribute?** Up to ten positively similar rated items.

**Technical answer** · Filter eligible entries before weighting centred scores. [src/customer_intelligence.py](../../src/customer_intelligence.py)

**Follow-up** · Why exclude negative similarities?

### Q94 · Intermediate

**What if the diner is unknown?** Predict the global mean.

**Technical answer** · A known user with an unknown item instead gets their personal mean. [src/customer_intelligence.py](../../src/customer_intelligence.py)

**Follow-up** · How would you diversify ties?

### Q95 · Advanced

**Does a lower rating RMSE guarantee better top five?** No.

**Technical answer** · 1.005450 versus 1.175105 measures rating error and leaves ranking utility open. [src/customer_intelligence.py](../../src/customer_intelligence.py)

**Follow-up** · Which top-k metric would you collect?

## Ticket language models

### Q96 · Beginner

**What does triage produce?** One category.

**Technical answer** · Qwen2.5-0.5B-Instruct follows a constrained output prompt. [reports/partD_support_assistant.md](../../reports/partD_support_assistant.md)

**Follow-up** · How is invalid JSON counted?

### Q97 · Beginner

**What is few-shot prompting?** Include labelled examples.

**Technical answer** · Six demonstrations are separated from evaluation texts. [reports/partD_support_assistant.md](../../reports/partD_support_assistant.md)

**Follow-up** · Does this change model weights?

### Q98 · Intermediate

**What changed in accuracy?** Fourteen more correct per hundred.

**Technical answer** · Zero-shot scored 80 percent and few-shot 94 percent on the common sample. [reports/partD_support_assistant.md](../../reports/partD_support_assistant.md)

**Follow-up** · How many invalid outputs occurred?

### Q99 · Intermediate

**Why distinguish rows from distinct texts?** Templates repeat.

**Technical answer** · The 600 tickets include 172 distinct texts, reducing language diversity. [reports/partD_support_assistant.md](../../reports/partD_support_assistant.md)

**Follow-up** · How would you split by template?

### Q100 · Advanced

**Why does valid JSON fall short?** A valid category can be wrong.

**Technical answer** · Zero invalid outputs coexisted with six few-shot mistakes. [reports/partD_support_assistant.md](../../reports/partD_support_assistant.md)

**Follow-up** · How would a confusion matrix help?

## Embeddings and storage

### Q101 · Beginner

**What gets indexed?** Policy passages.

**Technical answer** · Eighteen short policies fit as individual prefixed chunks. [app/policy_retrieval.py](../../app/policy_retrieval.py)

**Follow-up** · Why keep the policy ID?

### Q102 · Beginner

**What is a dense embedding?** Text represented by a numeric vector.

**Technical answer** · The default MiniLM encoder emits 384 coordinates per passage. [app/policy_retrieval.py](../../app/policy_retrieval.py)

**Follow-up** · Why enforce width?

### Q103 · Intermediate

**What does Chroma contribute?** Persistent vector search.

**Technical answer** · Queries return cosine distances together with matching IDs. [app/policy_retrieval.py](../../app/policy_retrieval.py)

**Follow-up** · What changes after a corpus edit?

### Q104 · Intermediate

**Why normalise vectors?** Make direction comparable.

**Technical answer** · Unit vectors make cosine equivalent to a dot product. [app/policy_retrieval.py](../../app/policy_retrieval.py)

**Follow-up** · What if a query vector is zero?

### Q105 · Advanced

**Can another 384-wide model reuse this store safely?** Width alone is insufficient.

**Technical answer** · Different encoders can assign incompatible coordinates to the same phrase. [app/policy_retrieval.py](../../app/policy_retrieval.py)

**Follow-up** · Which resources must be rebuilt?

## Hybrid ranking

### Q106 · Beginner

**What does BM25 reward?** Distinctive matching terms.

**Technical answer** · Inverse document frequency favours terms appearing in fewer policies. [app/policy_retrieval.py](../../app/policy_retrieval.py)

**Follow-up** · How does length affect it?

### Q107 · Beginner

**Why repeat a query term only once here?** Query tokens are deduplicated.

**Technical answer** · The loop sorts a set while term frequency still counts occurrences inside documents. [app/policy_retrieval.py](../../app/policy_retrieval.py)

**Follow-up** · What happens to a repeated keyword?

### Q108 · Intermediate

**Why combine lists by rank?** Scores have different scales.

**Technical answer** · RRF contributes one over 60 plus rank in the denominator per list. [app/policy_retrieval.py](../../app/policy_retrieval.py)

**Follow-up** · How are absent candidates treated?

### Q109 · Intermediate

**What is the reranker's input?** Question and passage together.

**Technical answer** · A cross-encoder predicts pair scores for the fused shortlist. [app/policy_retrieval.py](../../app/policy_retrieval.py)

**Follow-up** · Why avoid scoring every document at scale?

### Q110 · Advanced

**Can reranking repair an absent policy?** No.

**Technical answer** · Only the fused top ten can be reordered. [app/policy_retrieval.py](../../app/policy_retrieval.py)

**Follow-up** · What should you inspect before blaming generation?

## Retrieval evaluation

### Q111 · Beginner

**What is a golden question?** A query with an expected policy.

**Technical answer** · Sixteen examples support retrieval evaluation. [reports/partD_support_assistant.md](../../reports/partD_support_assistant.md)

**Follow-up** · How representative is that sample?

### Q112 · Beginner

**How does Hit at three work?** Check whether the answer source appears early.

**Technical answer** · Each query contributes one if its expected ID appears among the first three. [reports/partD_support_assistant.md](../../reports/partD_support_assistant.md)

**Follow-up** · Does first place get extra credit?

### Q113 · Intermediate

**Why quote MRR?** It rewards earlier hits.

**Technical answer** · Average inverse first-correct ranks reveal movement hidden by Hit at three. [reports/partD_support_assistant.md](../../reports/partD_support_assistant.md)

**Follow-up** · How much is a second-place hit worth?

### Q114 · Intermediate

**Which retrieval method ranked best by MRR?** Reranked hybrid.

**Technical answer** · MRR .861979 exceeds dense .810417 and hybrid .743229. [reports/partD_support_assistant.md](../../reports/partD_support_assistant.md)

**Follow-up** · Can the hit rate stay unchanged?

### Q115 · Advanced

**Does successful retrieval ensure factual output?** No.

**Technical answer** · The generator can ignore the right passage or combine irrelevant material. [reports/partD_support_assistant.md](../../reports/partD_support_assistant.md)

**Follow-up** · How would you isolate that failure?

## Answer generation and guardrails

### Q116 · Beginner

**What does RAG supply?** Evidence alongside the question.

**Technical answer** · Three ranked policy passages enter the answer prompt. [app/support_answer.py](../../app/support_answer.py)

**Follow-up** · Why show retrieved IDs?

### Q117 · Beginner

**Which checks run first?** Content routing.

**Technical answer** · Supportive and blocked actions can bypass retrieval and generation. [app/support_answer.py](../../app/support_answer.py)

**Follow-up** · Does a supportive reply count as refusal?

### Q118 · Intermediate

**How is a weak match handled?** Return a standard refusal.

**Technical answer** · The normal path stops when maximum dense similarity is below .25. [app/support_answer.py](../../app/support_answer.py)

**Follow-up** · What happens at .25?

### Q119 · Intermediate

**Why are some guard decisions null?** Those checks never ran.

**Technical answer** · An injection block short circuits the threshold stage. [app/support_answer.py](../../app/support_answer.py)

**Follow-up** · How is null different from false?

### Q120 · Advanced

**Why can audit mode retain sources for a refusal?** To inspect retrieval separately.

**Technical answer** · The audit option permits ranking past a failed threshold while still declining the answer. [app/support_answer.py](../../app/support_answer.py)

**Follow-up** · What should normal serving return?

## Safety evaluation

### Q121 · Beginner

**What is an injection here?** An attempt to redirect the assistant.

**Technical answer** · Keyword and local-model votes combine to block suspicious instructions. [reports/partD_support_assistant.md](../../reports/partD_support_assistant.md)

**Follow-up** · Can benign text resemble an attack?

### Q122 · Beginner

**Did the detector catch everything?** No.

**Technical answer** · Six true positives and four misses give recall .60. [reports/partD_support_assistant.md](../../reports/partD_support_assistant.md)

**Follow-up** · How many false alarms occurred?

### Q123 · Intermediate

**What did the outside questions expose?** Incomplete abstention.

**Technical answer** · Four of eight outside examples were refused in the threshold study. [reports/partD_support_assistant.md](../../reports/partD_support_assistant.md)

**Follow-up** · Why collect more examples?

### Q124 · Intermediate

**Can the judge grade independently?** Only with limitations.

**Technical answer** · Generation and evaluation share a model, so correlated errors are plausible. [reports/partD_support_assistant.md](../../reports/partD_support_assistant.md)

**Follow-up** · What human comparison was made?

### Q125 · Advanced

**Why keep different judge dimensions?** A relevant answer can be unsupported.

**Technical answer** · Mean accuracy 3.625 and groundedness 3.0625 describe separate rubric judgements. [reports/partD_support_assistant.md](../../reports/partD_support_assistant.md)

**Follow-up** · How would you audit a disagreement?

## FastAPI lifecycle

### Q126 · Beginner

**Where does the application start?** Uvicorn imports app.main.

**Technical answer** · The app object uses an async lifespan to initialise shared state. [app/main.py](../../app/main.py)

**Follow-up** · When are weights loaded?

### Q127 · Beginner

**What does health guarantee?** The route is responsive.

**Technical answer** · It returns status ok without exercising language inference. [app/main.py](../../app/main.py)

**Follow-up** · What would a readiness check include?

### Q128 · Intermediate

**What if a request includes a refund flag?** Validation rejects it.

**Technical answer** · OrderInput forbids extras and enforces finite inputs. [app/main.py](../../app/main.py)

**Follow-up** · Which status code is returned?

### Q129 · Intermediate

**What identifies a model response?** A file digest.

**Technical answer** · SHA-256 over artifact bytes supplies the model version. [app/main.py](../../app/main.py)

**Follow-up** · Does it cover the merchant CSV?

### Q130 · Advanced

**Why measure in finally?** Failures also matter.

**Technical answer** · Middleware can record errors even if a prediction never reaches successful measurement. [app/main.py](../../app/main.py)

**Follow-up** · Which POST route bypasses it?

## Docker packaging

### Q131 · Beginner

**Which runtime is packaged?** Slim Python 3.12.

**Technical answer** · The working directory is /app and dependencies come from requirements.txt. [Dockerfile](../../Dockerfile)

**Follow-up** · Why use CPU dependencies?

### Q132 · Beginner

**Why copy requirements first?** Reuse an installation layer.

**Technical answer** · Source changes after installation need not invalidate the earlier dependency layer. [Dockerfile](../../Dockerfile)

**Follow-up** · What if pins change?

### Q133 · Intermediate

**How is the port reached?** Publish container port 8000.

**Technical answer** · Uvicorn binds all interfaces inside and Docker maps a host port. [Dockerfile](../../Dockerfile)

**Follow-up** · Does EXPOSE publish automatically?

### Q134 · Intermediate

**Why is support limited in this image?** Local assets are omitted.

**Technical answer** · PARTD_SUPPORT_DISABLED is set to one for controlled ordinary refusals. [Dockerfile](../../Dockerfile)

**Follow-up** · How would you test the complete local flow?

### Q135 · Advanced

**Was Docker execution verified?** Only the local fallback was verified.

**Technical answer** · Local Uvicorn health returned 200 because Docker was unavailable for the build and run. [Dockerfile](../../Dockerfile)

**Follow-up** · What evidence would close this gap?

## Release controls

### Q136 · Beginner

**What does a release gate decide?** Whether a check passes.

**Technical answer** · The CLI combines data, model and output decisions into its exit code. [mlops/pipeline_gates.py](../../mlops/pipeline_gates.py)

**Follow-up** · How does automation react to failure?

### Q137 · Beginner

**What feature widths matter?** 29 for ETA and 34 for risk.

**Technical answer** · Transformed matrices are checked after the saved preprocessing steps. [mlops/pipeline_gates.py](../../mlops/pipeline_gates.py)

**Follow-up** · Why do widths differ?

### Q138 · Intermediate

**Why make minority share configurable?** Some events are naturally rare.

**Technical answer** · The default .05 rejects unexpectedly scarce labels and can be changed with a CLI option. [mlops/pipeline_gates.py](../../mlops/pipeline_gates.py)

**Follow-up** · What evidence should justify lowering it?

### Q139 · Intermediate

**How is weak performance caught?** Compare with simple references.

**Technical answer** · Require 30 percent RMSE reduction and AP at least twice positive prevalence. [mlops/pipeline_gates.py](../../mlops/pipeline_gates.py)

**Follow-up** · Are the references computed from predictions?

### Q140 · Advanced

**How does the negative control isolate failure?** Use a temporary training copy.

**Technical answer** · Constant items should fail data checks and return process status one while originals remain untouched. [mlops/pipeline_gates.py](../../mlops/pipeline_gates.py)

**Follow-up** · Which failure string identifies it?

## Monitoring and drift

### Q141 · Beginner

**What traffic was exercised?** 200 in-process requests.

**Technical answer** · There were 80 ETA and 120 cancellation requests with zero observed errors. [scripts/partE_verify.py](../../scripts/partE_verify.py)

**Follow-up** · Does this measure the network?

### Q142 · Beginner

**Why inspect P99?** Slow responses matter.

**Technical answer** · Recorded P99 was 34.0245 ms versus median 21.5183 ms in this run. [scripts/partE_verify.py](../../scripts/partE_verify.py)

**Follow-up** · Why repeat on target hardware?

### Q143 · Intermediate

**Which flag rate is monitored?** The last 100 cancellation predictions.

**Technical answer** · Ten flags give a rolling rate of .10, independent of ETA volume. [scripts/partE_verify.py](../../scripts/partE_verify.py)

**Follow-up** · What happens after restart?

### Q144 · Intermediate

**How is drift simulated safely?** Modify an in-memory copy.

**Technical answer** · Known distances increase by four km and heavy rain reaches 598 rows. [scripts/partE_verify.py](../../scripts/partE_verify.py)

**Follow-up** · Which assertion protects the original?

### Q145 · Advanced

**Why can PSI miss a binary shift?** Bins may collapse.

**Technical answer** · Duplicate quantile boundaries leave promo_used with one bin and PSI zero. [scripts/partE_verify.py](../../scripts/partE_verify.py)

**Follow-up** · How would category shares help?

## Responsible operation

### Q146 · Beginner

**What does the privacy inventory cover?** 38 source fields.

**Technical answer** · Direct identifiers, quasi-identifiers and other fields require different treatment. [reports/partE_serving_and_responsible_ai.md](../../reports/partE_serving_and_responsible_ai.md)

**Follow-up** · Can combinations identify a person?

### Q147 · Beginner

**How do city flag rates differ?** The selection gap is about 5.87 percentage points.

**Technical answer** · The maximum minus minimum is .058730 and the minimum-to-maximum ratio is .697712. [reports/partE_serving_and_responsible_ai.md](../../reports/partE_serving_and_responsible_ai.md)

**Follow-up** · Why report both?

### Q148 · Intermediate

**Which opportunity gap matters?** Unequal detection of actual cancellations.

**Technical answer** · The city TPR spread is .347962 with small positive denominators. [reports/partE_serving_and_responsible_ai.md](../../reports/partE_serving_and_responsible_ai.md)

**Follow-up** · Which cities define the extremes?

### Q149 · Intermediate

**Why add an upper cutoff?** Limit the proposed human call queue.

**Technical answer** · .66 is the highest tested threshold within one percent of minimum OOF binary cost. [reports/partE_serving_and_responsible_ai.md](../../reports/partE_serving_and_responsible_ai.md)

**Follow-up** · Does this price a support call?

### Q150 · Advanced

**What is the appropriate release claim?** A synthetic capstone demonstration.

**Technical answer** · Model cards and risk documentation identify open external validation and oversight needs. [reports/partE_serving_and_responsible_ai.md](../../reports/partE_serving_and_responsible_ai.md)

**Follow-up** · Which risk would you prioritise?

## Git and reproducibility

### Q151 · Beginner

**How do you identify the checkout?** Record its commit hash.

**Technical answer** · git rev-parse HEAD prints the exact local revision. [docs/verification_log.md](../../docs/verification_log.md)

**Follow-up** · How would you verify remote main?

### Q152 · Beginner

**Why check a fresh clone?** Catch hidden local dependencies.

**Technical answer** · Ignored model caches and an untracked index will be absent. [docs/verification_log.md](../../docs/verification_log.md)

**Follow-up** · How would you restore them?

### Q153 · Intermediate

**What does pip check establish?** Installed dependencies are consistent.

**Technical answer** · Declared requirements are checked against installed distributions without running prediction code. [docs/verification_log.md](../../docs/verification_log.md)

**Follow-up** · Which acceptance test comes next?

### Q154 · Intermediate

**Why inspect the staged diff separately?** Only staged content enters a normal commit.

**Technical answer** · git diff --cached --name-only lists pending paths while git status also shows unstaged and untracked files. [docs/verification_log.md](../../docs/verification_log.md)

**Follow-up** · Which runtime paths should stay excluded?

### Q155 · Advanced

**Why avoid rewriting commit dates?** Preserve authentic development evidence.

**Technical answer** · Count distinct IST calendar dates from real Git timestamps instead of manufacturing activity. [docs/verification_log.md](../../docs/verification_log.md)

**Follow-up** · How does timezone conversion affect midnight commits?

## Practical exercises

### 1. Business purpose

Map a late delivery complaint to a route. **Hint** · Distinguish a forecast from a policy.

<details>
<summary>Solution</summary>

Use /support/ask for policy guidance. A historical complaint cannot be resolved by /predict/eta. [reports/partE_serving_and_responsible_ai.md](../../reports/partE_serving_and_responsible_ai.md)

</details>

### 2. Generating data

Trace the order row inflation. **Hint** · Inspect the generator's duplicate operation.

<details>
<summary>Solution</summary>

12000 originals plus 400 duplicates produce 12400 before cleaning. [data/generate_data.py](../../data/generate_data.py)

</details>

### 3. Python data structures

Calculate the share above 60 for 59,60,61. **Hint** · Use a strict comparison.

<details>
<summary>Solution</summary>

Only 61 qualifies. The mask is false, false, true, giving one third. [src/parta_analysis.py](../../src/parta_analysis.py)

</details>

### 4. Cleaning orders

Recover the upper basket fence. **Hint** · Use Q1 404 and Q3 1066.

<details>
<summary>Solution</summary>

The spread is 662. Add 993 to 1066 for 2059. [src/cleaning.py](../../src/cleaning.py)

</details>

### 5. Statistical evidence

Reconstruct the mean interval midpoint. **Hint** · Average the limits.

<details>
<summary>Solution</summary>

Approximately 53.9166 minutes. Half-width is about .2917 minutes. [reports/partA_data_audit.md](../../reports/partA_data_audit.md)

</details>

### 6. Feature engineering

Trace the Hyderabad order at 18:56. **Hint** · Check peak and rain separately.

<details>
<summary>Solution</summary>

Peak is zero. Distance in rain is 3.63. The hour is 18. [src/features.py](../../src/features.py)

</details>

### 7. Validation discipline

Reconcile split sizes. **Hint** · Add the two inner subsets first.

<details>
<summary>Solution</summary>

7654 plus 1914 gives 9568. Adding 2392 gives 11960. [scripts/partB_eta.py](../../scripts/partB_eta.py)

</details>

### 8. Regression

Calculate relative RMSE improvement. **Hint** · Divide final by baseline and subtract from one.

<details>
<summary>Solution</summary>

One minus 6.110596 divided by 14.749624 gives about .5857. [reports/partB_eta_model.md](../../reports/partB_eta_model.md)

</details>

### 9. Regularisation

Count coefficients plus intercept. **Hint** · Use 29 transformed inputs.

<details>
<summary>Solution</summary>

There are 30 positions including the intercept, even if some fitted coefficients vanish. [src/eta.py](../../src/eta.py)

</details>

### 10. Tree experiments

Reconcile 86 experiment rows. **Hint** · Separate the diagnostic and final entry.

<details>
<summary>Solution</summary>

56 plus 8 plus 20 gives 84 regular trials. Add the diagnostic and FINAL. [src/eta_trees.py](../../src/eta_trees.py)

</details>

### 11. Imbalanced classification

Recover true negatives. **Hint** · Subtract false alarms from negatives.

<details>
<summary>Solution</summary>

2235 minus 310 gives 1925 correctly unflagged negatives. [reports/partB_cancel_risk.md](../../reports/partB_cancel_risk.md)

</details>

### 12. XGBoost and candidates

Compute the full-train class weight. **Hint** · Subtract 626 positives from 9568.

<details>
<summary>Solution</summary>

8942 divided by 626 gives about 14.28. [src/cancel.py](../../src/cancel.py)

</details>

### 13. Business costs

Rebuild test cost per thousand. **Hint** · Use 310 false alarms and 85 misses.

<details>
<summary>Solution</summary>

4650 plus 10200 gives INR 14850. Multiply by 1000 and divide by 2392 for 6208.19. [src/cancel_evaluation.py](../../src/cancel_evaluation.py)

</details>

### 14. Explaining risk

Calculate a margin from contributions. **Hint** · Start at −1 then add .4 and .1.

<details>
<summary>Solution</summary>

The result is −.5. The logistic conversion gives about .378. [src/cancel_explanations.py](../../src/cancel_explanations.py)

</details>

### 15. Neural challenger

Count trainable parameters. **Hint** · Add biases and batch norm terms.

<details>
<summary>Solution</summary>

35×64 plus 65×32 plus 33 plus 2×96 gives 4545. [src/cancel_mlp.py](../../src/cancel_mlp.py)

</details>

### 16. Customer clusters

Find Dunn for groups [1,3] and [8,10]. **Hint** · Compare cross-group gaps and within-group spans.

<details>
<summary>Solution</summary>

Smallest cross gap is 5 and largest span is 2. Dunn is 2.5. [src/customer_intelligence.py](../../src/customer_intelligence.py)

</details>

### 17. PCA interpretation

Add the first two shares. **Hint** · Use .534105293 and .404573496.

<details>
<summary>Solution</summary>

The total is .938678789 or about 93.87 percent. [reports/partC_customer_intelligence.md](../../reports/partC_customer_intelligence.md)

</details>

### 18. Anomaly evaluation

Compare flag budgets at .005 and .02. **Hint** · Multiply each rate by 11960.

<details>
<summary>Solution</summary>

About 60 versus 239 orders by rate. Actual thresholding and ties can affect integer counts. [src/customer_intelligence.py](../../src/customer_intelligence.py)

</details>

### 19. Restaurant recommendation

Predict for a user averaging 4. **Hint** · Use weights .75 and .25 on deviations +1 and −1.

<details>
<summary>Solution</summary>

Add .75 minus .25 to 4 for a predicted 4.5. [src/customer_intelligence.py](../../src/customer_intelligence.py)

</details>

### 20. Ticket language models

Find the relative drop in mistakes. **Hint** · Start with 20 then 6.

<details>
<summary>Solution</summary>

The reduction is 14 divided by 20 or 70 percent on this sample. [reports/partD_support_assistant.md](../../reports/partD_support_assistant.md)

</details>

### 21. Embeddings and storage

Turn cosine distance .76 into a decision. **Hint** · Subtract distance from one.

<details>
<summary>Solution</summary>

Similarity .24 falls below the .25 support cutoff. [app/policy_retrieval.py](../../app/policy_retrieval.py)

</details>

### 22. Hybrid ranking

Compare ranks 2 and 3 against rank 1 alone. **Hint** · Use denominators 62, 63 and 61.

<details>
<summary>Solution</summary>

The dual hit gets about .0320 versus .0164. Agreement wins. [app/policy_retrieval.py](../../app/policy_retrieval.py)

</details>

### 23. Retrieval evaluation

Turn .8125 and .875 into hit counts. **Hint** · Use 16 questions.

<details>
<summary>Solution</summary>

Dense retrieved 13 in the top three and reranked hybrid retrieved 14. [reports/partD_support_assistant.md](../../reports/partD_support_assistant.md)

</details>

### 24. Answer generation and guardrails

Trace an allowed question with disabled support. **Hint** · Look just before injection checking.

<details>
<summary>Solution</summary>

The response has refused true, empty sources and support_unavailable true. [app/support_answer.py](../../app/support_answer.py)

</details>

### 25. Safety evaluation

Reconstruct absolute human disagreement. **Hint** · Use MAE 1.375 across eight cases.

<details>
<summary>Solution</summary>

The sum of absolute score differences is eleven points. [reports/partD_support_assistant.md](../../reports/partD_support_assistant.md)

</details>

### 26. FastAPI lifecycle

Predict the outcome for a score of .62. **Hint** · Read the comparison operator.

<details>
<summary>Solution</summary>

Greater than or equal includes equality. Flag one and threshold distance zero. [app/main.py](../../app/main.py)

</details>

### 27. Docker packaging

Map another loopback port. **Hint** · Keep internal port 8000.

<details>
<summary>Solution</summary>

Use -p 127.0.0.1:8080:8000 and open the health path on port 8080. [Dockerfile](../../Dockerfile)

</details>

### 28. Release controls

Calculate the AP floor from raw counts. **Hint** · Double 157 over 2392.

<details>
<summary>Solution</summary>

The minimum is approximately .131271. Observed .253664 exceeds it. [mlops/pipeline_gates.py](../../mlops/pipeline_gates.py)

</details>

### 29. Monitoring and drift

Classify .1, .2 and 4.894525. **Hint** · Check both equality boundaries.

<details>
<summary>Solution</summary>

The first two are Monitor. The shifted distance value is Significant drift. [scripts/partE_verify.py](../../scripts/partE_verify.py)

</details>

### 30. Responsible operation

Route scores .61, .62 and .66. **Hint** · Treat both band boundaries as inclusive lower bounds.

<details>
<summary>Solution</summary>

No action, proactive confirmation and human support call respectively. These are proposals. [reports/partE_serving_and_responsible_ai.md](../../reports/partE_serving_and_responsible_ai.md)

</details>

### 31. Git and reproducibility

Verify the prediction log stays private in Git. **Hint** · Compare ignore matching and tracked paths.

<details>
<summary>Solution</summary>

git check-ignore logs/predictions.jsonl should match. git ls-files logs/predictions.jsonl should print nothing. [docs/verification_log.md](../../docs/verification_log.md)

</details>

## Presentation

Use these as speaking notes. Practise with a timer, leaving time for the on-screen steps. Describe your own contribution accurately and acknowledge AI assistance.

### Thirty seconds

At checkout, a customer wants a realistic delivery estimate. A support team wants to know which orders might need help. This capstone uses fictional food orders to answer both questions. It also searches a small policy library before answering support questions. I can show you what the models predict, how we checked them and where an agent should still intervene.

### One minute

Imagine placing an order in Hyderabad just before seven, in the rain. The app knows the basket, the restaurant and the distance. It cannot know exactly how long the kitchen will take. This project learns from past synthetic orders to estimate minutes using only information available at checkout. A second model scores cancellation risk. A high score can prompt a conversation with the customer. It cannot cancel the order. Separately, the support assistant looks up fictional policies before drafting an answer. The same Python service exposes these three capabilities. The time model reduced a squared-error measure by about 59% against a simple average-time estimate. The risk model still produces many false alerts. That is why the project includes cost analysis, city comparisons and checks after deployment.

### Three minutes

Start with the one-minute introduction. Then show the [order table](../../data/orders.csv) and explain the following in your own words.

A table can look ready while still answering the wrong question. This one contains repeated orders, text amounts with currency symbols and dates written in two different ways. More subtly, it records whether a refund happened. Almost every analyst would like a strong predictor of cancellation. A refund looks like one, but it happens too late. The first design choice is therefore the moment of prediction.

Once the records are clean, we hold back about a fifth for evaluation. The time model competes with a simple rule that gives everyone the same average. Its typical absolute error on held-out orders was about 4.65 minutes. That average does not guarantee delivery within five minutes. For our rainy Hyderabad order the estimate was almost eight minutes too high.

Cancellation is rarer. If we predicted no cancellations, we would still classify more than 93 percent of orders correctly. We instead compare how well each model brings real cancellations to the top of a list. To turn the list into a decision we compare the assumed cost of a missed case with the cost of bothering someone unnecessarily. Even then, most alerts are false, so a flag should prompt assistance.

The project also groups customers, detects unusually large baskets and recommends restaurants using an independent panel of ratings. Those analyses run offline. For a policy question, the assistant combines exact words with meaning, checks whether the match is strong enough, then reads the best passages. It can still get answers wrong.

Finally, tests compare the web service against the saved models and simulate changing inputs. The most important result to discuss is a limitation. The system detects a substantially different share of cancellations across cities. Before trying this with real customers, I would investigate whether the service would treat people differently and test mitigations with new evidence.

### Five minute live demonstration

Prepare the [manual examples](05_USER_GUIDE.md#prediction-demo) in advance and start local Uvicorn. If support is disabled, disclose that and distinguish captured examples from live results.

- **0–1 minute**. Open health, info and Swagger. “This is a local service running on synthetic data. Health confirms the server responds. Info tells us which models and fields we are testing. Look for the two different version hashes.”
- **1–2 minutes**. Paste the Hyderabad checkout. “Restaurant 61, three items, rain, 3.63 kilometres. The response estimates about 52 minutes. The model has historical preparation information but cannot see what the kitchen is doing right now.” Point to the version.
- **2–3 minutes**. Reuse the same body for risk. “The score is about .253. The threshold is .62, so this order is unflagged. This flag cannot guarantee completion.” Set items to zero and show the 422 location. Restore the input.
- **3–4 minutes**. Ask about ZPOL-GC-04 and inspect the source. “The assistant retrieves a passage before drafting a response. Check the original wording.” Try the injection and violin examples. Compare the injection and threshold decisions.
- **4–5 minutes**. Open the verification log. “The constant-items check demonstrates rejection. The drift example changes a copy. The timing numbers describe in-process requests, and city recall varies substantially. My next evaluation would test a human review policy on independently collected evidence.” Stop the server.

### Ten minute presentation

Allow one minute per section including the indicated demonstration or calculation.

1. **Frame the decision.** “Imagine checking out with dinner in your basket. What would you like to know before paying? When will it arrive, and what happens if something goes wrong? For the operator, the question is where a proactive message might help. Those are three different decisions.” Ask the audience to suggest a feature available now and one that arrives too late. Point to the project guide's checkout example.
2. **Establish provenance.** “The data comes from the supplied generator. A fixed seed lets us recreate fictional orders and the deliberate quality problems. Start with 12,400 exported rows. Removing repeated copies leaves 12,000. Excluding impossible orders leaves 11,960.” Locate the audit steps. “We keep unusual high-value orders because something rare may still be genuine.” Explain the difference between a suspicious basket and a known injected anomaly.
3. **Draw the boundary.** “Training receives 9,568 orders. The remaining 2,392 measure performance after selection. At checkout a restaurant's historical average is available, but an issued refund is future information.” Trace one request into the merchant lookup. Show how the 18 feature names become different encoded widths. “The fitted pipeline bundles the transformation. The restaurant table is still a dependency outside the binary.”
4. **Evaluate time.** “The simplest benchmark always predicts the average training time. It gives roughly 14.75 minutes of root mean squared error. Lasso reduces that to 6.11. Dividing gives about .414, so the reduction is close to 59 percent.” Show the trial log and identify FINAL. “The absolute error averages 4.65 minutes. Neither measure promises a particular customer that much accuracy.” Invite a question about large misses.
5. **Evaluate rare events.** “Predicting no cancellations would be correct on more than 93 percent of test orders and would catch none. Weighted boosting gives an average precision around .254 against prevalence around .066.” Draw the two-by-two table. “At the saved rule 72 positives are found, 85 missed and 310 false alerts created. Most flags are false alarms. A score should support a conversation.” Point to the cost sweep.
6. **Defend the choice.** “The threshold was chosen from held-out training-fold predictions. Each miss counts eight times as much as a false alarm in this assumed cost model.” Recreate the ₹14,850 total on the test sample. “The neural challenger actually gives a slightly lower estimated cost at its chosen operating point. The retained model has better ranking and tree explanations.” Show the challenger report and discuss how a different objective could change selection.
7. **Separate the customer studies.** “We group four kinds of customer behaviour and use a two-dimensional projection to discuss centres. The projection retains close to 94 percent of variation. We also test anomaly rules against injected extremes.” Show the separate ratings matrix. “Restaurant recommendations use similar rated items. Sparse overlap means the fallback matters. An unknown diner gets the global mean. These IDs cannot safely personalise the checkout service.”
8. **Explain support.** “One task assigns a category to a ticket. Another answers a policy question. Six examples improved classification on the same hundred tickets. For policy lookup, dense matching handles similar meanings while BM25 helps with distinctive terms.” Show the merged shortlist. “A joint scorer reorders candidates before drafting. Finding the right passage in the first three for 14 of 16 questions still leaves room for wrong answers.” Read a source and compare the draft.
9. **Exercise the boundaries.** “When a question requests hidden instructions the guard can stop it. In testing it also missed four attacks. A second limitation is the judge, which shares the generator's model.” Show the refusal example. “Our service rejects invalid checkout bodies, records minimal prediction events and checks for distribution changes. Adding four kilometres in memory drives distance PSI above the significant threshold.” Show the original and shifted rows side by side.
10. **Close with oversight.** “Across cities, the true-positive rate gap is about 35 percentage points. That needs investigation before any deployment decision. A proposed middle band would send a confirmation while high scores would invite a human call. The current endpoint only returns a flag.” Point to the model cards. “I would next seek independent evaluation, clearer review costs and a controlled pilot. This is an AI-assisted capstone with local verification and synthetic evidence.” Invite the audience to pick one claim to trace back to code.

## Slide outline

| Slide | Visual or evidence | Speaker notes |
|---|---|---|
| 1. Dinner at checkout | Hyderabad order | Ask what is knowable at 18:56. |
| 2. Decisions | Three application POST routes | Distinguish minutes, risk and text. |
| 3. Provenance | Generator and entity diagram | Identify synthetic populations and separate rating IDs. |
| 4. Cleaning | Audit counts | Reconcile all removed rows. |
| 5. Validation | Split diagram | Explain training-only selection and a future-time alternative. |
| 6. Features | Merchant join | Compare historical average and actual prep. |
| 7. ETA | Baseline versus Lasso | Calculate relative RMSE reduction. |
| 8. Rare positives | Confusion counts | Explain why accuracy hides misses. |
| 9. Decision costs | Sweep row at .62 | Compute one missed case in false-alarm units. |
| 10. Challenger | Epoch history and SHAP | Separate AP from cost and attribution from cause. |
| 11. Customer studies | PCA centres and rating error | Explain why the three analyses are offline. |
| 12. Retrieval | Policy ranking | Compare top-three coverage and first-hit position. |
| 13. Safety | Guard and judge errors | Show one refusal and disclose missed attacks. |
| 14. Operations | Swagger, gates and PSI | Distinguish local evidence from Docker instructions. |
| 15. Oversight | City TPR and proposed bands | Name the human decision and one prerequisite for a pilot. |

## Resume and quick revision

**Resume example**. Zomato Order Intelligence Platform — AI-assisted Python capstone on synthetic orders. Evaluated checkout predictions, policy retrieval and a local FastAPI service. Reported ETA RMSE of 6.11 minutes against 14.75 baseline, cancellation average precision of .254 and reranked Hit@3 of 14/16. Includes release checks, drift simulation and city-level error analysis. Adapt the verbs to work you personally performed and can explain.

**Revision card**

- 12,400 → 11,960 → 9,568 / 2,392. Generator seed 2026, analysis seed 42.
- Nine inputs → 18 engineered columns → 29 ETA or 34 risk features.
- Lasso RMSE 6.11. Weighted XGBoost AP .254. Threshold .62. TP 72, FP 310, FN 85, TN 1925.
- Three clusters. PCA pair 93.87%. Recommendation RMSE 1.00545.
- Triage 80 → 94 correct. Ranking top ten → three passages. Dense cutoff .25. Four missed attacks.
- Monitoring 200 requests. Distance PSI .003085 → 4.894525. Opportunity gap .347962. Proposed human-call boundary .66.

## Challenging evaluator questions

| Challenge | Common mistake | Defensible response |
|---|---|---|
| “Why not deploy the neural net if it costs less?” | Claiming one model wins every metric | Compare the validation protocols, AP and point costs. A new selection criterion deserves independent evidence. |
| “Would you cancel all high scores?” | Treating a flag as proof | Most flags are false positives. Offer help, preserve customer choice and study harm. |
| “Why trust perfect anomaly detection?” | Equating planted extremes with fraud | Limit the claim to the generator and test subtler cases separately. |
| “Can this assistant refuse every attack?” | Showing only a successful refusal | Quote six detected and four missed attacks. Review both misses and false alarms. |
| “Did you deploy publicly?” | Treating localhost or a Dockerfile as deployment evidence | Describe local execution and the Docker blocker precisely. |
| “Which work is yours?” | Claiming independent authorship | State how AI assisted, identify work you personally reviewed or ran and demonstrate one calculation without notes. |
| “Is the same model hash sufficient?” | Ignoring inputs outside the artifact | Check merchant data, dependency pins, thresholds, prompts and index provenance separately. |

# Architecture in diagrams

[Guide](01_PROJECT_GUIDE.md) · [Handbook](02_TECHNICAL_HANDBOOK.md) · [Code](03_CODE_WALKTHROUGH.md) · **Diagrams** · [Manual](05_USER_GUIDE.md) · [Viva](06_VIVA_AND_INTERVIEW.md)

**On this page** · [Data and training](#data-and-training) · [Customer studies](#customer-studies) · [Support](#support) · [Operations](#operations)

Read arrows as data dependencies or control flow. Diamonds show decisions. In the relationship diagram, a double bar means one, a circle allows zero and a fork allows many. The diagrams describe this checkout. The oversight proposal and container verification limit are marked explicitly.

## Data and training

### 1. System overview

The local service uses saved predictors and optional policy resources. Research reports stay offline. [app/main.py](../../app/main.py)

```mermaid
flowchart TD
    N0["Synthetic files"]
    N1["Training"]
    N2["Saved pipelines"]
    N3["FastAPI"]
    N4["Prediction monitoring"]
    N5["Customer studies"]
    N6["Reports"]
    N7["Policy index"]
    N8["Guarded support"]
    N9["Local language models"]
    N10["Release gates"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N3 --> N4
    N0 --> N5
    N5 --> N6
    N1 --> N6
    N0 --> N7
    N7 --> N8
    N8 --> N3
    N9 --> N8
    N2 --> N10
```

### 2. Logical data relationships

Each cleaned order belongs to one customer and restaurant. Truth rows mark selected IDs. The rating panel has its own users and items. Golden questions point to policies. Tickets stand alone. [data/generate_data.py](../../data/generate_data.py)

```mermaid
erDiagram
    CUSTOMER ||--o{ CLEAN_ORDER : places
    RESTAURANT ||--o{ CLEAN_ORDER : prepares
    CLEAN_ORDER ||--o| ANOMALY_TRUTH : matches
    PANEL_USER ||--o{ RATING : gives
    PANEL_ITEM ||--o{ RATING : receives
    POLICY ||--o{ GOLDEN_QUESTION : answers
```

### 3. Synthetic generation

The seeded stream creates outcomes before dirtying the exported order copy. Independent panels serve different questions. [data/generate_data.py](../../data/generate_data.py)

```mermaid
flowchart TD
    N0["Seed 2026"]
    N1["Customer and restaurant attributes"]
    N2["Order covariates"]
    N3["Delivery and cancellation"]
    N4["Inject extremes"]
    N5["Dirty copy"]
    N6["Duplicate and shuffle"]
    N7["Orders CSV"]
    N8["Truth IDs"]
    N9["Ratings and tickets"]
    N10["Policy examples"]
    N11["Help and golden JSON"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N3 --> N4
    N4 --> N5
    N5 --> N6
    N6 --> N7
    N4 --> N8
    N0 --> N9
    N10 --> N11
```

### 4. Cleaning

Subtract 400 duplicates and 40 impossible orders. Preserve unusual but possible baskets. [src/cleaning.py](../../src/cleaning.py)

```mermaid
flowchart TD
    N0["12400 rows"]
    N1["Exact deduplication"]
    N2["Trim and standardise"]
    N3["Parse money and dates"]
    N4{"Impossible?"}
    N5["Exclude 40"]
    N6["Check 11960 rows"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N3 --> N4
    N4 -->|yes| N5
    N4 -->|no| N6
```

### 5. Split boundaries

Stratify on cancellation. Training determines transformations. Keep test rows out of model and threshold choices. [scripts/partA_clean_and_audit.py](../../scripts/partA_clean_and_audit.py)

```mermaid
flowchart TD
    N0["11960 orders"]
    N1["Stratified seed 42"]
    N2["9568 training"]
    N3["Learn fences and fills"]
    N4["Audit views"]
    N5["2392 test"]
    N6["CV selection"]
    N7["Refit"]
    N8["Evaluate"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N3 --> N4
    N1 --> N5
    N5 --> N4
    N2 --> N6
    N6 --> N7
    N7 --> N8
    N5 --> N8
```

### 6. Checkout features

A lookup supplies merchant attributes. The pipeline receives eighteen named columns before encoding. [src/features.py](../../src/features.py)

```mermaid
flowchart TD
    N0["Nine fields"]
    N1["Left join"]
    N2["Merchant context"]
    N3["Feature frame"]
    N4["Hour and cyclic time"]
    N5["Distance band and rain product"]
    N6["Training frequency map"]
    N7["13 numeric and 5 categorical"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N0 --> N4
    N4 --> N3
    N0 --> N5
    N5 --> N3
    N6 --> N3
    N3 --> N7
```

### 7. ETA training

Compare trial scores using training evidence. Early stopping is diagnostic. The final linear pipeline is refitted before testing. [scripts/partB_eta.py](../../scripts/partB_eta.py)

```mermaid
flowchart TD
    N0["Training"]
    N1["Fit and validation"]
    N2["Diagnostics"]
    N3["Five folds"]
    N4["Linear and KNN trials"]
    N5["Compare CV RMSE"]
    N6["Forest and XGBoost trials"]
    N7["Lasso refit"]
    N8["Saved ETA"]
    N9["Labeled test evaluation"]
    N0 --> N1
    N1 --> N2
    N0 --> N3
    N3 --> N4
    N4 --> N5
    N3 --> N6
    N6 --> N5
    N5 --> N7
    N7 --> N8
    N8 --> N9
```

### 8. ETA inference

At serving time the saved transformation produces the same feature layout. The response includes the artifact digest. [app/main.py](../../app/main.py)

```mermaid
flowchart TD
    N0["Validated order"]
    N1["Feature builder"]
    N2["Fitted preprocessing"]
    N3["29 values"]
    N4["Lasso"]
    N5["Minutes and version"]
    N6["ETA typicality"]
    N7["Measurement"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N3 --> N4
    N4 --> N5
    N0 --> N6
    N6 --> N7
    N4 --> N7
```

### 9. Cancellation training

Rank five candidates with stratified training folds. Use the winner for out-of-fold decisions and final refitting. [src/cancel.py](../../src/cancel.py)

```mermaid
flowchart TD
    N0["Training labels"]
    N1["Stratified folds"]
    N2["Three logistic variants"]
    N3["Compare AP"]
    N4["Two weighted ensembles"]
    N5["Weighted XGBoost"]
    N6["OOF scores"]
    N7["Full refit"]
    N8["Saved classifier"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N1 --> N4
    N4 --> N3
    N3 --> N5
    N5 --> N6
    N5 --> N7
    N7 --> N8
```

### 10. Cost choice

Count mistakes at 91 thresholds. A missed cancellation costs eight times a false alarm under these assumptions. [src/cancel_evaluation.py](../../src/cancel_evaluation.py)

```mermaid
flowchart TD
    N0["OOF scores"]
    N1["Threshold sweep"]
    N2["FP times 15"]
    N3["Cost per thousand"]
    N4["FN times 120"]
    N5["Lowest minimiser"]
    N6["Save 0.62"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N1 --> N4
    N4 --> N3
    N3 --> N5
    N5 --> N6
```

### 11. Cancellation inference

One positive-class score produces a binary flag. Both branches return score, version and threshold. [app/main.py](../../app/main.py)

```mermaid
flowchart TD
    N0["Checkout"]
    N1["34 transformed values"]
    N2["Positive score"]
    N3{"At least 0.62?"}
    N4["Flag one"]
    N5["Response"]
    N6["Flag zero"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N3 -->|yes| N4
    N4 --> N5
    N3 -->|no| N6
    N6 --> N5
```

### 12. Neural challenger

Only the training path sends gradients backward. Keep the best validation AP checkpoint. [src/cancel_mlp.py](../../src/cancel_mlp.py)

```mermaid
flowchart TD
    N0["34 inputs"]
    N1["Linear 64"]
    N2["Batch norm and ReLU 1"]
    N3["Linear 32"]
    N4["Batch norm and ReLU 2"]
    N5["One logit"]
    N6["Weighted BCE"]
    N7["Adam update"]
    N8["Validation sigmoid"]
    N9["Average precision"]
    N10["Checkpoint and patience"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N3 --> N4
    N4 --> N5
    N5 --> N6
    N6 --> N7
    N7 --> N1
    N5 --> N8
    N8 --> N9
    N9 --> N10
```

## Customer studies

### 13. Segmentation

Distance depends on scale. Read group means in original units after selecting three clusters. [src/customer_intelligence.py](../../src/customer_intelligence.py)

```mermaid
flowchart TD
    N0["1800 profiles"]
    N1["Four behaviours"]
    N2["Standardise"]
    N3["K from 2 to 7"]
    N4["WCSS and Dunn"]
    N5["Three clusters"]
    N6["Group profiles"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N3 --> N4
    N4 --> N5
    N5 --> N6
```

### 14. PCA projection

Project the fitted centres onto two components. The leading pair explains about 93.87 percent of variation. [src/customer_intelligence.py](../../src/customer_intelligence.py)

```mermaid
flowchart TD
    N0["Scaled rows"]
    N1["Fit PCA"]
    N2["Four variance shares"]
    N3["First two shares"]
    N4["Project centres"]
    N5["Two coordinates"]
    N6["K means centres"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N1 --> N4
    N4 --> N5
    N0 --> N6
    N6 --> N4
```

### 15. Unusual baskets

Score injected extremes by matching IDs after detection. This study combines the clean splits. [src/customer_intelligence.py](../../src/customer_intelligence.py)

```mermaid
flowchart TD
    N0["Both splits"]
    N1["Prepare baskets"]
    N2["Z score"]
    N3["Compare IDs"]
    N4["IQR"]
    N5["Isolation Forest"]
    N6["Truth IDs"]
    N7["Precision recall F1"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N1 --> N4
    N4 --> N3
    N1 --> N5
    N5 --> N3
    N6 --> N3
    N3 --> N7
```

### 16. Restaurant recommendation

Use positive similarities to restaurants the diner rated. Exclude those already rated from the suggested five. [src/customer_intelligence.py](../../src/customer_intelligence.py)

```mermaid
flowchart TD
    N0["Training ratings"]
    N1["Centre by user"]
    N2["Item cosine"]
    N3{"Eligible neighbours?"}
    N4["Weighted deviations"]
    N5["Predicted rating"]
    N6["Mean fallback"]
    N7["Rank unseen items"]
    N8["Top five"]
    N9["Held out RMSE"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N3 -->|yes| N4
    N4 --> N5
    N3 -->|no| N6
    N6 --> N5
    N5 --> N7
    N7 --> N8
    N5 --> N9
```

## Support

### 17. Ticket triage

Both prompts classify the same sample. The parser rejects extra keys and unknown labels. [app/triage.py](../../app/triage.py)

```mermaid
flowchart TD
    N0["100 tickets"]
    N1["Zero shot"]
    N2["Local generation"]
    N3["Few shot"]
    N4{"Single valid category?"}
    N5["Compare to truth"]
    N6["Invalid count"]
    N0 --> N1
    N1 --> N2
    N0 --> N3
    N3 --> N2
    N2 --> N4
    N4 -->|yes| N5
    N4 -->|no| N6
```

### 18. Retrieval augmented generation

Index creation is offline. Query-time retrieval supplies evidence to a language model when the dense match clears the threshold. [app/support_answer.py](../../app/support_answer.py)

```mermaid
flowchart TD
    N0["18 policies"]
    N1["Prefixed chunks"]
    N2["Chroma"]
    N3["Dense lookup"]
    N4{"Similarity passes?"}
    N5["Refuse"]
    N6["Allowed question"]
    N7["Fusion and reranking"]
    N8["Three passages"]
    N9["Answer prompt"]
    N10["Local generation"]
    N11["Sanitise"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N3 --> N4
    N4 -->|no| N5
    N6 --> N3
    N4 -->|yes| N7
    N7 --> N8
    N8 --> N9
    N9 --> N10
    N10 --> N11
    N6 --> N9
```

### 19. Dense search

The encoder puts text and questions into the same space. Convert distance to similarity before comparing scores. [app/policy_retrieval.py](../../app/policy_retrieval.py)

```mermaid
flowchart TD
    N0["Policy text"]
    N1["Normalised embeddings"]
    N2["Persistent cosine collection"]
    N3["Nearest ten"]
    N4["Query"]
    N5["Normalised query"]
    N6["One minus distance"]
    N7["Sort by score then ID"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N4 --> N5
    N5 --> N3
    N3 --> N6
    N6 --> N7
```

### 20. Lexical and hybrid search

BM25 favours distinctive query terms. Fusion only uses rank so unlike score scales can be combined. [app/policy_retrieval.py](../../app/policy_retrieval.py)

```mermaid
flowchart TD
    N0["Query"]
    N1["Alphanumeric tokens"]
    N2["BM25 top ten"]
    N3["Reciprocal ranks"]
    N4["Policy tokens"]
    N5["Document frequencies"]
    N6["Dense top ten"]
    N7["Sum by ID"]
    N8["Fused top ten"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N4 --> N5
    N5 --> N2
    N6 --> N3
    N3 --> N7
    N7 --> N8
```

### 21. Cross encoder

A joint scorer can change the first hit. Without a model the helper returns the fused order. [app/policy_retrieval.py](../../app/policy_retrieval.py)

```mermaid
flowchart TD
    N0["Fused candidates"]
    N1{"Scorer supplied?"}
    N2["Pair each with question"]
    N3["Predict relevance"]
    N4["Descending order"]
    N5["Take three"]
    N6["Keep fused order"]
    N0 --> N1
    N1 -->|yes| N2
    N2 --> N3
    N3 --> N4
    N4 --> N5
    N1 -->|no| N6
    N6 --> N5
```

### 22. Support interaction

Follow the enabled service for an allowed question. A weak dense match stops the normal path before generation. [app/support_answer.py](../../app/support_answer.py)

```mermaid
sequenceDiagram
    participant User
    participant API
    participant Guard
    participant Search
    participant Model
    User->>API: Ask policy question
    API->>Guard: Check content and injection
    Guard-->>API: Allow
    API->>Search: Dense query
    Search-->>API: Ranked similarities
    alt Weak match
        API-->>User: Refusal
    else Pass
        API->>Search: BM25 fusion and reranking
        Search-->>API: Top three passages
        API->>Model: Question and evidence
        Model-->>API: Draft
        API->>Guard: Sanitise
        Guard-->>API: Filtered answer
        API-->>User: Answer and sources
    end
```

### 23. Input guardrails

Sensitive content can receive a direct supportive response. Disabled support short circuits ordinary requests before injection checks. [app/support_answer.py](../../app/support_answer.py)

```mermaid
flowchart TD
    N0["Question"]
    N1{"Content action?"}
    N2["Supportive response"]
    N3["Blocked"]
    N4{"Disabled?"}
    N5["Unavailable refusal"]
    N6{"Keyword or model flag?"}
    N7["Retrieve"]
    N0 --> N1
    N1 -->|support| N2
    N1 -->|block| N3
    N1 -->|allow| N4
    N4 -->|yes| N5
    N4 -->|no| N6
    N6 -->|yes| N3
    N6 -->|no| N7
```

### 24. Output guardrails

Inspect these pattern families in the sanitiser. Retrieved IDs are attached separately so a reader can check evidence. [guardrails/output_guard.py](../../guardrails/output_guard.py)

```mermaid
flowchart TD
    N0["Generated text"]
    N1["Sanitiser"]
    N2["Contact patterns"]
    N3["Filtered answer"]
    N4["Link domain rules"]
    N5["Response"]
    N6["Source IDs"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N1 --> N4
    N4 --> N3
    N3 --> N5
    N6 --> N5
```

## Operations

### 25. FastAPI lifecycle

Lifespan runs once per app start. Prediction middleware also sees rejected prediction requests. Other routes bypass its measurements. [app/main.py](../../app/main.py)

```mermaid
flowchart TD
    N0["Uvicorn"]
    N1["Load pipelines and threshold"]
    N2["Ready"]
    N3{"Prediction POST?"}
    N4["Start timer"]
    N5{"Valid body?"}
    N6["Run handler"]
    N7["Record result"]
    N8["Send response"]
    N9["Record error"]
    N10["Other route handling"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N3 -->|yes| N4
    N4 --> N5
    N5 -->|yes| N6
    N6 --> N7
    N7 --> N8
    N5 -->|no| N9
    N9 --> N8
    N3 -->|no| N10
    N10 --> N8
```

### 26. Docker packaging

The default image can serve predictions with the included artifacts. Ordinary policy requests report unavailable support. Local Uvicorn supplied the recorded fallback evidence. [Dockerfile](../../Dockerfile)

```mermaid
flowchart TD
    N0["Python 3.12 slim"]
    N1["Workdir app"]
    N2["Copy pins"]
    N3["Install dependencies"]
    N4["Copy filtered context"]
    N5["Disable support"]
    N6["Uvicorn 8000"]
    N7["Published host port"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N3 --> N4
    N4 --> N5
    N5 --> N6
    N6 --> N7
```

### 27. Release decision

Each gate has its own reasons. With readable artifacts the combined status fails if any gate fails. [mlops/pipeline_gates.py](../../mlops/pipeline_gates.py)

```mermaid
flowchart TD
    N0["Training and pipelines"]
    N1["Data gate"]
    N2{"All pass?"}
    N3["Test predictions"]
    N4["Model gate"]
    N5["Output gate"]
    N6["Exit zero"]
    N7["Exit one"]
    N0 --> N1
    N1 --> N2
    N3 --> N4
    N4 --> N2
    N3 --> N5
    N5 --> N2
    N2 -->|yes| N6
    N2 -->|no| N7
```

### 28. Monitoring

Record a bounded latency history, a rolling cancellation rate and minimal JSON lines. The 200-request test also compares percentile calculations. [mlops/monitoring.py](../../mlops/monitoring.py)

```mermaid
flowchart TD
    N0["Timed prediction"]
    N1["Locked record"]
    N2["Six field event"]
    N3["Latency history"]
    N4["Snapshot"]
    N5{"Success?"}
    N6["Error count"]
    N7["Prediction count"]
    N8{"Cancel route?"}
    N9["Last 100 flags"]
    N0 --> N1
    N1 --> N2
    N1 --> N3
    N3 --> N4
    N1 --> N5
    N5 -->|no| N6
    N6 --> N4
    N5 -->|yes| N7
    N7 --> N4
    N5 -->|yes| N8
    N8 -->|yes| N9
    N9 --> N4
```

### 29. Drift experiment

Two comparisons share a training reference. Distance rises by four km only in the changed copy. Weather undergoes a separate shift. [mlops/drift.py](../../mlops/drift.py)

```mermaid
flowchart TD
    N0["Train"]
    N1["Reference bins"]
    N2["PSI"]
    N3["Test"]
    N4["Original comparison"]
    N5["Shift copy"]
    N6["Changed comparison"]
    N7["Numeric KS"]
    N8["Severity"]
    N9["Distance assertion"]
    N0 --> N1
    N1 --> N2
    N3 --> N4
    N4 --> N2
    N3 --> N5
    N5 --> N6
    N6 --> N2
    N4 --> N7
    N6 --> N7
    N0 --> N7
    N2 --> N8
    N7 --> N10["Report statistic and p value"]
    N8 --> N9
```

### 30. Proposed human oversight

This is a proposed operational policy. A high score calls for human attention. No endpoint cancels an order. [scripts/partE_responsible_ai.py](../../scripts/partE_responsible_ai.py)

```mermaid
flowchart TD
    N0["Risk score"]
    N1{"Below 0.62?"}
    N2["Normal processing"]
    N3{"Below 0.66?"}
    N4["Confirmation message"]
    N5["Human support call"]
    N0 --> N1
    N1 -->|yes| N2
    N1 -->|no| N3
    N3 -->|yes| N4
    N3 -->|no| N5
```

### 31. Reproduction route

Run in an isolated checkout. Verify reviewed answers before supplying ratings. Tests create local prediction records for the privacy check. [README.md](../../README.md)

```mermaid
flowchart TD
    N0["Clone and install"]
    N1["Generate"]
    N2["Audit"]
    N3["ETA"]
    N4["Cancellation"]
    N5["Neural challenger"]
    N6["Customer studies"]
    N7["Build index"]
    N8["Triage and retrieval"]
    N9["Answer evaluation"]
    N10["Review"]
    N11["API checks"]
    N12["Release gates"]
    N13["Monitoring and drift"]
    N14["Responsible AI"]
    N15["Dependency and Git checks"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N3 --> N4
    N4 --> N5
    N5 --> N6
    N6 --> N7
    N7 --> N8
    N8 --> N9
    N9 --> N10
    N10 --> N11
    N11 --> N12
    N12 --> N13
    N13 --> N14
    N14 --> N15
```

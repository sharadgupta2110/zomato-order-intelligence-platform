# Part D support assistant

## Ticket triage

Backend: Qwen/Qwen2.5-0.5B-Instruct. Both prompts used the same 100 ticket rows sampled with seed 42. The six examples were checked for exact text disjointness and correct labels. Invalid JSON or labels count as incorrect and as missed examples for the true class.

| Example text | Label |
| --- | --- |
| want to delete my account please help | account |
| food arrived after an hour this is the third time | delivery_delay |
| biryani tasted bad and smelled off please help | food_quality |
| money was deducted but order failed this is the third time | payment_failure |
| how do I get a refund for cancelled order very disappointed | refund |
| received a different dish | wrong_item |

| Prompt | Accuracy | Invalid output rate |
| --- | --- | --- |
| zero_shot | 80.00% | 0.00% |
| few_shot | 94.00% | 0.00% |

### Zero shot

| Class | Precision | Recall | Invalid outputs by true class |
| --- | --- | --- | --- |
| delivery_delay | 0.800000 | 0.888889 | 0 |
| refund | 1.000000 | 0.769231 | 0 |
| wrong_item | 0.789474 | 0.833333 | 0 |
| payment_failure | 0.696970 | 1.000000 | 0 |
| food_quality | 0.846154 | 0.733333 | 0 |
| account | 1.000000 | 0.384615 | 0 |

Confusion matrix with actual labels on rows and valid predicted labels on columns.

| Actual / predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
| --- | --- | --- | --- | --- | --- | --- |
| delivery_delay | 16 | 0 | 0 | 0 | 2 | 0 |
| refund | 0 | 10 | 0 | 3 | 0 | 0 |
| wrong_item | 3 | 0 | 15 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| food_quality | 0 | 0 | 4 | 0 | 11 | 0 |
| account | 1 | 0 | 0 | 7 | 0 | 5 |

### Few shot

| Class | Precision | Recall | Invalid outputs by true class |
| --- | --- | --- | --- |
| delivery_delay | 0.941176 | 0.888889 | 0 |
| refund | 1.000000 | 1.000000 | 0 |
| wrong_item | 1.000000 | 0.944444 | 0 |
| payment_failure | 0.821429 | 1.000000 | 0 |
| food_quality | 1.000000 | 1.000000 | 0 |
| account | 1.000000 | 0.769231 | 0 |

Confusion matrix with actual labels on rows and valid predicted labels on columns.

| Actual / predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
| --- | --- | --- | --- | --- | --- | --- |
| delivery_delay | 16 | 0 | 0 | 2 | 0 | 0 |
| refund | 0 | 13 | 0 | 0 | 0 | 0 |
| wrong_item | 1 | 0 | 17 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 15 | 0 |
| account | 0 | 0 | 0 | 3 | 0 | 10 |

Few-shot changed 18 predictions. It corrected 16 tickets and introduced 2 errors on the same sample. This comparison uses greedy decoding and these six examples.

## Policy index

The persistent Chroma cosine collection contains 18 policies. Maximum lengths are 130 raw characters and 142 indexed characters. The recursive splitter at size 300 returns one chunk per policy in both forms. Keeping each self-contained policy together preserves its conditions and outcome.

Dense backend: sentence-transformers/all-MiniLM-L6-v2 (384 dimensions). The same encoder processes policies and queries. Unit length checks use tolerance 1e-6. All retrievers consume the same document ID prefixed text. Chroma uses category metadata from the ID and cosine similarity is computed as 1 minus distance.

Refund-only query `When will I receive a refund?` with `category=RF`.

| Document | Cosine similarity |
| --- | --- |
| ZPOL-RF-01 | 0.593001 |
| ZPOL-RF-02 | 0.504328 |
| ZPOL-RF-03 | 0.395637 |

## Retrieval evaluation

BM25 extracts lowercase letter-and-digit tokens, applies length normalization and returns only positive scores. RRF uses k=60 and the two top-10 rankings. A missing rank contributes zero to MRR.

cross-encoder/ms-marco-MiniLM-L6-v2 reranks the Hybrid top 10 on CPU.

| Question | Expected | Dense | BM25 | Hybrid | Reranked |
| --- | --- | --- | --- | --- | --- |
| I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | 2 | 8 | 3 | 8 |
| How long until my cancelled order's money comes back? | ZPOL-RF-02 | 1 | 3 | 2 | 1 |
| The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| The delivery partner is not picking up calls | ZPOL-DL-02 | 5 | miss | 10 | 6 |
| UPI debited my bank but there is no order in the app | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| I want all my personal data erased | ZPOL-AC-01 | 1 | miss | 1 | 1 |
| How can I change the mobile number linked to my profile? | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| The dal was spoiled, until when can I complain? | ZPOL-QL-01 | 1 | miss | 8 | 1 |
| I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| What does ZPOL-GC-04 say? | ZPOL-GC-04 | 10 | 1 | 2 | 1 |
| Which form is used for ZF-330 disputes? | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| On which weekday do partners receive payouts? | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

| Method | Hit Rate@3 | MRR |
| --- | --- | --- |
| Dense | 0.812500 | 0.810417 |
| BM25 | 0.750000 | 0.622396 |
| Hybrid | 0.875000 | 0.743229 |
| Reranked | 0.875000 | 0.861979 |

### Retrieval failures

| Policy | Methods outside top 3 | Likely cause | Top-three retrieval or remedy |
| --- | --- | --- | --- |
| ZPOL-RF-01 | BM25, Reranked | Vocabulary mismatch. The specific paneer roll and compensated paraphrase missing items and refunds. | Dense, Hybrid |
| ZPOL-DL-01 | Dense | Vocabulary mismatch. Later than promised paraphrases exceeds the promised arrival time. | BM25, Hybrid, Reranked |

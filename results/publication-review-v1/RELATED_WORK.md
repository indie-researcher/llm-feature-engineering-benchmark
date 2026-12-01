# Related work: initial literature review

Checked 2026-12-01. This is a focused review of relevant primary publication pages and abstracts, not a systematic review or full-text replication. Do not claim first-ever results. Read the papers in full before submitting to a journal.

| Work | What it studies | Relationship to this project |
|---|---|---|
| Katz, Shin & Song (2016), [ExploreKit](https://dblp.org/rec/conf/icdm/KatzSS16.html) | Automated construction and learned selection of feature candidates. | Classical precedent for separating proposal and selection. |
| Zhang et al. (2023), [OpenFE](https://proceedings.mlr.press/v202/zhang23ay.html) | Feature boosting and two-stage pruning for incremental feature utility. | Important comparator for conditional utility and redundancy. Not implemented head-to-head here. |
| Hollmann et al. (2023), [CAAFE](https://proceedings.neurips.cc/paper_files/paper/2023/hash/8c2df4c35cdbee764ebb9e9d0acd5197-Abstract-Conference.html) | LLM-generated, context-aware feature code with iterative evaluation. | Semantic prompting is already established; this study examines blinded, grammar-constrained selection and a semantic-name contrast. |
| Han et al. (2024), [FeatLLM](https://proceedings.mlr.press/v235/han24f.html) | LLM-created features for few-shot tabular prediction. | Different data regime and feature family; not a direct benchmark comparison. |
| Lim & Yoon (2025), [Multi-level Diagnosis and Evaluation for Robust Tabular Feature Engineering with Large Language Models](https://aclanthology.org/2025.findings-emnlp.249/) | Evaluates variability and robustness of generated features across datasets. | Directly relevant to reliability; avoid claiming robustness evaluation itself is novel. |
| Abhyankar et al. (2026), [LLM-FE](https://openreview.net/forum?id=qvI35hkpOO), [project](https://scientific-discovery.github.io/llm-fe/) | Evolutionary program search with LLM proposals and data-driven feedback. | Our fixed-pool study does not test the full power of adaptive program search. |
| Barlier & Škrli (2026), [LLMs as Feature Engineers for Text-and-Tabular Prediction](https://arxiv.org/abs/2609.21894) (preprint) | Feedback-guided semantic feature extraction from text and tabular data. | Broader search and different modalities; does not establish a like-for-like comparison. |

## Defensible positioning

An empirical stress test of whether individual feature-selection advantages survive joint model fitting, baseline expansion, and practical validation gates, using fixed proposal pools and structure-matched random controls. The exact combination of anonymization, a constrained feature census, selection replay and baseline ladders is the contribution to emphasize, without asserting priority or state-of-the-art performance.

## Remaining literature task

Read the full texts, compare evaluation budgets and baseline definitions, and search for studies on random-search controls, marginal vs conditional feature utility, feature-selection bias, and benchmark contamination. The present study does not directly compare against OpenFE, CAAFE, FeatLLM or LLM-FE implementations; literature results are not comparable scores.

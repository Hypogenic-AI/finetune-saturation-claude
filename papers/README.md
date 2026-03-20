# Papers Directory

This directory contains PDFs relevant to the research project on judging saturation via finetuning size. The papers cover language model saturation, knowledge distillation, model collapse, and related scaling phenomena.

---

## Papers

### 1. Why do small language models underperform? Studying Language Model Saturation via the Softmax Bottleneck
- **File:** `2024_saturation_softmax_bottleneck.pdf`
- **Authors:** Nathan Godey, Riccardo Dellacqua, Eric de la Clergerie, Benoit Sagot
- **Year:** 2024
- **ArXiv:** [2404.07647](https://arxiv.org/abs/2404.07647)
- **Relevance:** MOST IMPORTANT. Directly studies why small LMs underperform by framing it as a saturation problem caused by the softmax bottleneck. Shows that models with fewer than ~1000 hidden dimensions adopt degenerate latent representations in late pretraining, leading to performance drops and plateaus. Provides theoretical grounding for this project.

---

### 2. Lifting the Curse of Capacity Gap in Distilling Language Models
- **File:** `2023_lifting_curse_capacity_gap.pdf`
- **Authors:** Chen Zhang, Yang Yang, Jiahao Liu, Jingang Wang, Yunsen Xian, Benyou Wang, Dawei Song
- **Year:** 2023
- **ArXiv:** [2305.12129](https://arxiv.org/abs/2305.12129)
- **Venue:** ACL 2023
- **Relevance:** Addresses the capacity gap problem in knowledge distillation — when teacher and student differ greatly in size, distillation quality degrades. Proposes MiniMoE (Mixture of Minimal Experts) to expand student capacity with minimal inference cost. Directly relevant to understanding limits of distilling large models into small ones.

---

### 3. Towards the Law of Capacity Gap in Distilling Language Models
- **File:** `2023_law_capacity_gap.pdf`
- **Authors:** Chen Zhang, Dawei Song, Zheyu Ye, Yan Gao, et al.
- **Year:** 2023
- **ArXiv:** [2311.07052](https://arxiv.org/abs/2311.07052)
- **Relevance:** Establishes an empirical "law" showing that the optimal teacher for distillation scales linearly with student scale. Demonstrates that very large teachers do not always produce better small students. Foundational for understanding distillation saturation thresholds.

---

### 4. Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes
- **File:** `2023_distilling_step_by_step.pdf`
- **Authors:** Cheng-Yu Hsieh, Chun-Liang Li, Chih-kuan Yeh, Hootan Nakhost, Yasuhisa Fujii, Alexander Ratner, Ranjay Krishna, Chen-Yu Lee, Tomas Pfister
- **Year:** 2023
- **ArXiv:** [2305.02301](https://arxiv.org/abs/2305.02301)
- **Venue:** ACL 2023
- **Relevance:** Shows that small models can exceed large teacher performance when trained on chain-of-thought rationales (not just labels). Relevant to the limits of what small models can learn from larger ones and whether the gap can be bridged with richer supervision.

---

### 5. MiniLLM: On-Policy Distillation of Large Language Models
- **File:** `2023_minillm_on_policy_distillation.pdf`
- **Authors:** Yuxian Gu, Li Dong, Furu Wei, Minlie Huang
- **Year:** 2023
- **ArXiv:** [2306.08543](https://arxiv.org/abs/2306.08543)
- **Relevance:** Proposes replacing forward KL divergence with reverse KL in LLM distillation, using on-policy optimization. Addresses the tendency of forward KL to spread probability mass in ways that hurt small student models. Key methodological contribution to understanding distillation failure modes.

---

### 6. A Tale of Tails: Model Collapse as a Change of Scaling Laws
- **File:** `2024_model_collapse_scaling_laws.pdf`
- **Authors:** Elvis Dohmatob, Yunzhen Feng, Pu Yang, Francois Charton, Julia Kempe
- **Year:** 2024
- **ArXiv:** [2402.07043](https://arxiv.org/abs/2402.07043)
- **Venue:** ICML 2024
- **Relevance:** Theorizes that model collapse from synthetic data training manifests as a change in scaling law exponents. Directly relevant to understanding how iterative distillation or training on model outputs can cause performance degradation at scale.

---

### 7. Tending Towards Stability: Convergence Challenges in Small Language Models
- **File:** `2024_stability_small_language_models.pdf`
- **Authors:** Richard Diehl Martinez, et al.
- **Year:** 2024
- **ArXiv:** [2410.11451](https://arxiv.org/abs/2410.11451)
- **Venue:** EMNLP 2024 Findings
- **Relevance:** Uses the Pythia model suite to analyze training dynamics of small vs large LMs. Finds that smaller models converge more slowly and less stably, especially when layers have low effective rank. Directly complements the softmax bottleneck saturation work.

---

### 8. Survey on Knowledge Distillation for Large Language Models: Methods, Evaluation, and Application
- **File:** `2024_survey_knowledge_distillation_llm.pdf`
- **Authors:** Xiaohan Xu, Ming Li, Chongyang Tao, Tao Shen, Reynold Cheng, Jinyang Li, Can Xu, Dacheng Tao, Tianyi Zhou
- **Year:** 2024
- **ArXiv:** [2407.01885](https://arxiv.org/abs/2407.01885)
- **Venue:** ACM TIST 2025
- **Relevance:** Comprehensive survey of KD methods for LLMs covering white-box and black-box distillation, evaluation benchmarks, and applications. Useful reference for situating this project within the broader distillation landscape.

---

### 9. DistiLLM-2: A Contrastive Approach Boosts the Distillation of LLMs
- **File:** `2025_distillm2_contrastive.pdf`
- **Authors:** Jongwoo Ko, Tianyi Chen, Sungnyun Kim, Tianyu Ding, Luming Liang, Ilya Zharkov, Se-Young Yun
- **Year:** 2025
- **ArXiv:** [2503.07067](https://arxiv.org/abs/2503.07067)
- **Venue:** ICML 2025 (Oral)
- **Relevance:** Introduces a contrastive loss that treats teacher-generated and student-generated responses differently during distillation. Achieves state-of-the-art results on instruction-following and code generation. Represents the current frontier of distillation methodology.

---

### 10. Pre-training Distillation for Large Language Models: A Design Space Exploration
- **File:** `2024_pretraining_distillation_design_space.pdf`
- **Authors:** Zhengxuan Wu, Shauli Ravfogel, Damian Alvarez-Melis, et al. (Peng, Lv, et al.)
- **Year:** 2024
- **ArXiv:** [2410.16215](https://arxiv.org/abs/2410.16215)
- **Venue:** ACL 2025
- **Relevance:** Systematically explores KD during pretraining across logits processing, loss functions, and scaling. Finds that larger students benefit more from pretraining distillation and that capacity gap limits improvements from very large teachers. Directly relevant to saturation during pretraining-phase distillation.

---

### 11. Teaching Small Language Models to Reason
- **File:** `2022_teaching_small_models_reason.pdf`
- **Authors:** Lucie Charlotte Magister, Jonathan Mallinson, Jakub Adamek, Eric Malmi, Aliaksei Severyn
- **Year:** 2022
- **ArXiv:** [2212.08410](https://arxiv.org/abs/2212.08410)
- **Venue:** ACL 2023
- **Relevance:** Early work showing that finetuning small models on chain-of-thought outputs from large models (PaLM-540B) substantially improves reasoning. Sets up the question of whether small models can absorb complex reasoning behaviors from much larger teachers, and at what point they saturate.

---

### 12. DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter
- **File:** `2019_distilbert.pdf`
- **Authors:** Victor Sanh, Lysandre Debut, Julien Chaumond, Thomas Wolf
- **Year:** 2019
- **ArXiv:** [1910.01108](https://arxiv.org/abs/1910.01108)
- **Venue:** EMC @ NeurIPS 2019
- **Relevance:** Seminal knowledge distillation paper for language models. Demonstrates 40% size reduction with 97% performance retention by distilling during pretraining. Foundational reference for all subsequent LM distillation work; establishes the baseline understanding of compression limits.

---

### 13. Reusing Overtrained Language Models Saturates Scaling
- **File:** `2025_reusing_overtrained_lm.pdf`
- **Authors:** (TBD from paper)
- **Year:** 2025
- **ArXiv:** [2510.06548](https://arxiv.org/abs/2510.06548)
- **Relevance:** Directly relevant to saturation phenomena — shows that reusing models trained beyond their compute-optimal point yields diminishing returns. Connects overtraining, saturation, and scaling laws in a way that is central to this project's thesis.

---

### 14. Scaling Laws for Neural Machine Translation
- **File:** `2021_scaling_laws_nmt.pdf`
- **Authors:** Behrooz Ghorbani, Orhan Firat, Markus Freitag, Ankur Bapna, Maxim Krikun, Xavier Garcia, Ciprian Chelba, Colin Cherry
- **Year:** 2021
- **ArXiv:** [2109.07740](https://arxiv.org/abs/2109.07740)
- **Relevance:** Establishes scaling laws specific to encoder-decoder translation models, showing that encoder and decoder size have different power law exponents. Provides empirical grounding for understanding how scaling interacts with architectural choices — relevant context for saturation in sequence-to-sequence settings.

---

### 15. Strong Model Collapse
- **File:** `2024_strong_model_collapse.pdf`
- **Authors:** Elvis Dohmatob, Yunzhen Feng, Arjun Subramonian, Julia Kempe
- **Year:** 2024
- **ArXiv:** [2410.04840](https://arxiv.org/abs/2410.04840)
- **Venue:** ICLR 2025
- **Relevance:** Proves that even a small fraction of synthetic data (as little as 1%) in training can lead to model collapse where larger datasets no longer improve performance. Establishes the "strong" form of collapse as a hard barrier — directly relevant to understanding when distillation-based training saturates or degrades.

---

## Summary Table

| # | File | Year | ArXiv ID | Topic |
|---|------|------|----------|-------|
| 1 | `2024_saturation_softmax_bottleneck.pdf` | 2024 | 2404.07647 | LM saturation, softmax bottleneck |
| 2 | `2023_lifting_curse_capacity_gap.pdf` | 2023 | 2305.12129 | Capacity gap in distillation |
| 3 | `2023_law_capacity_gap.pdf` | 2023 | 2311.07052 | Law of capacity gap |
| 4 | `2023_distilling_step_by_step.pdf` | 2023 | 2305.02301 | Chain-of-thought distillation |
| 5 | `2023_minillm_on_policy_distillation.pdf` | 2023 | 2306.08543 | On-policy LLM distillation |
| 6 | `2024_model_collapse_scaling_laws.pdf` | 2024 | 2402.07043 | Model collapse + scaling laws |
| 7 | `2024_stability_small_language_models.pdf` | 2024 | 2410.11451 | Small LM convergence |
| 8 | `2024_survey_knowledge_distillation_llm.pdf` | 2024 | 2407.01885 | KD survey for LLMs |
| 9 | `2025_distillm2_contrastive.pdf` | 2025 | 2503.07067 | Contrastive LLM distillation |
| 10 | `2024_pretraining_distillation_design_space.pdf` | 2024 | 2410.16215 | Pretraining distillation |
| 11 | `2022_teaching_small_models_reason.pdf` | 2022 | 2212.08410 | Reasoning distillation |
| 12 | `2019_distilbert.pdf` | 2019 | 1910.01108 | DistilBERT (foundational) |
| 13 | `2025_reusing_overtrained_lm.pdf` | 2025 | 2510.06548 | Overtraining saturation |
| 14 | `2021_scaling_laws_nmt.pdf` | 2021 | 2109.07740 | Scaling laws for NMT |
| 15 | `2024_strong_model_collapse.pdf` | 2024 | 2410.04840 | Strong model collapse |

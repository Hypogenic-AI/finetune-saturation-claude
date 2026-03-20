# Resources Catalog

## Summary

This document catalogs all resources gathered for the research project "Judging Saturation Via Finetuning Size." The hypothesis proposes that LLM saturation can be measured by finding the smallest student model that achieves a perplexity/accuracy threshold when finetuned on a teacher's tokens.

---

## Papers

Total papers downloaded: 15

| # | Title | Authors | Year | File | Key Info |
|---|-------|---------|------|------|----------|
| 1 | Why Do Small LMs Underperform? Studying LM Saturation via the Softmax Bottleneck | Godey et al. | 2024 | papers/2024_saturation_softmax_bottleneck.pdf | **CORE** — Defines saturation, rank<1000 bottleneck |
| 2 | Tending Towards Stability: Convergence Challenges in Small LMs | Diehl Martinez et al. | 2024 | papers/2024_stability_small_language_models.pdf | CKA convergence analysis, PER metric |
| 3 | Lifting the Curse of Capacity Gap in Distilling LMs | Zhang et al. | 2023 | papers/2023_lifting_curse_capacity_gap.pdf | Capacity gap theory, MiniMoE |
| 4 | Towards the Law of Capacity Gap in Distilling LMs | Zhang et al. | 2023 | papers/2023_law_capacity_gap.pdf | Empirical scaling laws for capacity gap |
| 5 | MiniLLM: On-Policy Distillation of LLMs | Gu et al. | 2023 | papers/2023_minillm_on_policy_distillation.pdf | Reverse KLD distillation, 120M–13B |
| 6 | Distilling Step-by-Step | Hsieh et al. | 2023 | papers/2023_distilling_step_by_step.pdf | Rationale-augmented distillation |
| 7 | Teaching Small Language Models to Reason | Magister et al. | 2022 | papers/2022_teaching_small_models_reason.pdf | CoT distillation |
| 8 | DistilBERT | Sanh et al. | 2019 | papers/2019_distilbert.pdf | Seminal LM distillation |
| 9 | A Tale of Tails: Model Collapse as a Change of Scaling Laws | Shumailov et al. | 2024 | papers/2024_model_collapse_scaling_laws.pdf | Model collapse theory |
| 10 | Strong Model Collapse | Dohmatob et al. | 2024 | papers/2024_strong_model_collapse.pdf | Formal collapse conditions |
| 11 | Survey on KD for LLMs | Xu et al. | 2024 | papers/2024_survey_knowledge_distillation_llm.pdf | Comprehensive KD survey |
| 12 | DistiLLM-2 | Ko et al. | 2025 | papers/2025_distillm2_contrastive.pdf | Contrastive distillation |
| 13 | Pre-training Distillation Design Space | Various | 2024 | papers/2024_pretraining_distillation_design_space.pdf | Design space exploration |
| 14 | Reusing Overtrained LMs Saturates Scaling | Various | 2025 | papers/2025_reusing_overtrained_lm.pdf | Scaling saturation |
| 15 | Scaling Laws for NMT | Ghorbani et al. | 2021 | papers/2021_scaling_laws_nmt.pdf | General scaling laws |

See papers/README.md for detailed descriptions.

---

## Datasets

Total datasets documented: 7 (download instructions in datasets/README.md)

| Name | Source | Size | Task | Notes |
|------|--------|------|------|-------|
| The Pile | EleutherAI/pile | 825 GiB | Perplexity eval (in-domain for Pythia) | Use `monology/pile-uncopyrighted` for accessible subset |
| WikiText-103/2 | Salesforce/wikitext | ~644 MB | Standard perplexity benchmark | Primary evaluation dataset |
| LAMBADA | EleutherAI/lambada_openai | 7.3 MB | Word prediction | Sensitive to saturation (shown in Godey 2024) |
| Dolly-15K | databricks/databricks-dolly-15k | ~3 MB | Instruction finetuning | For generating teacher outputs |
| Alpaca | tatsu-lab/alpaca | ~12 MB | Instruction finetuning | Alternative instruction dataset |
| TinyStories | roneneldan/TinyStories | ~1 GB | Simplified feature testing | Good for testing "simplified" saturation |
| C4 | allenai/c4 | Multi-TB | Out-of-domain perplexity | Alternative general corpus |

See datasets/README.md for download instructions and loading code.

---

## Code Repositories

Total repositories cloned: 4

| Name | URL | Purpose | Location | Notes |
|------|-----|---------|----------|-------|
| Pythia | github.com/EleutherAI/pythia | Model suite (14M–12B) with intermediate checkpoints | code/pythia/ | Primary teacher/student models |
| LMOps (MiniLLM) | github.com/microsoft/LMOps | On-policy reverse KLD distillation | code/LMOps/ | Key distillation framework |
| MiniMoE | github.com/GeneZC/MiniMoE | MoE-augmented distillation for capacity gap | code/MiniMoE/ | Capacity gap lifting |
| pretraining-playground | github.com/rdiehlmartinez/pretraining-playground | CKA convergence analysis of Pythia | code/pretraining-playground/ | Convergence/stability analysis tools |

See code/README.md for detailed descriptions.

---

## Resource Gathering Notes

### Search Strategy
1. Used paper-finder service with multiple query formulations covering: model saturation, knowledge distillation, softmax bottleneck, capacity gap, model collapse, and scaling laws
2. Prioritized papers with relevance score ≥ 2 from search results
3. Cross-referenced citations from the core saturation paper (Godey et al., 2024)
4. Searched for code repositories mentioned in papers

### Selection Criteria
- Papers directly studying LM saturation or the capacity gap phenomenon
- Distillation methods applicable to generative LLMs (not just BERT-style)
- Work using Pythia or GPT-2 model families (for compatibility)
- Recent work (2022-2025) for state-of-the-art methods

### Challenges Encountered
- The Pile dataset has copyright restrictions; the `monology/pile-uncopyrighted` subset is recommended
- No existing work directly tests the hypothesis of "judging saturation via finetuning size" — this is a novel contribution
- The Pythia checkpoints are the only comprehensive intermediate checkpoint release, limiting analysis to one model family

### Gaps and Workarounds
- No persona-specific saturation datasets exist — suggest using style-transfer or persona-conditioned generation
- No systematic sweep of student sizes in existing literature — this is the core experiment to run
- Limited work on measuring "simplified features" quantitatively — suggest using distribution entropy or mode count

---

## Recommendations for Experiment Design

### 1. Primary Dataset(s)
- **WikiText-103** for perplexity evaluation (standard, well-calibrated)
- **LAMBADA** for accuracy evaluation (specifically sensitive to saturation)
- **Dolly-15K** for generating teacher instruction-following outputs

### 2. Primary Models
- **Pythia suite** as both teacher (1.4B, 2.8B, 6.9B, 12B) and students (14M, 31M, 70M, 160M, 410M, 1B, 1.4B)
- Same tokenizer, same architecture family, same training data = cleanest comparison

### 3. Experimental Flow
1. Select teacher models of varying sizes (and thus varying saturation levels)
2. Generate text from each teacher on a fixed prompt set (e.g., Dolly-15K prompts)
3. Finetune student models of varying sizes on teacher-generated text
4. Measure student perplexity on WikiText-103 and accuracy on LAMBADA
5. Find the smallest student that achieves a threshold (e.g., perplexity < X or accuracy > Y)
6. Plot "minimum student size" vs. "teacher characteristics" to validate the hypothesis

### 4. Key Metrics
- **Perplexity** on held-out evaluation (primary)
- **LAMBADA accuracy** (secondary, saturation-sensitive)
- **Singular value entropy** of student LM head (diagnostic)
- **CKA convergence** of student layers during finetuning (diagnostic)

### 5. Code to Adapt/Reuse
- **Pythia model loading**: Use HuggingFace `transformers` library directly
- **MiniLLM distillation framework**: Adapt for our teacher→student finetuning
- **pretraining-playground**: Adapt CKA analysis for finetuning dynamics
- **lm-evaluation-harness**: For standardized evaluation (LAMBADA, etc.)

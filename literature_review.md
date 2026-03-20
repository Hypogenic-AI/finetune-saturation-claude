# Literature Review: Judging Saturation Via Finetuning Size

## Research Area Overview

This literature review synthesizes findings from three interconnected research areas relevant to the hypothesis that LLM saturation can be judged by the smallest student model that achieves a perplexity/accuracy threshold when finetuned on the teacher's tokens:

1. **Language Model Saturation** — the phenomenon where small LMs suffer performance degradation during late pretraining
2. **Knowledge Distillation for LLMs** — techniques for transferring knowledge from large to small models
3. **Capacity Gap and Model Scaling** — understanding how model size affects learning capacity and distillation effectiveness

---

## Key Papers

### 1. Why Do Small Language Models Underperform? Studying LM Saturation via the Softmax Bottleneck
- **Authors**: Godey, de la Clergerie, Sagot (2024)
- **arXiv**: 2404.07647
- **Key Contribution**: Provides the first formal characterization of LM saturation, linking it to the softmax bottleneck phenomenon.
- **Methodology**:
  - Analyzed Pythia model suite (14M–6.9B) checkpoints during training
  - Measured cross-entropy loss on The Pile across training steps
  - Tracked anisotropy (average cosine-similarity) and singular value distributions of LM heads
  - Trained rank-constrained heads on frozen pretrained models to measure the effect of head rank on performance
  - Estimated inherent dimensionality of natural language using 5-gram models on multiple datasets
- **Key Findings**:
  - Models ≤410M parameters exhibit saturation: loss increases after reaching a minimum during training
  - Saturation correlates with last-layer anisotropy explosion and singular value distribution collapse
  - Performance noticeably drops when LM head rank < 1000, regardless of model size
  - The contextual probability distribution has high intrinsic rank (~10,000-15,000 for negligible W-error)
  - Smaller models' hidden dimensions (128-768) cannot represent this high-rank distribution
- **Datasets Used**: The Pile, WikiText, IMDb, LAMBADA
- **Code Available**: No public repository
- **Relevance**: **CRITICAL** — This paper defines the saturation phenomenon our hypothesis aims to measure. The finding that rank < 1000 creates a bottleneck directly informs what "smallest model S" means in our hypothesis.

### 2. Tending Towards Stability: Convergence Challenges in Small Language Models
- **Authors**: Diehl Martinez, Lesci, Buttery (2024)
- **arXiv**: 2410.11451
- **Key Contribution**: Provides orthogonal analysis of saturation through training dynamics and layer convergence.
- **Methodology**:
  - Used Centered Kernel Alignment (CKA) to measure similarity of layer activations across training checkpoints
  - Introduced Proportional Effective Rank (PER) to compare effective rank across model sizes
  - Analyzed Pythia models from 70M to 2.8B parameters
- **Key Findings**:
  - Larger models (2.8B) stabilize within the first 20% of training; smaller models (160M) remain unstable throughout
  - Earlier layers converge faster regardless of model size
  - Parameters of larger models proportionally span more dimensions (higher PER)
  - Strong correlation between layer convergence and effective rank of parameters
- **Code Available**: Yes — github.com/rdiehlmartinez/pretraining-playground
- **Relevance**: **HIGH** — Provides methodology for measuring model stability/convergence that could serve as an alternative metric for saturation beyond perplexity.

### 3. Lifting the Curse of Capacity Gap in Distilling Language Models
- **Authors**: Zhang et al. (2023)
- **arXiv**: 2305.12129
- **Key Contribution**: Formalizes the "curse of capacity gap" — larger teachers can produce worse students when the gap is large.
- **Methodology**:
  - Provides theoretical justification via VC dimension theory and generalized distillation theory
  - Proposes MiniMoE: mixture of minimal experts to increase student capacity without inference cost
  - Evaluates on GLUE and CoNLL benchmarks
- **Key Findings**:
  - Demonstrated the capacity gap curse in LM distillation (Table 1: BERTlarge→small performs worse than BERTbase→small)
  - The student risk bound involves a tradeoff: larger teacher reduces ε_T (approximation error) but increases ε_G (gap error)
  - MiniMoE with ~50× compression preserves ~95% of teacher's GLUE score
- **Code Available**: Yes — github.com/GeneZC/MiniMoE
- **Relevance**: **HIGH** — The capacity gap theory directly supports our hypothesis: there exists a minimum student size below which finetuning on teacher tokens fails, and this minimum relates to teacher complexity.

### 4. Towards the Law of Capacity Gap in Distilling Language Models
- **Authors**: Zhang et al. (2023)
- **arXiv**: 2311.07052
- **Key Contribution**: Extends capacity gap analysis with empirical laws relating teacher size, student size, and distillation performance.
- **Relevance**: **HIGH** — Provides empirical scaling relationships directly relevant to finding the "smallest S" in our hypothesis.

### 5. MiniLLM: On-Policy Distillation of Large Language Models
- **Authors**: Gu, Dong, Wei, Huang (2023)
- **arXiv**: 2306.08543
- **Key Contribution**: Proposes reverse KLD for distilling generative LLMs, showing it's more suitable than forward KLD.
- **Methodology**:
  - Replaces forward KL[p||q] with reverse KL[q||p] for distillation
  - Uses on-policy optimization with policy gradient
  - Tests across GPT-2 (125M-1.5B), GPT-J (6B), OPT (1.3B-13B)
- **Key Findings**:
  - Reverse KLD causes mode-seeking behavior — student focuses on teacher's major modes
  - Scales from 120M to 13B parameters
  - Consistently outperforms sequence-level KD baselines
- **Code Available**: Yes — github.com/microsoft/LMOps/tree/main/minillm
- **Relevance**: **HIGH** — Provides the distillation methodology needed for finetuning student S on teacher T's outputs. The mode-seeking property of reverse KLD aligns with detecting "simplified features."

### 6. Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes
- **Authors**: Hsieh et al. (2023)
- **arXiv**: 2305.02301
- **Key Contribution**: Shows small models can outperform large ones with rationale-augmented distillation.
- **Relevance**: **MEDIUM** — Demonstrates that distillation effectiveness depends on what knowledge is transferred, not just model size.

### 7. Teaching Small Language Models to Reason
- **Authors**: Magister et al. (2022)
- **arXiv**: 2212.08410
- **Key Contribution**: Chain-of-thought distillation from large to small models.
- **Relevance**: **MEDIUM** — Shows that reasoning capabilities have different capacity requirements than surface features.

### 8. DistilBERT: A Distilled Version of BERT
- **Authors**: Sanh et al. (2019)
- **arXiv**: 1910.01108
- **Key Contribution**: Seminal work on language model distillation.
- **Relevance**: **MEDIUM** — Baseline reference for distillation approaches.

### 9. A Tale of Tails: Model Collapse as a Change of Scaling Laws
- **Authors**: Shumailov et al. (2024)
- **arXiv**: 2402.07043
- **Key Contribution**: Shows training on model-generated data causes model collapse — tail distributions are lost.
- **Relevance**: **HIGH** — If teacher T is "saturated" with simplified features, its outputs may exhibit collapsed distributions. A student trained on these outputs might achieve low perplexity precisely because the distribution is simpler (fewer tails). This directly connects to our hypothesis.

### 10. Strong Model Collapse
- **Authors**: Dohmatob et al. (2024)
- **arXiv**: 2410.04840
- **Key Contribution**: Formalizes conditions under which model collapse is unavoidable.
- **Relevance**: **MEDIUM** — Provides theoretical framework for understanding when generated data loses diversity.

### 11. Survey on Knowledge Distillation for Large Language Models
- **Authors**: Xu et al. (2024)
- **arXiv**: 2407.01885
- **Key Contribution**: Comprehensive survey of KD methods for LLMs.
- **Relevance**: **MEDIUM** — Reference for selecting appropriate distillation methods.

### 12. DistiLLM-2: A Contrastive Approach Boosts the Distillation of LLMs
- **Authors**: Ko et al. (2025)
- **arXiv**: 2503.07067
- **Relevance**: **LOW** — Recent improvement to distillation, useful as a baseline comparison.

### 13. Pre-training Distillation for Large Language Models: A Design Space Exploration
- **Authors**: Various (2024)
- **arXiv**: 2410.16215
- **Relevance**: **MEDIUM** — Explores design choices in pre-training distillation that inform experimental setup.

### 14. Reusing Overtrained Language Models Saturates Scaling
- **Authors**: Various (2025)
- **arXiv**: 2510.06548
- **Relevance**: **MEDIUM** — Studies scaling saturation from a different angle (reuse vs. fresh training).

### 15. Scaling Laws for Neural Machine Translation
- **Authors**: Ghorbani et al. (2021)
- **arXiv**: 2109.07740
- **Relevance**: **LOW** — General scaling laws reference.

---

## Common Methodologies

### Measuring Saturation
- **Perplexity/Cross-entropy tracking** across training checkpoints (Godey et al., 2024)
- **Singular value analysis** of LM head weight matrices (Godey et al., 2024)
- **CKA similarity** of layer activations across checkpoints (Diehl Martinez et al., 2024)
- **Proportional Effective Rank (PER)** of parameters (Diehl Martinez et al., 2024)
- **Anisotropy measurement** via average cosine-similarity (Godey et al., 2024)

### Knowledge Distillation Approaches
- **Word-level KD**: Forward KLD on token distributions (Hinton et al., 2015)
- **Sequence-level KD**: Student trained on teacher-generated sequences (Kim & Rush, 2016)
- **Reverse KLD**: Mode-seeking distillation (MiniLLM, Gu et al., 2023)
- **MoE-augmented students**: Capacity expansion without compute increase (MiniMoE, Zhang et al., 2023)

### Evaluation
- Perplexity on held-out corpora (WikiText, The Pile, LAMBADA)
- Zero-shot/few-shot benchmarks (MMLU, HellaSwag, ARC)
- GPT-4 evaluation for generation quality
- Rouge-L for summarization/generation tasks

---

## Standard Baselines
- **Pythia suite** (14M to 12B): Primary model family with public intermediate checkpoints
- **GPT-2 family** (124M to 1.5B): Widely used for distillation experiments
- **OPT family** (125M to 66B): Facebook's open models
- **Sequence-level KD (SeqKD)**: Standard distillation baseline
- **Forward KLD word-level KD**: Standard token-level distillation

---

## Datasets in the Literature
- **The Pile** (Gao et al., 2020): Used in Pythia pretraining, 800GB diverse text — Papers: Godey 2024, Diehl Martinez 2024
- **WikiText** (Merity et al., 2016): Standard perplexity benchmark — Papers: Godey 2024
- **LAMBADA** (Paperno et al., 2016): Word prediction requiring broad context — Papers: Godey 2024 (Pythia evaluation)
- **GLUE** (Wang et al., 2019): NLU benchmark — Papers: Zhang 2023 (MiniMoE)
- **Dolly-15K / Alpaca**: Instruction-following datasets — Papers: MiniLLM (Gu et al., 2023)

---

## Gaps and Opportunities

1. **No direct measurement of "saturation via finetuning size"**: Existing work measures saturation during pretraining or via spectral analysis, but no one has proposed using the minimum distillable student size as a saturation metric.

2. **Capacity gap theory supports the hypothesis**: The theoretical framework from Zhang et al. (2023) shows that the capacity gap creates a bound on student performance. If the teacher's distribution is "simplified" (saturated), a smaller student should suffice — this is exactly our hypothesis.

3. **Model collapse connection**: If a teacher is saturated with simplified features, its output distribution has fewer modes (as per model collapse literature). A smaller student should be able to capture this simpler distribution, achieving low perplexity with fewer parameters.

4. **Missing: persona/style saturation studies**: While saturation has been studied for general language modeling, no work has examined how persona attributes or specific stylistic features affect the saturation point.

5. **Missing: systematic sweep across student sizes**: Most distillation papers test 2-4 student sizes. A systematic sweep (e.g., 14M, 31M, 70M, 160M, 410M, 1B, 1.4B) would be needed to find the exact threshold.

---

## Recommendations for Our Experiment

### Recommended Datasets
1. **WikiText-103/WikiText-2** — Standard perplexity evaluation, well-established baselines
2. **LAMBADA** — Word prediction benchmark specifically sensitive to saturation (shown in Godey 2024)
3. **The Pile (subset)** — In-domain evaluation for Pythia models
4. **Dolly-15K** — Instruction-following for finetuning experiments
5. **TinyStories** — Could serve as a "simplified" corpus to test simplified-feature saturation

### Recommended Models
1. **Pythia suite** (EleutherAI) as both teacher and student: provides the widest range of sizes (14M–12B) with the same architecture and training data
2. **GPT-2 family** as an alternative suite with different sizes

### Recommended Baselines
1. **Sequence-level KD (SeqKD)** — Generate teacher outputs, train student on them
2. **Word-level KD (forward KLD)** — Standard token-level distillation
3. **Direct finetuning** — Train student directly on teacher's generated text (most aligned with hypothesis)

### Recommended Metrics
1. **Perplexity** on held-out evaluation sets — primary metric matching hypothesis
2. **Cross-entropy loss** — more granular than perplexity
3. **Accuracy on LAMBADA** — sensitive to saturation effects
4. **Singular value entropy** of student LM head — to detect if student also saturates

### Methodological Considerations
- Use Pythia models as both teachers and students to control for architecture differences
- Generate teacher outputs on a fixed corpus and finetune students of varying sizes
- Measure the "perplexity threshold crossing point" as a function of student size
- Compare results across different teacher sizes (more vs. less saturated teachers)
- Consider both "simplified" (persona-conditioned) and "natural" teacher outputs
- The softmax bottleneck suggests d < 1000 as a critical boundary; design student sizes accordingly

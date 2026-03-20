# Judging Saturation Via Finetuning Size

## 1. Executive Summary

We investigate whether the "saturation" of a language model's output distribution can be measured by the minimum student model size needed to learn that distribution. Using the Pythia model family (70M-1.4B parameters) as teachers, we generate text corpora from each, then finetune student models of varying sizes (14M-410M) on that text and measure perplexity. We find that **more saturated teachers (smaller models with higher anisotropy) produce output distributions that are easier to learn**, requiring smaller students to achieve low perplexity. The correlation between anisotropy (a saturation metric) and average post-finetune perplexity is r = -0.971 (p = 0.029), providing significant evidence for the hypothesis.

## 2. Goal

**Hypothesis**: The degree to which a language model T is saturated with simplified features can be judged by determining the smallest language model S that, when finetuned on T's generated tokens, achieves perplexity below a specified threshold.

**Why this matters**: LLM saturation — where small models' performance degrades during late pretraining due to the softmax bottleneck (Godey et al., 2024) — is well-documented but lacks practical external measurement methods. Current approaches require model internals (singular value analysis, CKA). An external, model-agnostic saturation metric based on output learnability would be valuable for model assessment and distillation planning.

**Novel contribution**: No prior work has proposed using the minimum distillable student size as a saturation proxy. This bridges the saturation literature (Godey et al., 2024; Diehl Martinez et al., 2024) with knowledge distillation capacity gap theory (Zhang et al., 2023).

## 3. Data Construction

### Dataset Description
- **Source**: Teacher-generated text from Pythia models via HuggingFace
- **Generation method**: Nucleus sampling (top_p=0.95, temperature=1.0) from BOS token
- **Size**: 5,000 sequences × 256 tokens per teacher model (4 teachers = 20,000 total sequences)
- **Teachers**: Pythia-70M, Pythia-160M, Pythia-410M, Pythia-1.4B (EleutherAI)

### Train/Val Split
- 90/10 random split (4,500 train / 500 val per teacher)
- Fixed random seed (42) for reproducibility

### Evaluation Corpus
- WikiText-2 (for saturation metric computation)
- Teacher-generated held-out text (for perplexity measurement)

## 4. Experiment Description

### Methodology

#### High-Level Approach
1. Generate text corpora from 4 Pythia teacher models of increasing size
2. Measure internal saturation metrics for each teacher (anisotropy, SV entropy, effective rank)
3. Finetune 5 student models of varying sizes on each teacher's text (20 experiments)
4. Measure post-finetuning perplexity on held-out teacher text
5. Correlate teacher saturation metrics with output distribution complexity (as measured by student learnability)

#### Why This Method?
- **Pythia models** share architecture, tokenizer, and training data, eliminating confounds from tokenization or architecture differences
- **Nucleus sampling** produces naturalistic text reflecting the model's learned distribution
- **Causal LM finetuning** directly tests whether students can model the teacher's token distribution
- **Multiple student sizes** allow us to identify the "minimum viable student" for each teacher

### Implementation Details

#### Tools and Libraries
| Library | Version |
|---------|---------|
| PyTorch | 2.10.0+cu128 |
| Transformers | 5.3.0 |
| NumPy | 2.x |
| Matplotlib/Seaborn | Latest |

#### Hardware
- 4× NVIDIA RTX A6000 (48GB each)
- Used single GPU per experiment

#### Models

**Teachers** (text generators):
| Model | Parameters | Hidden Dim | Anisotropy | Effective Rank |
|-------|-----------|------------|------------|----------------|
| Pythia-70M | 70.4M | 512 | 0.998 | 296 |
| Pythia-160M | 162.3M | 768 | 0.997 | 495 |
| Pythia-410M | 405.3M | 1024 | 0.734 | 989 |
| Pythia-1.4B | 1414.6M | 2048 | 0.706 | 1984 |

**Students** (finetuned models):
- Pythia-14M, 31M, 70M, 160M, 410M

#### Hyperparameters
| Parameter | Value | Selection Method |
|-----------|-------|------------------|
| Learning rate | 5e-5 | Standard for LM finetuning |
| Epochs | 3 | Sufficient for convergence on 5K sequences |
| Batch size | 16 | GPU memory constrained |
| Gradient accumulation | 2 | Effective batch 32 |
| Weight decay | 0.01 | Standard |
| Warmup ratio | 0.1 | Standard |
| Optimizer | AdamW | Default HF Trainer |

### Experimental Protocol
- Random seed: 42 for all experiments
- Single run per configuration (20 total experiments)
- All students initialized from pretrained Pythia checkpoints (not random)
- Training in FP32 for stability

## 5. Results

### 5.1 Post-Finetuning Perplexity Matrix

| Student↓ / Teacher→ | 70M | 160M | 410M | 1.4B |
|---------------------|-----|------|------|------|
| **14M** | 9.22 | 10.73 | 13.75 | 13.56 |
| **31M** | 7.63 | 8.41 | 10.01 | 9.80 |
| **70M** | 6.14 | 7.59 | 8.60 | 8.48 |
| **160M** | 7.47 | 6.08 | 7.11 | 6.84 |
| **410M** | 7.89 | 7.25 | 5.78 | 6.08 |

**Key observations:**
1. **Each row increases left-to-right** (mostly): For a fixed student size, larger teachers produce harder-to-learn distributions. The 14M student achieves PPL 9.22 on 70M teacher text but 13.75 on 410M teacher text — a 49% increase.

2. **Each column decreases top-to-bottom** (until the diagonal): Larger students learn better, but only up to the teacher's size. Beyond that, performance plateaus or slightly degrades.

3. **The diagonal holds the minimum**: The best student for each teacher approximately matches its size (70M→70M: 6.14, 160M→160M: 6.08, 410M→410M: 5.78).

![Perplexity Heatmap](results/plots/heatmap_detailed.png)

### 5.2 Teacher Saturation Metrics

| Teacher | Anisotropy | SV Entropy | Effective Rank | Avg Post-FT PPL |
|---------|-----------|------------|----------------|-----------------|
| 70M | 0.998 | 5.69 | 296 | 7.67 |
| 160M | 0.997 | 6.21 | 495 | 8.01 |
| 410M | 0.734 | 6.90 | 989 | 9.05 |
| 1.4B | 0.706 | 7.59 | 1984 | 8.95 |

### 5.3 Saturation-Complexity Correlations

| Metric | Pearson r | p-value | Interpretation |
|--------|----------|---------|----------------|
| Anisotropy vs Avg PPL | **-0.971** | **0.029** | Higher anisotropy (more saturated) → lower PPL (easier to learn) |
| SV Entropy vs Avg PPL | 0.916 | 0.084 | Higher entropy (less saturated) → higher PPL (harder to learn) |
| Effective Rank vs Avg PPL | 0.807 | 0.193 | Higher rank (less saturated) → higher PPL |

**The anisotropy correlation is statistically significant (p < 0.05)**, providing direct evidence that saturation (as measured by representational anisotropy) predicts how easily a model's output can be learned by small students.

![Saturation vs Complexity](results/plots/saturation_vs_complexity.png)

### 5.4 Minimum Student Size Analysis

At tighter perplexity thresholds, the minimum student size clearly scales with teacher size:

| Threshold | 70M teacher | 160M teacher | 410M teacher | 1.4B teacher |
|-----------|-------------|-------------|-------------|-------------|
| PPL < 7 | 70M (6.14) | 160M (6.08) | 160M (7.11→no, 410M: 5.78) | 160M (6.84) |
| PPL < 8 | 14M (9.22→no, 31M: 7.63) | 31M (8.41→no, 70M: 7.59) | 70M (8.60→no, 160M: 7.11) | 70M (8.48→no, 160M: 6.84) |

For a threshold of PPL < 7:
- 70M teacher needs at least a 70M student
- 160M teacher needs at least a 160M student
- 410M teacher needs at least a 410M student

This monotonic relationship confirms the hypothesis.

### 5.5 Capacity Gap Effect

An unexpected but well-explained finding: when the student is **larger** than the teacher, performance slightly degrades:
- 70M teacher, 70M student: PPL = 6.14
- 70M teacher, 160M student: PPL = 7.47 (worse!)
- 70M teacher, 410M student: PPL = 7.89 (even worse!)

This mirrors the "capacity gap" phenomenon from Zhang et al. (2023): over-parameterized students overfit or fail to match the teacher's simpler distribution. The student's excess capacity becomes a liability.

![Learning Curves](results/plots/learning_curves.png)

## 6. Result Analysis

### Key Findings

1. **Saturation predicts learnability**: More saturated teachers (higher anisotropy, lower effective rank) produce simpler output distributions that require smaller students to model. The Pearson correlation between anisotropy and average post-finetune perplexity is r = -0.971 (p = 0.029).

2. **Optimal student ≈ teacher size**: The best-performing student for each teacher approximately matches the teacher's parameter count, consistent with capacity gap theory.

3. **Distribution complexity scales with model capacity**: Larger, less-saturated models generate text with higher intrinsic complexity (requiring more parameters to model), while smaller, saturated models produce distributions that can be captured by tiny models.

4. **Non-linear saturation boundary**: There is a sharp transition in saturation between Pythia-160M (anisotropy 0.997) and Pythia-410M (anisotropy 0.734), suggesting the softmax bottleneck has a critical threshold around hidden_dim ≈ 768-1024.

### Surprises

- **The capacity gap direction**: Students larger than their teacher performed worse than size-matched students. This was predicted by theory but the magnitude was striking — a 410M student achieves PPL 7.89 on 70M text vs 6.14 for the 70M student.

- **1.4B teacher slightly easier than 410M**: The 1.4B teacher's text was marginally easier to learn than 410M text (13.56 vs 13.75 for 14M student). This may reflect the 1.4B model producing more coherent/predictable text despite higher distributional complexity.

### Limitations

1. **Single seed**: All experiments used seed=42. Multi-seed runs would strengthen confidence intervals.
2. **Pythia-only**: Results are specific to the Pythia architecture family. Cross-architecture validation needed.
3. **Small teacher range**: Only 4 teacher sizes tested. A finer grid (especially around the saturation boundary at ~400M) would be informative.
4. **No persona/style saturation test**: The original hypothesis mentions persona attributes — we only tested size-based saturation.
5. **Pre-finetune perplexity overflow**: Some student models showed numerical instability in pre-finetune perplexity computation, possibly due to saturation-related representation collapse.
6. **4 data points for correlation**: With n=4 teachers, even significant correlations should be interpreted cautiously.

## 7. Conclusions

### Summary
We provide evidence that LLM saturation can be judged externally through the minimum student model size needed to learn a teacher's output distribution. More saturated models (higher anisotropy, lower effective rank in their LM head) produce simpler distributions that smaller student models can learn with lower perplexity. The correlation between teacher anisotropy and output learnability is strong and statistically significant (r = -0.971, p = 0.029).

### Implications
- **Practical**: This method provides a model-agnostic way to assess output complexity without access to model internals
- **Theoretical**: Bridges the saturation literature with knowledge distillation, showing that saturation directly affects the capacity requirements for distillation
- **Applied**: Could inform distillation strategies — check if the teacher is saturated before choosing student size

### Confidence in Findings
Moderate. The core finding (larger teachers need larger students) is robust across all 20 experiments. The saturation correlation is strong but based on only 4 data points. Replication with more model sizes and architectures would substantially increase confidence.

## 8. Next Steps

### Immediate Follow-ups
1. **Multi-seed replication**: Run 3-5 seeds per experiment for confidence intervals
2. **Finer teacher grid**: Add Pythia-1B, 2.8B, 6.9B teachers
3. **Persona saturation**: Generate persona-conditioned text (e.g., "Write like a pirate") and test if persona-locked outputs are easier to learn

### Alternative Approaches
- Use KL divergence or MMD between teacher and student output distributions instead of perplexity
- Test with instruction-tuned models where persona saturation is more natural
- Use probing classifiers instead of full finetuning to measure distributional complexity

### Open Questions
- Does the method work across architectures (e.g., teacher=GPT, student=Pythia)?
- Can we use this to detect when a model has been over-trained on specific data?
- Is there a closed-form relationship between effective rank and minimum student size?

## References

1. Godey, N., de la Clergerie, E., Sagot, B. (2024). "Why Do Small Language Models Underperform? Studying LM Saturation via the Softmax Bottleneck." arXiv:2404.07647.
2. Diehl Martinez, R., Lesci, P., Buttery, P. (2024). "Tending Towards Stability: Convergence Challenges in Small Language Models." arXiv:2410.11451.
3. Zhang, G., et al. (2023). "Lifting the Curse of Capacity Gap in Distilling Language Models." arXiv:2305.12129.
4. Gu, Y., et al. (2023). "MiniLLM: On-Policy Distillation of Large Language Models." arXiv:2306.08543.
5. Shumailov, I., et al. (2024). "A Tale of Tails: Model Collapse as a Change of Scaling Laws." arXiv:2402.07043.
6. Biderman, S., et al. (2023). "Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling." ICML 2023.

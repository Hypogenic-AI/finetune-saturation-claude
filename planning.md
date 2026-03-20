# Research Plan: Judging Saturation Via Finetuning Size

## Motivation & Novelty Assessment

### Why This Research Matters
LLM saturation — where small models' performance degrades during late pretraining due to the softmax bottleneck — is a well-documented phenomenon (Godey et al., 2024). However, there is no practical method to measure how "saturated" or "simplified" a model's output distribution is post-hoc. A cheap, model-agnostic saturation metric would help practitioners decide when to scale up models and assess the complexity of model outputs.

### Gap in Existing Work
Prior work measures saturation via internal model diagnostics (anisotropy, singular values, CKA). These require access to model internals and are architecture-specific. No work has proposed using the *learnability* of a model's outputs (minimum student size for distillation) as an external saturation metric.

### Our Novel Contribution
We propose that the minimum size of a student model S that can achieve low perplexity when finetuned on teacher T's generated text serves as a proxy for the complexity/saturation of T's output distribution. Simpler (more saturated) outputs → smaller S suffices.

### Experiment Justification
- **Experiment 1 (Cross-size)**: Different teacher sizes produce outputs of different complexity. We verify that smaller teachers (more saturated per Godey et al.) require smaller students to model their outputs.
- **Experiment 2 (Saturation metrics)**: We measure internal saturation metrics (anisotropy, SV entropy) for each teacher and correlate with minimum student size.
- **Experiment 3 (Persona saturation)**: We test whether persona-conditioned generation (forcing simplified outputs) reduces the minimum student size, demonstrating the method works for detecting feature saturation.

## Research Question
Can we judge how "saturated" an LLM T is with simplified features by finding the smallest language model S that, when finetuned on T's generated tokens, achieves perplexity below a threshold?

## Hypothesis Decomposition
1. **H1**: Teacher models of different sizes produce output distributions of different complexity, measurable by the minimum student size needed to learn them.
2. **H2**: The minimum student size correlates with established saturation metrics (anisotropy, singular value entropy).
3. **H3**: Outputs conditioned on persona/simplification constraints are learnable by smaller students than unconditioned outputs.

## Proposed Methodology

### Approach
Use the Pythia model family (same architecture, tokenizer, training data) as both teachers and students. Generate text from teachers of various sizes, finetune students of various sizes on that text, and find the "minimum viable student" for each teacher.

### Models
- **Teachers**: Pythia-70M, 160M, 410M, 1.4B (range from heavily saturated to not saturated)
- **Students**: Pythia-14M, 31M, 70M, 160M, 410M

### Data
- Generate 5,000 sequences × 256 tokens from each teacher using nucleus sampling
- Evaluate on WikiText-2 (perplexity) and a held-out portion of generated text
- Use 90/10 train/val split of generated text

### Experimental Steps
1. Generate text corpora from each teacher model
2. Compute saturation metrics for each teacher (anisotropy, SV entropy of LM head)
3. Finetune each student on each teacher's corpus for 3 epochs
4. Measure validation perplexity (on teacher-generated held-out text)
5. Determine minimum student size achieving perplexity < threshold for each teacher
6. Correlate minimum student size with teacher saturation metrics

### Baselines
- Random baseline: student perplexity without finetuning (pretrained only)
- Self-distillation: student = same size as teacher

### Evaluation Metrics
- **Primary**: Validation perplexity on teacher-generated text (lower = better fit)
- **Secondary**: Cross-entropy loss curves during training
- **Diagnostic**: Anisotropy, singular value entropy of teacher LM heads

### Statistical Analysis Plan
- Spearman rank correlation between teacher saturation metrics and minimum student size
- Bootstrap confidence intervals for perplexity estimates
- Report means ± std across 3 random seeds where feasible

## Expected Outcomes
- Smaller/more saturated teachers → smaller minimum student size
- Strong positive correlation between teacher saturation and minimum student size
- Persona-conditioned outputs → even smaller minimum student size

## Timeline
- Phase 1 (Planning): Done
- Phase 2 (Setup + Generation): 30 min
- Phase 3 (Finetuning): 60-90 min
- Phase 4 (Analysis): 30 min
- Phase 5 (Documentation): 20 min

## Potential Challenges
- Teacher generation may be slow for larger models → use batched generation
- Small students may not converge → use appropriate learning rates
- 14M model may be too small for any task → document if floor effect occurs

## Success Criteria
- Clear monotonic relationship between teacher size/saturation and minimum student size
- Statistically significant correlation (p < 0.05)

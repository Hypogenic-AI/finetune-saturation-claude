# Judging Saturation Via Finetuning Size

Can we judge how "saturated" an LLM is by finding the smallest model that can learn its output distribution?

## Key Findings

- **More saturated teachers produce simpler outputs**: Pythia-70M (anisotropy=0.998) text can be learned by a 14M student at PPL 9.22, while Pythia-410M (anisotropy=0.734) text requires PPL 13.75 for the same student.
- **Saturation correlates with learnability**: Anisotropy vs. average post-finetune perplexity: Pearson r = -0.971, p = 0.029.
- **Optimal student matches teacher size**: The best student for each teacher approximately matches its parameter count (capacity gap effect).
- **Sharp saturation boundary**: Anisotropy drops from 0.997 (160M) to 0.734 (410M), suggesting a critical threshold around hidden_dim ~ 768-1024.

## How to Reproduce

```bash
# Setup
uv venv && source .venv/bin/activate
uv pip install torch transformers datasets accelerate numpy scipy matplotlib seaborn pandas tqdm

# Run experiments
python src/generate_teacher_text.py    # ~15 min, generates 5K sequences per teacher
python src/measure_saturation.py       # ~5 min, computes saturation metrics
python src/finetune_students.py        # ~45 min, finetunes 20 student-teacher pairs
python src/detailed_analysis.py        # ~1 min, creates plots and statistics
```

Requires 1x NVIDIA GPU with >=16GB VRAM.

## File Structure

```
├── REPORT.md                    # Full research report
├── planning.md                  # Experimental plan
├── src/
│   ├── generate_teacher_text.py # Text generation from teachers
│   ├── measure_saturation.py    # Saturation metric computation
│   ├── finetune_students.py     # Student finetuning experiments
│   ├── analyze_results.py       # Basic analysis
│   └── detailed_analysis.py     # Detailed analysis with plots
├── results/
│   ├── teacher_text/            # Generated text corpora
│   ├── saturation_metrics/      # Teacher saturation measurements
│   ├── finetuning/              # Per-experiment results
│   ├── plots/                   # Visualizations
│   ├── summary_statistics.json  # Consolidated results
│   └── detailed_analysis.json   # Full analysis output
├── literature_review.md         # Pre-gathered literature review
└── resources.md                 # Resource catalog
```

## Full Report

See [REPORT.md](REPORT.md) for complete methodology, results, and analysis.

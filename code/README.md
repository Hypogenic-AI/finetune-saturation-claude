# Code Repositories

This directory contains external code repositories cloned for the finetune-saturation research
project. Each sub-directory is a shallow clone (`--depth=1`) of the upstream repository.

---

## 1. pythia — EleutherAI/pythia

**Local path:** `code/pythia/`
**Upstream:** https://github.com/EleutherAI/pythia
**Paper:** [Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling](https://arxiv.org/abs/2304.01373) (ICML 2023)
**License:** Apache 2.0

### What it is

Pythia is a suite of 10 autoregressive transformer language models (14M to 12B parameters)
all trained on the same data (The Pile) in the same order. Its defining characteristics are:

- **154 intermediate checkpoints** per model (steps 0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512,
  1000, then every 1000 steps up to 143000) — enabling study of learning dynamics.
- **Identical training conditions** across all model sizes — enabling controlled scaling experiments.
- **Full reproducibility** — all models, data, and code are publicly released.

### Model sizes

| Parameters | Layers | d_model | HuggingFace |
|---|---|---|---|
| 14M | 6 | 128 | `EleutherAI/pythia-14m` |
| 31M | 6 | 256 | `EleutherAI/pythia-31m` |
| 70M | 6 | 512 | `EleutherAI/pythia-70m` |
| 160M | 12 | 768 | `EleutherAI/pythia-160m` |
| 410M | 24 | 1024 | `EleutherAI/pythia-410m` |
| 1B | 16 | 2048 | `EleutherAI/pythia-1b` |
| 1.4B | 24 | 2048 | `EleutherAI/pythia-1.4b` |
| 2.8B | 32 | 2560 | `EleutherAI/pythia-2.8b` |
| 6.9B | 32 | 4096 | `EleutherAI/pythia-6.9b` |
| 12B | 36 | 5120 | `EleutherAI/pythia-12b` |

Deduped variants available as `EleutherAI/pythia-{size}-deduped`.
Multiple random seeds (1–9) available for 14M, 31M, 70M, 160M, 410M.

### Relevance to saturation research

Pythia is the **canonical teacher model suite** for this project. Its uniform training
conditions and intermediate checkpoints allow us to:
- Use any Pythia model as the teacher T (e.g., Pythia-2.8B or Pythia-6.9B)
- Use smaller Pythia models as student S candidates (e.g., Pythia-70M, Pythia-160M)
- Study how the threshold perplexity changes across teacher sizes
- Access intermediate teacher checkpoints to study how saturation evolves during training

### Quickstart

```python
from transformers import GPTNeoXForCausalLM, AutoTokenizer

# Load a specific checkpoint (step 3000) of the 70M deduped model
model = GPTNeoXForCausalLM.from_pretrained(
    "EleutherAI/pythia-70m-deduped",
    revision="step3000",
    cache_dir="./pythia-70m-deduped/step3000",
)
tokenizer = AutoTokenizer.from_pretrained(
    "EleutherAI/pythia-70m-deduped",
    revision="step3000",
)
```

### Key files in this repo

| Path | Description |
|---|---|
| `models/` | YAML config files for training each model with GPT-NeoX |
| `utils/batch_viewer.py` | View training batches seen by any model at any step |
| `utils/unshard_memmap.py` | Merge sharded memory-mapped dataset files |
| `evals/` | Benchmark results (0-shot and 5-shot) for all models/steps |
| `case-studies/` | Code reproducing Pythia paper case studies |
| `predictable-memorization/` | Code for the memorization companion paper |
| `polypythias/` | Code for the PolyPythias multi-seed analysis |

### Citation

```bibtex
@inproceedings{biderman2023pythia,
  title={Pythia: A suite for analyzing large language models across training and scaling},
  author={Biderman, Stella and Schoelkopf, Hailey and Anthony, Quentin Gregory and others},
  booktitle={International Conference on Machine Learning},
  pages={2397--2430},
  year={2023},
  organization={PMLR}
}
```

---

## 2. LMOps (MiniLLM) — microsoft/LMOps

**Local path:** `code/LMOps/`
**MiniLLM subdirectory:** `code/LMOps/minillm/`
**Upstream:** https://github.com/microsoft/LMOps
**MiniLLM paper:** [Knowledge Distillation of Large Language Models](https://arxiv.org/abs/2306.08543) (ICLR 2024)
**License:** MIT
**HuggingFace models:** https://huggingface.co/MiniLLM

### What it is

LMOps is Microsoft's repository for large language model optimization research. The relevant
component for this project is **MiniLLM**, a knowledge distillation framework that compresses
large LLMs into smaller student models.

**Core idea:** Standard KD minimizes forward KL divergence, which causes the student to
cover all modes of the teacher (resulting in blurry, high-entropy outputs). MiniLLM instead
minimizes **reverse KL divergence** via on-policy distillation, making the student sharper
and better at mimicking the teacher's most probable outputs.

### MiniLLM pipeline

1. **SFT (Supervised Finetuning):** Finetune the student model on instruction-response data
   (Dolly, Self-Instruct, Vicuna).
2. **Distillation:** Run `train_minillm.py` — the student generates tokens from its own
   distribution while being guided by the teacher's log-probabilities.
3. **Evaluation:** Measure ROUGE-L on held-out instruction-response pairs.

### Supported teacher/student pairs

| Teacher | Student candidates |
|---|---|
| GPT-2 XL (1.5B) | GPT-2 base (117M), GPT-2 medium (345M), GPT-2 large (774M) |
| OPT-6.7B | OPT-125M, OPT-1.3B, OPT-2.7B |
| LLaMA-7B | LLaMA-{smaller variants} |

### Relevance to saturation research

MiniLLM provides a ready-made distillation framework to implement the saturation hypothesis:
- Use MiniLLM's on-policy distillation to train student models S of varying sizes on
  teacher T's token distribution.
- Replace the ROUGE-L evaluation with perplexity measurement to find the threshold student
  size that recovers teacher performance.
- The `train_minillm.py` script and `evaluate.py` are the primary entry points.

### Key files in `code/LMOps/minillm/`

| Path | Description |
|---|---|
| `train_minillm.py` | Main distillation training script |
| `finetune.py` | SFT script for initial student finetuning |
| `evaluate.py` | Evaluation script (ROUGE-L, perplexity) |
| `generate.py` | Text generation utilities |
| `scripts/gpt2/` | End-to-end scripts for GPT-2 teacher/student experiments |
| `scripts/opt/` | Scripts for OPT experiments |
| `scripts/llama/` | Scripts for LLaMA experiments |
| `install.sh` | Dependency installation script |

### Installation

```bash
cd code/LMOps/minillm
bash install.sh
# or manually:
pip install git+https://github.com/t1101675/transformers@minillm
pip install torch deepspeed numerize rouge-score torchtyping rich accelerate datasets peft
```

### Data download (MiniLLM processed Dolly)

```bash
huggingface-cli download MiniLLM/dolly-processed \
  --repo-type dataset \
  --local-dir code/LMOps/minillm/processed_data/dolly/
```

### Citation

```bibtex
@article{gu2024minillm,
  title={MiniLLM: Knowledge Distillation of Large Language Models},
  author={Gu, Yuxian and Dong, Li and Wei, Furu and Huang, Minlie},
  journal={ICLR},
  year={2024}
}
```

---

## 3. MiniMoE — GeneZC/MiniMoE

**Local path:** `code/MiniMoE/`
**Upstream:** https://github.com/GeneZC/MiniMoE
**Paper:** [Lifting the Curse of Capacity Gap in Distilling Language Models](https://arxiv.org/abs/2305.12129) (ACL 2023)
**License:** Apache 2.0

### What it is

MiniMoE addresses the **capacity gap problem** in knowledge distillation: when the size
difference between teacher and student is large, the student fails to adequately learn from
the teacher even with KD. This is directly analogous to the saturation hypothesis — if the
student is too small, it cannot absorb the teacher's feature distribution regardless of
finetuning.

**Core idea:** Rather than using a Teacher Assistant (TA) intermediate model, MiniMoE augments
the student with a small **Mixture of Experts (MoE)** layer that adds parameters but almost no
inference cost. This extra capacity lets the student bridge the gap to a larger teacher.

**Key result:** With up to 50x compression, MiniMoE preserves 95% of the teacher's GLUE score
— far outperforming standard KD at large capacity gaps.

### Supported architectures

- BERT (bert-base-uncased, bert-large-uncased, bert-base-chinese)
- RoBERTa
- MegatronBERT (for very large teachers, Appendix F)

### Variants

| Variant | Description |
|---|---|
| MiniLLM | Standard attention-distillation baseline |
| MiniLM w/ TA | Uses Teacher Assistant intermediate model |
| MiniMoE | MoE-augmented student (main contribution) |
| Sparse MiniLM | Structured pruning + distillation |
| Once-for-all MiniLM | Produces multiple student sizes in one training run |

### Relevance to saturation research

MiniMoE provides the theoretical and empirical framing for the capacity gap phenomenon that
motivates the saturation hypothesis. Specifically:
- It demonstrates that below a critical student size, distillation quality degrades sharply.
- The capacity gap threshold directly corresponds to the "saturation threshold" in our hypothesis.
- MiniMoE's scripts can be adapted to measure perplexity vs. student size curves.

### Key files

| Path | Description |
|---|---|
| `run_distillation_*.py` | Main distillation training entry points |
| `models/bert_minimoe.py` | MiniMoE architecture implementation |
| `scripts/moebert_minilm_3L_384H_1,4E.sh` | Example MiniMoE distillation script |
| `scripts/bert_minilm_*.sh` | Baseline MiniLM distillation scripts |
| `scripts/bert_sparse.sh` | Sparse distillation script |

### Installation

```bash
pip install crc32 pytorch numpy transformers
```

### Pre-trained checkpoints (HuggingFace)

```python
from transformers import AutoModel

# MiniMoE 3-layer student from bert-base teacher
model = AutoModel.from_pretrained("GeneZC/bert-base-minimoe-3L-384H")

# MiniLM baseline (no MoE)
model = AutoModel.from_pretrained("GeneZC/bert-base-minilm-3L-384H")
```

### Citation

```bibtex
@inproceedings{zhang2023minimoe,
  title={Lifting the Curse of Capacity Gap in Distilling Language Models},
  author={Zhang, Chen and Yang, Yang and Liu, Jiahao and Wang, Jingang and Xian, Yunsen
          and Wang, Benyou and Song, Dawei},
  booktitle={ACL},
  year={2023}
}
```

---

## 4. pretraining-playground — rdiehlmartinez/pretraining-playground

**Local path:** `code/pretraining-playground/`
**Upstream:** https://github.com/rdiehlmartinez/pretraining-playground
**Paper:** [Tending Towards Stability: Convergence Challenges in Small Language Models](https://aclanthology.org/2024.findings-emnlp.187/) (EMNLP Findings 2024)
**License:** MIT

### What it is

pretraining-playground is a research toolkit for analyzing the **learning trajectories** of
Pythia language models across training steps and model sizes. It extracts learning-dynamic
metrics from Pythia checkpoints and stores them as a meta-dataset on HuggingFace.

**Core functionality:**
- `checkpoint_metric_extractor.py` — extracts metrics (loss, gradient norms, weight statistics,
  representation similarity) from each of Pythia's 154 checkpoints per model size.
- `checkpoint_metric_computation.py` — computes derived metrics, notably CKA
  (Centered Kernel Alignment) scores between layer representations at different training steps.
- Results are uploaded to [HuggingFace/pretraining-playground](https://huggingface.co/pretraining-playground).
- Jupyter notebooks in `notebooks/` contain analyses of convergence, stability, and scaling.

### Relevance to saturation research

This repo provides the most direct methodological precedent for the saturation hypothesis:
- It studies how small Pythia models (70M–7B) converge differently from large ones.
- CKA scores between checkpoints quantify representation stability — a proxy for saturation.
- The EMNLP 2024 paper explicitly discusses "convergence challenges in small language models"
  which relates to whether smaller students can ever match teacher perplexity.
- The `checkpoint_metric_extractor.py` script can be adapted to measure cross-model CKA
  between teacher and student representations, directly testing the saturation hypothesis.

### Key files

| Path | Description |
|---|---|
| `checkpoint_metric_extractor.py` | Extracts learning metrics from Pythia checkpoints |
| `checkpoint_metric_computation.py` | Computes CKA scores and other derived metrics |
| `checkpoint_metric_evaluation.py` | Evaluates extracted metrics |
| `notebooks/` | Jupyter analyses of learning trajectories |
| `dataset/` | Local dataset utilities |
| `scripts/` | Automation scripts for running extractions |

### Installation

```bash
cd code/pretraining-playground
pip install poetry
poetry install
```

### Meta-dataset on HuggingFace

Extracted metrics are available at:
```
https://huggingface.co/pretraining-playground
```
(Access may require joining the pretraining-playground HuggingFace organization.)

### Citation

```bibtex
@inproceedings{diehlmartinez2024tending,
  title={Tending Towards Stability: Convergence Challenges in Small Language Models},
  author={Diehl Martinez, Richard and others},
  booktitle={Findings of the Association for Computational Linguistics: EMNLP},
  year={2024}
}
```

---

## Repository Summary

| Repo | Local Path | Primary Role in Project |
|---|---|---|
| EleutherAI/pythia | `code/pythia/` | Teacher model suite; provides T models at all sizes with 154 checkpoints |
| microsoft/LMOps (MiniLLM) | `code/LMOps/minillm/` | Distillation framework; finetunes student S on teacher T's token distribution |
| GeneZC/MiniMoE | `code/MiniMoE/` | Capacity gap theory + MoE-augmented student architecture |
| rdiehlmartinez/pretraining-playground | `code/pretraining-playground/` | Learning trajectory analysis; CKA metrics for convergence/saturation |

## Suggested Experiment Flow

1. **Select teacher T** from Pythia suite (e.g., `EleutherAI/pythia-2.8b-deduped`)
2. **Generate teacher tokens** on Pile/Dolly using the teacher's forward pass
3. **Finetune students S** of varying sizes (Pythia-70M, 160M, 410M, 1B) on teacher tokens
   using MiniLLM's `finetune.py` or `train_minillm.py`
4. **Measure perplexity** of each student on WikiText-103 and LAMBADA
5. **Find the threshold student size** where perplexity crosses a specified threshold
6. **Analyze learning trajectories** using pretraining-playground tools to understand
   why the threshold occurs where it does
7. **Test MiniMoE augmentation** to see if adding expert modules shifts the threshold

## Notes

- All repos are shallow clones (`--depth=1`). To get full history run:
  `git -C code/<repo> fetch --unshallow`
- Do not commit large model checkpoints or data files to this repository.
- The LMOps clone contains many sub-projects beyond MiniLLM; the relevant subdirectory
  is `code/LMOps/minillm/`.

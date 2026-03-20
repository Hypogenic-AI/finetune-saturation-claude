# Datasets

This directory holds (or points to) datasets used in the finetune-saturation research project.
Actual data files are excluded via `.gitignore`. The sections below document each dataset,
its purpose in the research pipeline, and how to obtain it.

---

## 1. The Pile (EleutherAI)

**Purpose:** Primary pretraining corpus used by the Pythia model suite. Used for perplexity
evaluation on the exact distribution the teacher models were trained on. Measuring a student's
perplexity on Pile text directly measures how well it has reproduced the teacher's token
distribution.

**HuggingFace ID:** `EleutherAI/pile`
**Homepage:** https://pile.eleuther.ai/
**Size:** ~825 GiB, 22 component sub-corpora, ~300B tokens
**License:** Mixed (see individual components); Pile-CC (CC), Books3 (removed in uncopyrighted
variant), PubMed, GitHub, etc.
**Splits:** train, validation, test

### Download

```python
from datasets import load_dataset

# Full dataset (very large - stream instead of downloading)
dataset = load_dataset("EleutherAI/pile", streaming=True)

# Specific subset (e.g. Wikipedia)
dataset = load_dataset("EleutherAI/pile", name="wikipedia_en", streaming=True)
```

### Preshuffled tokenized version (for Pythia training reproduction)

The Pythia project provides the Pile in pre-tokenized, memory-mapped numpy format exactly as
it was seen during training. This is the canonical form for reproducing Pythia experiments.

```python
from huggingface_hub import hf_hub_download

# Standard (non-deduplicated) version
hf_hub_download(
    repo_id="EleutherAI/pile-standard-pythia-preshuffled",
    repo_type="dataset",
    cache_dir="datasets/pile/standard/"
)

# Deduplicated version (recommended for most experiments)
hf_hub_download(
    repo_id="EleutherAI/pile-deduped-pythia-preshuffled",
    repo_type="dataset",
    cache_dir="datasets/pile/deduped/"
)
```

After download, merge shards:
```bash
python code/pythia/utils/unshard_memmap.py \
  --input_file datasets/pile/deduped/document-00000-of-00020.bin \
  --num_shards 21 \
  --output_dir datasets/pile/deduped/merged/
```

### Copyright-clean variant

```python
# Pile without Books3, BookCorpus2, OpenSubtitles, YTSubtitles, OWT2
dataset = load_dataset("monology/pile-uncopyrighted", streaming=True)
```

**HuggingFace ID:** `monology/pile-uncopyrighted`
**Size:** ~177M rows (full dataset)

### Citation

```bibtex
@article{gao2020pile,
  title={The {P}ile: An 800{GB} dataset of diverse text for language modeling},
  author={Gao, Leo and Biderman, Stella and Black, Sid and others},
  journal={arXiv preprint arXiv:2101.00027},
  year={2020}
}
```

---

## 2. WikiText-103 / WikiText-2

**Purpose:** Standard language modeling perplexity benchmark. WikiText-103 contains 100M+
tokens from Wikipedia Good and Featured articles; WikiText-2 is a smaller 2M-token subset.
Both are widely used as reference benchmarks for reporting perplexity scores across LLM papers.

**HuggingFace ID:** `Salesforce/wikitext`
**Homepage:** https://blog.einstein.ai/the-wikitext-long-term-dependency-language-modeling-dataset/
**Paper:** https://arxiv.org/abs/1609.07843
**Size:** ~644 MB total (all configs)
**License:** Creative Commons Attribution-ShareAlike (CC BY-SA)
**Splits:** train, validation, test

### Configurations

| Config | Train rows | Val rows | Test rows | Notes |
|---|---|---|---|---|
| `wikitext-103-raw-v1` | 1,801,350 | 3,760 | 4,358 | Raw text, case preserved |
| `wikitext-103-v1` | 1,801,350 | 3,760 | 4,358 | Preprocessed, `<unk>` tokens |
| `wikitext-2-raw-v1` | 36,718 | 3,760 | 4,358 | Raw, small subset |
| `wikitext-2-v1` | 36,718 | 3,760 | 4,358 | Preprocessed, small subset |

### Download

```python
from datasets import load_dataset

# Recommended for perplexity evaluation (raw text, large)
dataset = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")

# Smaller variant for quick experiments
dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")

train = dataset["train"]
val   = dataset["validation"]
test  = dataset["test"]
```

### Citation

```bibtex
@misc{merity2016pointer,
  title={Pointer Sentinel Mixture Models},
  author={Stephen Merity and Caiming Xiong and James Bradbury and Richard Socher},
  year={2016},
  eprint={1609.07843},
  archivePrefix={arXiv}
}
```

---

## 3. LAMBADA (OpenAI variant)

**Purpose:** Word-prediction benchmark that requires broad discourse understanding. The model
must predict the final word of a passage given the full context, but cannot solve it from the
last sentence alone. Used in Pythia evaluation and in LLM saturation studies to measure whether
a student model has acquired long-range comprehension from the teacher.

**HuggingFace ID:** `EleutherAI/lambada_openai`
**Paper (original):** https://arxiv.org/abs/1606.06031
**Paper (GPT-2 preprocessing):** https://d4mucfpksywv.cloudfront.net/better-language-models/language-models.pdf
**Size:** ~7.3 MB, 30,918 total rows (5.15k per language)
**License:** MIT (Modified)
**Splits:** test only

### Available configurations

- `default` (English, OpenAI-preprocessed)
- `de` (German machine translation)
- `en` (English, same as default)
- `es` (Spanish)
- `fr` (French)
- `it` (Italian)

### Download

```python
from datasets import load_dataset

# English (default)
dataset = load_dataset("EleutherAI/lambada_openai")
test = dataset["test"]

# Specific language
dataset_fr = load_dataset("EleutherAI/lambada_openai", "fr")
```

### Evaluation with lm-evaluation-harness

The Pythia suite evaluates on LAMBADA using EleutherAI's LM Evaluation Harness:
```bash
python main.py \
  --model hf-causal-experimental \
  --model_args pretrained=EleutherAI/pythia-70m-deduped \
  --tasks lambada_openai \
  --device cuda:0
```

### Citation

```bibtex
@misc{paperno2016lambada,
  author={Paperno, Denis and Kruszewski, Germán and Lazaridou, Angeliki and others},
  title={The LAMBADA dataset},
  DOI={10.5281/zenodo.2630551},
  publisher={Zenodo},
  year={2016}
}
```

---

## 4. Databricks Dolly 15K

**Purpose:** Instruction-following dataset used in finetuning experiments. MiniLLM uses Dolly
as the primary SFT (supervised finetuning) dataset for distillation experiments. In the
saturation research context, Dolly provides a distribution of instruction-response pairs to
study how persona/style features from a teacher propagate through finetuning.

**HuggingFace ID:** `databricks/databricks-dolly-15k`
**Homepage:** https://www.databricks.com/blog/2023/04/12/dolly-first-open-commercially-viable-instruction-tuned-llm
**Size:** 15,015 rows (~3 MB)
**License:** Creative Commons Attribution-ShareAlike 3.0 (CC-BY-SA 3.0)
**Splits:** train only

### Schema

| Field | Description |
|---|---|
| `instruction` | The task prompt |
| `context` | Optional supporting context |
| `response` | The expected answer |
| `category` | One of 8 task categories (brainstorming, classification, closed QA, generation, information extraction, open QA, summarization, general QA) |

### Download

```python
from datasets import load_dataset

dataset = load_dataset("databricks/databricks-dolly-15k")
train = dataset["train"]
```

### MiniLLM processed variant

```bash
# Download MiniLLM's preprocessed Dolly
huggingface-cli download MiniLLM/dolly-processed \
  --repo-type dataset \
  --local-dir datasets/dolly/processed/
```

### Citation

```bibtex
@article{databricks-dolly-15k,
  title={Databricks Dolly 15K},
  author={Databricks},
  year={2023},
  howpublished={\url{https://huggingface.co/datasets/databricks/databricks-dolly-15k}}
}
```

---

## 5. Alpaca (Stanford)

**Purpose:** Instruction-following dataset generated by GPT text-davinci-003 via the
Self-Instruct framework. Used alongside Dolly for instruction-tuning experiments. Alpaca
demonstrates simplified/distilled teacher behavior at scale and is relevant to studying
whether stylistic/persona features of a teacher (GPT-3.5) are recoverable by finetuning
a smaller student.

**HuggingFace ID:** `tatsu-lab/alpaca`
**Homepage:** https://crfm.stanford.edu/2023/03/13/alpaca.html
**Size:** 52,002 rows (~12 MB)
**License:** CC-BY-NC-4.0 (non-commercial)
**Splits:** train only

### Schema

| Field | Description |
|---|---|
| `instruction` | The task description |
| `input` | Optional additional context |
| `output` | The generated response |
| `text` | Full formatted prompt+response |

### Download

```python
from datasets import load_dataset

dataset = load_dataset("tatsu-lab/alpaca")
train = dataset["train"]
```

### Note on license

Alpaca is CC-BY-NC-4.0 (non-commercial). For commercial or unrestricted research, prefer
Dolly (CC-BY-SA 3.0) or other open-licensed instruction datasets.

### Citation

```bibtex
@misc{alpaca,
  author = {Rohan Taori and Ishaan Gulrajani and Tianyi Zhang and Yann Dubois and Xuechen Li
            and Carlos Guestrin and Percy Liang and Tatsunori B. Hashimoto},
  title = {Stanford Alpaca: An Instruction-following LLaMA model},
  year = {2023},
  howpublished = {\url{https://github.com/tatsu-lab/stanford_alpaca}},
}
```

---

## 6. TinyStories

**Purpose:** Synthetically generated dataset of short children's stories using a minimal
vocabulary, created by GPT-3.5 and GPT-4. Ideal for studying "simplified features" and
persona saturation: the dataset deliberately represents a restricted linguistic register.
Small models (1M-33M parameters) trained on TinyStories produce coherent English, making
it a controlled testbed for the saturation hypothesis at small scale.

**HuggingFace ID:** `roneneldan/TinyStories`
**Paper:** https://arxiv.org/abs/2305.07759
**Size:** ~1 GB total, 2,141,709 rows (2.12M train, 22K validation)
**License:** CDLA-Sharing-1.0
**Splits:** train, validation

### Download

```python
from datasets import load_dataset

dataset = load_dataset("roneneldan/TinyStories")
train = dataset["train"]
val   = dataset["validation"]
```

### GPT-4-only variant (higher quality)

The repository also contains `TinyStoriesV2-GPT4-train.txt` (GPT-4 only, higher quality).
Available as a raw text file from the dataset repository:
```
https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
```

### Pre-trained reference models

Models trained on TinyStories are available at `roneneldan/TinyStories-{1,3,8,28,33}M` on
HuggingFace and serve as reference student models for small-scale saturation experiments.

### Citation

```bibtex
@article{eldan2023tinystories,
  title={TinyStories: How Small Can Language Models Be and Still Speak Coherent English?},
  author={Eldan, Ronen and Li, Yuanzhi},
  journal={arXiv preprint arXiv:2305.07759},
  year={2023}
}
```

---

## 7. C4 (Colossal Clean Crawled Corpus)

**Purpose:** Large-scale pretraining corpus commonly used for perplexity evaluation,
especially for T5-family and other models. Provides an out-of-distribution perplexity
reference compared to Pile-trained models.

**HuggingFace ID:** `allenai/c4`
**Size:** Very large (multi-TB full; viewer shows first 5 GB per config)
**License:** Open Data Commons Attribution License (ODC-By)
**Splits:** train, validation

### Download

```python
from datasets import load_dataset

# English only (stream to avoid full download)
dataset = load_dataset("allenai/c4", "en", streaming=True)

# Real news subset (smaller, cleaner)
dataset = load_dataset("allenai/c4", "realnewslike", streaming=True)

val = dataset["validation"]
```

### Citation

```bibtex
@article{raffel2020exploring,
  title={Exploring the limits of transfer learning with a unified text-to-text transformer},
  author={Raffel, Colin and Shazeer, Noam and Roberts, Adam and others},
  journal={Journal of Machine Learning Research},
  year={2020}
}
```

---

## Dataset Summary Table

| Dataset | HF ID | Size | License | Primary Use |
|---|---|---|---|---|
| The Pile | `EleutherAI/pile` | 825 GiB | Mixed | Perplexity eval (Pythia domain) |
| Pile (uncopyrighted) | `monology/pile-uncopyrighted` | ~177M rows | Mixed-open | Copyright-safe perplexity eval |
| WikiText-103 | `Salesforce/wikitext` | ~500 MB | CC BY-SA | Standard perplexity benchmark |
| WikiText-2 | `Salesforce/wikitext` | ~10 MB | CC BY-SA | Quick perplexity benchmark |
| LAMBADA | `EleutherAI/lambada_openai` | 7.3 MB | MIT | Word prediction / saturation eval |
| Dolly 15K | `databricks/databricks-dolly-15k` | ~3 MB | CC-BY-SA 3.0 | SFT / instruction finetuning |
| Alpaca | `tatsu-lab/alpaca` | ~12 MB | CC-BY-NC-4.0 | SFT / instruction finetuning |
| TinyStories | `roneneldan/TinyStories` | ~1 GB | CDLA-Sharing-1.0 | Simplified-feature saturation study |
| C4 | `allenai/c4` | Multi-TB | ODC-By | Out-of-domain perplexity eval |

---

## Recommended Download Order for Experiments

1. **Start here (small, quick):** LAMBADA (~7 MB), WikiText-2 (~10 MB), Dolly (~3 MB)
2. **Instruction finetuning:** Alpaca (~12 MB), Dolly (~3 MB)
3. **Simplified features study:** TinyStories (~1 GB)
4. **Full perplexity benchmarks:** WikiText-103 (~500 MB), C4 validation split
5. **Pythia-domain eval (large):** Pile (stream or deduplicated preshuffled form)

---

## Notes

- All large datasets (Pile, C4, TinyStories full) should be streamed using
  `load_dataset(..., streaming=True)` unless disk space and bandwidth allow full download.
- The Pythia preshuffled datasets require `git lfs` to clone from HuggingFace Hub.
- Data files are excluded from this repository via `.gitignore`.
- For reproducible perplexity comparisons with Pythia models, use the deduplicated
  preshuffled Pile in the exact token order seen during Pythia training.

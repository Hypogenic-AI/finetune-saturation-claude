"""
Generate text corpora from Pythia teacher models of varying sizes.
Each teacher generates sequences that will be used to finetune student models.
"""

import os
import json
import torch
import numpy as np
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

SEED = 42
NUM_SEQUENCES = 5000
SEQ_LENGTH = 256
BATCH_SIZE = 64  # A6000 has 48GB, plenty for generation

TEACHER_MODELS = [
    "EleutherAI/pythia-70m",
    "EleutherAI/pythia-160m",
    "EleutherAI/pythia-410m",
    "EleutherAI/pythia-1.4b",
]

OUTPUT_DIR = Path("results/teacher_text")


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generate_from_teacher(model_name: str, device: str = "cuda:0"):
    """Generate text sequences from a teacher model using nucleus sampling."""
    print(f"\n{'='*60}")
    print(f"Generating from {model_name}")
    print(f"{'='*60}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16
    ).to(device)
    model.eval()

    all_token_ids = []
    set_seed(SEED)

    # Use BOS token as prompt
    bos_id = tokenizer.bos_token_id or tokenizer.eos_token_id

    num_batches = (NUM_SEQUENCES + BATCH_SIZE - 1) // BATCH_SIZE
    for batch_idx in tqdm(range(num_batches), desc="Generating"):
        current_batch_size = min(BATCH_SIZE, NUM_SEQUENCES - batch_idx * BATCH_SIZE)
        input_ids = torch.full(
            (current_batch_size, 1), bos_id, dtype=torch.long, device=device
        )

        with torch.no_grad():
            outputs = model.generate(
                input_ids,
                max_new_tokens=SEQ_LENGTH,
                do_sample=True,
                top_p=0.95,
                temperature=1.0,
                pad_token_id=tokenizer.pad_token_id,
            )

        # Take only the generated tokens (exclude BOS)
        for seq in outputs:
            tokens = seq[1 : SEQ_LENGTH + 1].cpu().tolist()
            all_token_ids.append(tokens)

    # Save
    short_name = model_name.split("/")[-1]
    out_dir = OUTPUT_DIR / short_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save as token IDs (compact)
    with open(out_dir / "token_ids.json", "w") as f:
        json.dump(all_token_ids, f)

    # Save some decoded samples for inspection
    samples = []
    for i in range(min(5, len(all_token_ids))):
        text = tokenizer.decode(all_token_ids[i], skip_special_tokens=True)
        samples.append(text)

    with open(out_dir / "samples.txt", "w") as f:
        for i, s in enumerate(samples):
            f.write(f"--- Sample {i} ---\n{s}\n\n")

    print(f"Saved {len(all_token_ids)} sequences to {out_dir}")

    # Cleanup
    del model
    torch.cuda.empty_cache()

    return len(all_token_ids)


def main():
    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metadata = {"seed": SEED, "num_sequences": NUM_SEQUENCES, "seq_length": SEQ_LENGTH}

    for i, model_name in enumerate(TEACHER_MODELS):
        device = f"cuda:{i % torch.cuda.device_count()}"
        n = generate_from_teacher(model_name, device=device)
        metadata[model_name] = {"num_generated": n, "device": device}

    with open(OUTPUT_DIR / "generation_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\nAll generation complete!")


if __name__ == "__main__":
    main()

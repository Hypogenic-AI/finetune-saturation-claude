"""
Finetune student models of varying sizes on each teacher's generated text.
Measure validation perplexity to determine the minimum viable student size.
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import json
import math
import torch
import numpy as np
from pathlib import Path
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from torch.utils.data import Dataset
from tqdm import tqdm

SEED = 42
NUM_EPOCHS = 3
LEARNING_RATE = 5e-5
BATCH_SIZE = 16
GRADIENT_ACCUMULATION = 2

TEACHER_MODELS = ["pythia-70m", "pythia-160m", "pythia-410m", "pythia-1.4b"]
STUDENT_MODELS = [
    "EleutherAI/pythia-14m",
    "EleutherAI/pythia-31m",
    "EleutherAI/pythia-70m",
    "EleutherAI/pythia-160m",
    "EleutherAI/pythia-410m",
]

TEACHER_TEXT_DIR = Path("results/teacher_text")
OUTPUT_DIR = Path("results/finetuning")


class TokenDataset(Dataset):
    """Dataset from pre-generated token IDs."""

    def __init__(self, token_ids_list, max_length=256):
        self.data = []
        for tokens in token_ids_list:
            tokens = tokens[:max_length]
            if len(tokens) >= 32:  # Skip very short sequences
                self.data.append(torch.tensor(tokens, dtype=torch.long))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return {"input_ids": self.data[idx], "labels": self.data[idx].clone()}


def collate_fn(batch):
    """Pad sequences to same length in batch."""
    input_ids = [item["input_ids"] for item in batch]
    labels = [item["labels"] for item in batch]

    max_len = max(x.shape[0] for x in input_ids)

    padded_ids = torch.full((len(input_ids), max_len), 0, dtype=torch.long)
    padded_labels = torch.full((len(labels), max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(input_ids), max_len), dtype=torch.long)

    for i, (ids, lab) in enumerate(zip(input_ids, labels)):
        padded_ids[i, : len(ids)] = ids
        padded_labels[i, : len(lab)] = lab
        attention_mask[i, : len(ids)] = 1

    return {
        "input_ids": padded_ids,
        "labels": padded_labels,
        "attention_mask": attention_mask,
    }


def compute_perplexity(model, dataset, device, batch_size=32):
    """Compute perplexity on a dataset."""
    model.eval()
    total_loss = 0
    total_tokens = 0

    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, collate_fn=collate_fn, shuffle=False
    )

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            outputs = model(
                input_ids=input_ids,
                labels=labels,
                attention_mask=attention_mask,
            )

            # Count non-padding tokens
            valid_tokens = (labels != -100).sum().item()
            total_loss += outputs.loss.item() * valid_tokens
            total_tokens += valid_tokens

    avg_loss = total_loss / max(total_tokens, 1)
    perplexity = math.exp(min(avg_loss, 100))  # Cap to avoid overflow
    return perplexity, avg_loss


def finetune_student(student_name, teacher_name, device="cuda:0"):
    """Finetune a single student on a single teacher's text."""
    student_short = student_name.split("/")[-1]
    print(f"\n  Finetuning {student_short} on {teacher_name} text")

    # Load teacher-generated text
    token_file = TEACHER_TEXT_DIR / teacher_name / "token_ids.json"
    if not token_file.exists():
        print(f"  WARNING: {token_file} not found, skipping")
        return None

    with open(token_file) as f:
        all_tokens = json.load(f)

    # Split into train/val (90/10)
    np.random.seed(SEED)
    indices = np.random.permutation(len(all_tokens))
    val_size = max(len(all_tokens) // 10, 100)
    train_indices = indices[val_size:]
    val_indices = indices[:val_size]

    train_tokens = [all_tokens[i] for i in train_indices]
    val_tokens = [all_tokens[i] for i in val_indices]

    train_dataset = TokenDataset(train_tokens)
    val_dataset = TokenDataset(val_tokens)

    print(f"  Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # Load student model
    tokenizer = AutoTokenizer.from_pretrained(student_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        student_name, torch_dtype=torch.float32  # Use fp32 for training stability
    ).to(device)

    # Measure pre-finetuning perplexity
    pre_ppl, pre_loss = compute_perplexity(model, val_dataset, device)
    print(f"  Pre-finetune perplexity: {pre_ppl:.2f}")

    # Training
    out_dir = OUTPUT_DIR / f"{teacher_name}__{student_short}"
    out_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        warmup_ratio=0.1,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="no",  # Don't save checkpoints to save disk
        fp16=False,
        seed=SEED,
        report_to="none",
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collate_fn,
    )

    trainer.train()

    # Measure post-finetuning perplexity
    post_ppl, post_loss = compute_perplexity(model, val_dataset, device)
    print(f"  Post-finetune perplexity: {post_ppl:.2f}")

    # Get training history
    log_history = trainer.state.log_history

    result = {
        "teacher": teacher_name,
        "student": student_short,
        "pre_finetune_perplexity": pre_ppl,
        "pre_finetune_loss": pre_loss,
        "post_finetune_perplexity": post_ppl,
        "post_finetune_loss": post_loss,
        "perplexity_reduction": pre_ppl - post_ppl,
        "perplexity_ratio": post_ppl / pre_ppl,
        "num_train_samples": len(train_dataset),
        "num_val_samples": len(val_dataset),
        "log_history": log_history,
    }

    with open(out_dir / "results.json", "w") as f:
        json.dump(result, f, indent=2)

    del model, trainer
    torch.cuda.empty_cache()

    return result


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for teacher_name in TEACHER_MODELS:
        print(f"\n{'='*60}")
        print(f"Teacher: {teacher_name}")
        print(f"{'='*60}")

        all_results[teacher_name] = {}

        for j, student_name in enumerate(STUDENT_MODELS):
            device = "cuda:0"
            result = finetune_student(student_name, teacher_name, device=device)
            if result:
                student_short = student_name.split("/")[-1]
                all_results[teacher_name][student_short] = {
                    "pre_ppl": result["pre_finetune_perplexity"],
                    "post_ppl": result["post_finetune_perplexity"],
                    "ppl_ratio": result["perplexity_ratio"],
                }

    # Save consolidated results
    with open(OUTPUT_DIR / "all_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n\nAll finetuning complete!")
    print(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()

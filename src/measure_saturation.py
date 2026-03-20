"""
Measure saturation metrics for each Pythia teacher model:
- Anisotropy (avg cosine similarity of last hidden layer)
- Singular value entropy of LM head
- Effective rank of LM head
"""

import json
import torch
import numpy as np
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm

SEED = 42
TEACHER_MODELS = [
    "EleutherAI/pythia-70m",
    "EleutherAI/pythia-160m",
    "EleutherAI/pythia-410m",
    "EleutherAI/pythia-1.4b",
]
OUTPUT_DIR = Path("results/saturation_metrics")
EVAL_SAMPLES = 500  # Number of WikiText samples for anisotropy measurement


def compute_lm_head_metrics(model):
    """Compute singular value entropy and effective rank of the LM head."""
    # Get LM head weight matrix
    lm_head = model.embed_out.weight.data.float().cpu()  # Pythia uses embed_out

    # SVD
    U, S, Vh = torch.linalg.svd(lm_head, full_matrices=False)
    S = S.numpy()

    # Normalize singular values to form a distribution
    S_norm = S / S.sum()

    # Shannon entropy of singular value distribution
    sv_entropy = -np.sum(S_norm * np.log(S_norm + 1e-12))

    # Effective rank (exponential of entropy)
    effective_rank = np.exp(sv_entropy)

    # Top-k singular value concentration
    top10_concentration = S[:10].sum() / S.sum()
    top50_concentration = S[:50].sum() / S.sum()

    return {
        "sv_entropy": float(sv_entropy),
        "effective_rank": float(effective_rank),
        "top10_sv_concentration": float(top10_concentration),
        "top50_sv_concentration": float(top50_concentration),
        "num_singular_values": len(S),
        "max_sv": float(S[0]),
        "min_sv": float(S[-1]),
        "sv_ratio": float(S[0] / S[-1]) if S[-1] > 0 else float("inf"),
        "singular_values": S.tolist(),
    }


def compute_anisotropy(model, tokenizer, device="cuda:0"):
    """Compute anisotropy of last hidden layer representations on WikiText."""
    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")

    # Concatenate text and tokenize
    texts = [t for t in dataset["text"] if len(t.strip()) > 50][:EVAL_SAMPLES]

    all_hidden = []
    model.eval()

    for text in tqdm(texts[:200], desc="Computing anisotropy"):
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(device)
        if inputs["input_ids"].shape[1] < 10:
            continue

        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)

        # Last hidden layer, mean pool over sequence
        last_hidden = outputs.hidden_states[-1].squeeze(0).float()
        # Take mean representation
        mean_repr = last_hidden.mean(dim=0)
        all_hidden.append(mean_repr.cpu())

    if len(all_hidden) < 10:
        return {"anisotropy": None, "num_samples": len(all_hidden)}

    # Stack representations
    H = torch.stack(all_hidden)  # [N, hidden_dim]

    # Normalize
    H_norm = H / (H.norm(dim=1, keepdim=True) + 1e-8)

    # Compute average cosine similarity (anisotropy)
    cos_sim_matrix = H_norm @ H_norm.T
    n = cos_sim_matrix.shape[0]
    # Exclude diagonal
    mask = ~torch.eye(n, dtype=bool)
    avg_cos_sim = cos_sim_matrix[mask].mean().item()

    return {
        "anisotropy": float(avg_cos_sim),
        "num_samples": len(all_hidden),
        "hidden_dim": H.shape[1],
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {}

    for i, model_name in enumerate(TEACHER_MODELS):
        print(f"\n{'='*60}")
        print(f"Measuring saturation for {model_name}")
        print(f"{'='*60}")

        device = f"cuda:{i % torch.cuda.device_count()}"

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16
        ).to(device)

        # LM head metrics
        head_metrics = compute_lm_head_metrics(model)

        # Anisotropy
        aniso_metrics = compute_anisotropy(model, tokenizer, device)

        short_name = model_name.split("/")[-1]
        results[short_name] = {
            "model": model_name,
            "parameters": sum(p.numel() for p in model.parameters()),
            "hidden_dim": model.config.hidden_size,
            "lm_head": {k: v for k, v in head_metrics.items() if k != "singular_values"},
            "anisotropy": aniso_metrics,
        }

        # Save singular values separately (large)
        np.save(OUTPUT_DIR / f"{short_name}_singular_values.npy",
                np.array(head_metrics["singular_values"]))

        print(f"  Hidden dim: {model.config.hidden_size}")
        print(f"  SV entropy: {head_metrics['sv_entropy']:.3f}")
        print(f"  Effective rank: {head_metrics['effective_rank']:.1f}")
        print(f"  Anisotropy: {aniso_metrics['anisotropy']}")

        del model
        torch.cuda.empty_cache()

    with open(OUTPUT_DIR / "saturation_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nSaturation measurement complete!")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

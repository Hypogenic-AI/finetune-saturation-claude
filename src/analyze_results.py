"""
Analyze results: plot perplexity heatmaps, find minimum student sizes,
and correlate with saturation metrics.
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats

RESULTS_DIR = Path("results")
PLOTS_DIR = Path("results/plots")

TEACHER_ORDER = ["pythia-70m", "pythia-160m", "pythia-410m", "pythia-1.4b"]
STUDENT_ORDER = ["pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m", "pythia-410m"]
TEACHER_PARAMS = {"pythia-70m": 70, "pythia-160m": 160, "pythia-410m": 410, "pythia-1.4b": 1400}
STUDENT_PARAMS = {"pythia-14m": 14, "pythia-31m": 31, "pythia-70m": 70, "pythia-160m": 160, "pythia-410m": 410}


def load_results():
    """Load all finetuning results."""
    ft_results = {}
    ft_dir = RESULTS_DIR / "finetuning"

    for teacher in TEACHER_ORDER:
        ft_results[teacher] = {}
        for student in STUDENT_ORDER:
            result_file = ft_dir / f"{teacher}__{student}" / "results.json"
            if result_file.exists():
                with open(result_file) as f:
                    data = json.load(f)
                ft_results[teacher][student] = data

    return ft_results


def load_saturation_metrics():
    """Load saturation metrics."""
    metrics_file = RESULTS_DIR / "saturation_metrics" / "saturation_metrics.json"
    if metrics_file.exists():
        with open(metrics_file) as f:
            return json.load(f)
    return None


def plot_perplexity_heatmap(ft_results):
    """Create heatmap of post-finetuning perplexity (teacher × student)."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Post-finetune perplexity
    ppl_matrix = np.full((len(TEACHER_ORDER), len(STUDENT_ORDER)), np.nan)
    for i, teacher in enumerate(TEACHER_ORDER):
        for j, student in enumerate(STUDENT_ORDER):
            if teacher in ft_results and student in ft_results[teacher]:
                ppl_matrix[i, j] = ft_results[teacher][student]["post_finetune_perplexity"]

    ax = axes[0]
    mask = np.isnan(ppl_matrix)
    sns.heatmap(ppl_matrix, annot=True, fmt=".1f", cmap="YlOrRd_r",
                xticklabels=[s.replace("pythia-", "") for s in STUDENT_ORDER],
                yticklabels=[t.replace("pythia-", "") for t in TEACHER_ORDER],
                ax=ax, mask=mask)
    ax.set_xlabel("Student Model Size")
    ax.set_ylabel("Teacher Model Size")
    ax.set_title("Post-Finetuning Perplexity\n(lower = student learns teacher better)")

    # Perplexity ratio (post/pre)
    ratio_matrix = np.full((len(TEACHER_ORDER), len(STUDENT_ORDER)), np.nan)
    for i, teacher in enumerate(TEACHER_ORDER):
        for j, student in enumerate(STUDENT_ORDER):
            if teacher in ft_results and student in ft_results[teacher]:
                ratio_matrix[i, j] = ft_results[teacher][student]["perplexity_ratio"]

    ax = axes[1]
    mask = np.isnan(ratio_matrix)
    sns.heatmap(ratio_matrix, annot=True, fmt=".3f", cmap="YlOrRd_r",
                xticklabels=[s.replace("pythia-", "") for s in STUDENT_ORDER],
                yticklabels=[t.replace("pythia-", "") for t in TEACHER_ORDER],
                ax=ax, mask=mask)
    ax.set_xlabel("Student Model Size")
    ax.set_ylabel("Teacher Model Size")
    ax.set_title("Perplexity Ratio (Post/Pre Finetuning)\n(lower = more learning)")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "perplexity_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved perplexity_heatmap.png")


def plot_perplexity_curves(ft_results):
    """Plot post-finetune perplexity vs student size for each teacher."""
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(TEACHER_ORDER)))

    for i, teacher in enumerate(TEACHER_ORDER):
        student_sizes = []
        ppls = []
        for student in STUDENT_ORDER:
            if teacher in ft_results and student in ft_results[teacher]:
                student_sizes.append(STUDENT_PARAMS[student])
                ppls.append(ft_results[teacher][student]["post_finetune_perplexity"])

        if student_sizes:
            ax.plot(student_sizes, ppls, 'o-', color=colors[i],
                    label=f"Teacher: {teacher}", linewidth=2, markersize=8)

    ax.set_xlabel("Student Model Size (M parameters)", fontsize=12)
    ax.set_ylabel("Post-Finetuning Perplexity", fontsize=12)
    ax.set_title("Minimum Student Size to Learn Teacher's Output Distribution", fontsize=13)
    ax.set_xscale("log")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xticks([14, 31, 70, 160, 410])
    ax.set_xticklabels(["14M", "31M", "70M", "160M", "410M"])

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "perplexity_vs_student_size.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved perplexity_vs_student_size.png")


def plot_minimum_student_size(ft_results):
    """Find and plot the minimum student size achieving perplexity below threshold."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Use multiple thresholds
    thresholds = [50, 100, 200]
    colors = ['#e74c3c', '#3498db', '#2ecc71']

    ax = axes[0]
    for thresh, color in zip(thresholds, colors):
        teacher_sizes = []
        min_students = []
        for teacher in TEACHER_ORDER:
            if teacher not in ft_results:
                continue
            min_student = None
            for student in STUDENT_ORDER:
                if student in ft_results[teacher]:
                    ppl = ft_results[teacher][student]["post_finetune_perplexity"]
                    if ppl < thresh:
                        min_student = STUDENT_PARAMS[student]
                        break
            if min_student is not None:
                teacher_sizes.append(TEACHER_PARAMS[teacher])
                min_students.append(min_student)

        if teacher_sizes:
            ax.plot(teacher_sizes, min_students, 'o-', color=color,
                    label=f"PPL < {thresh}", linewidth=2, markersize=8)

    ax.set_xlabel("Teacher Model Size (M parameters)", fontsize=12)
    ax.set_ylabel("Minimum Student Size (M parameters)", fontsize=12)
    ax.set_title("Minimum Student Size vs Teacher Size\n(by perplexity threshold)", fontsize=13)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot perplexity improvement ratio
    ax = axes[1]
    for i, teacher in enumerate(TEACHER_ORDER):
        student_sizes = []
        ratios = []
        for student in STUDENT_ORDER:
            if teacher in ft_results and student in ft_results[teacher]:
                student_sizes.append(STUDENT_PARAMS[student])
                ratios.append(ft_results[teacher][student]["perplexity_ratio"])

        if student_sizes:
            ax.plot(student_sizes, ratios, 'o-', label=f"Teacher: {teacher}",
                    linewidth=2, markersize=8)

    ax.set_xlabel("Student Model Size (M parameters)", fontsize=12)
    ax.set_ylabel("Perplexity Ratio (Post/Pre)", fontsize=12)
    ax.set_title("Learning Efficiency by Student Size\n(lower ratio = more learning)", fontsize=13)
    ax.set_xscale("log")
    ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.3, label="No improvement")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xticks([14, 31, 70, 160, 410])
    ax.set_xticklabels(["14M", "31M", "70M", "160M", "410M"])

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "minimum_student_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved minimum_student_analysis.png")


def plot_saturation_correlation(ft_results, sat_metrics):
    """Correlate saturation metrics with minimum student size / learning efficiency."""
    if sat_metrics is None:
        print("No saturation metrics available, skipping correlation plot")
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Gather data
    teachers = []
    sv_entropies = []
    anisotropies = []
    effective_ranks = []
    avg_ppl_ratios = []

    for teacher in TEACHER_ORDER:
        if teacher not in sat_metrics or teacher not in ft_results:
            continue

        sm = sat_metrics[teacher]
        teachers.append(teacher)
        sv_entropies.append(sm["lm_head"]["sv_entropy"])
        anisotropies.append(sm["anisotropy"]["anisotropy"])
        effective_ranks.append(sm["lm_head"]["effective_rank"])

        # Average perplexity ratio across all students
        ratios = []
        for student in STUDENT_ORDER:
            if student in ft_results[teacher]:
                ratios.append(ft_results[teacher][student]["perplexity_ratio"])
        avg_ppl_ratios.append(np.mean(ratios) if ratios else np.nan)

    # Plot 1: SV Entropy vs avg perplexity ratio
    ax = axes[0]
    ax.scatter(sv_entropies, avg_ppl_ratios, s=100, c='steelblue', zorder=5)
    for i, t in enumerate(teachers):
        ax.annotate(t.replace("pythia-", ""), (sv_entropies[i], avg_ppl_ratios[i]),
                    textcoords="offset points", xytext=(5, 5))
    if len(sv_entropies) >= 3:
        r, p = stats.spearmanr(sv_entropies, avg_ppl_ratios)
        ax.set_title(f"SV Entropy vs Learning\n(Spearman r={r:.3f}, p={p:.3f})")
    else:
        ax.set_title("SV Entropy vs Learning")
    ax.set_xlabel("LM Head SV Entropy")
    ax.set_ylabel("Avg Perplexity Ratio (lower=more learning)")
    ax.grid(True, alpha=0.3)

    # Plot 2: Anisotropy vs avg perplexity ratio
    ax = axes[1]
    valid_aniso = [(a, r, t) for a, r, t in zip(anisotropies, avg_ppl_ratios, teachers)
                   if a is not None and not np.isnan(r)]
    if valid_aniso:
        a_vals, r_vals, t_labels = zip(*valid_aniso)
        ax.scatter(a_vals, r_vals, s=100, c='coral', zorder=5)
        for i, t in enumerate(t_labels):
            ax.annotate(t.replace("pythia-", ""), (a_vals[i], r_vals[i]),
                        textcoords="offset points", xytext=(5, 5))
        if len(a_vals) >= 3:
            r, p = stats.spearmanr(a_vals, r_vals)
            ax.set_title(f"Anisotropy vs Learning\n(Spearman r={r:.3f}, p={p:.3f})")
        else:
            ax.set_title("Anisotropy vs Learning")
    ax.set_xlabel("Last Layer Anisotropy")
    ax.set_ylabel("Avg Perplexity Ratio")
    ax.grid(True, alpha=0.3)

    # Plot 3: Effective Rank vs avg perplexity ratio
    ax = axes[2]
    ax.scatter(effective_ranks, avg_ppl_ratios, s=100, c='forestgreen', zorder=5)
    for i, t in enumerate(teachers):
        ax.annotate(t.replace("pythia-", ""), (effective_ranks[i], avg_ppl_ratios[i]),
                    textcoords="offset points", xytext=(5, 5))
    if len(effective_ranks) >= 3:
        r, p = stats.spearmanr(effective_ranks, avg_ppl_ratios)
        ax.set_title(f"Effective Rank vs Learning\n(Spearman r={r:.3f}, p={p:.3f})")
    else:
        ax.set_title("Effective Rank vs Learning")
    ax.set_xlabel("LM Head Effective Rank")
    ax.set_ylabel("Avg Perplexity Ratio")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "saturation_correlation.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved saturation_correlation.png")


def compute_summary_statistics(ft_results, sat_metrics):
    """Compute and save summary statistics."""
    summary = {"experiments": {}, "correlations": {}, "minimum_student_sizes": {}}

    # Per-experiment stats
    for teacher in TEACHER_ORDER:
        if teacher not in ft_results:
            continue
        summary["experiments"][teacher] = {}
        for student in STUDENT_ORDER:
            if student in ft_results[teacher]:
                r = ft_results[teacher][student]
                summary["experiments"][teacher][student] = {
                    "pre_ppl": r["pre_finetune_perplexity"],
                    "post_ppl": r["post_finetune_perplexity"],
                    "ppl_ratio": r["perplexity_ratio"],
                    "ppl_reduction": r["perplexity_reduction"],
                }

    # Minimum student sizes at various thresholds
    for thresh in [50, 100, 200, 500]:
        summary["minimum_student_sizes"][f"ppl_lt_{thresh}"] = {}
        for teacher in TEACHER_ORDER:
            if teacher not in ft_results:
                continue
            for student in STUDENT_ORDER:
                if student in ft_results[teacher]:
                    ppl = ft_results[teacher][student]["post_finetune_perplexity"]
                    if ppl < thresh:
                        summary["minimum_student_sizes"][f"ppl_lt_{thresh}"][teacher] = {
                            "min_student": student,
                            "min_student_params_M": STUDENT_PARAMS[student],
                            "achieved_ppl": ppl,
                        }
                        break

    # Correlations with saturation metrics
    if sat_metrics:
        teacher_data = []
        for teacher in TEACHER_ORDER:
            if teacher in sat_metrics and teacher in ft_results:
                avg_ratio = np.mean([
                    ft_results[teacher][s]["perplexity_ratio"]
                    for s in STUDENT_ORDER if s in ft_results[teacher]
                ])
                teacher_data.append({
                    "teacher": teacher,
                    "params_M": TEACHER_PARAMS[teacher],
                    "sv_entropy": sat_metrics[teacher]["lm_head"]["sv_entropy"],
                    "effective_rank": sat_metrics[teacher]["lm_head"]["effective_rank"],
                    "anisotropy": sat_metrics[teacher]["anisotropy"]["anisotropy"],
                    "avg_ppl_ratio": avg_ratio,
                })

        if len(teacher_data) >= 3:
            sv_ents = [d["sv_entropy"] for d in teacher_data]
            avg_ratios = [d["avg_ppl_ratio"] for d in teacher_data]
            eff_ranks = [d["effective_rank"] for d in teacher_data]
            params = [d["params_M"] for d in teacher_data]

            r1, p1 = stats.spearmanr(sv_ents, avg_ratios)
            r2, p2 = stats.spearmanr(eff_ranks, avg_ratios)
            r3, p3 = stats.spearmanr(params, avg_ratios)

            summary["correlations"] = {
                "sv_entropy_vs_ppl_ratio": {"spearman_r": r1, "p_value": p1},
                "effective_rank_vs_ppl_ratio": {"spearman_r": r2, "p_value": p2},
                "teacher_params_vs_ppl_ratio": {"spearman_r": r3, "p_value": p3},
            }

        summary["teacher_saturation_data"] = teacher_data

    with open(RESULTS_DIR / "summary_statistics.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("\nSummary Statistics:")
    print(json.dumps(summary, indent=2, default=str))

    return summary


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    ft_results = load_results()
    sat_metrics = load_saturation_metrics()

    plot_perplexity_heatmap(ft_results)
    plot_perplexity_curves(ft_results)
    plot_minimum_student_size(ft_results)
    plot_saturation_correlation(ft_results, sat_metrics)
    summary = compute_summary_statistics(ft_results, sat_metrics)

    print("\nAnalysis complete! Results saved to results/")


if __name__ == "__main__":
    main()

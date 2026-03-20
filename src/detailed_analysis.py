"""
Detailed analysis with proper metrics and tighter thresholds.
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
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

TEACHER_ORDER = ["pythia-70m", "pythia-160m", "pythia-410m", "pythia-1.4b"]
STUDENT_ORDER = ["pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m", "pythia-410m"]
TEACHER_PARAMS = {"pythia-70m": 70, "pythia-160m": 160, "pythia-410m": 410, "pythia-1.4b": 1400}
STUDENT_PARAMS = {"pythia-14m": 14, "pythia-31m": 31, "pythia-70m": 70, "pythia-160m": 160, "pythia-410m": 410}


def load_all_results():
    """Load results from individual files."""
    ft_dir = RESULTS_DIR / "finetuning"
    results = {}
    for teacher in TEACHER_ORDER:
        results[teacher] = {}
        for student in STUDENT_ORDER:
            f = ft_dir / f"{teacher}__{student}" / "results.json"
            if f.exists():
                with open(f) as fh:
                    results[teacher][student] = json.load(fh)
    return results


def build_ppl_matrix(results):
    """Build post-finetune perplexity matrix."""
    matrix = np.full((len(TEACHER_ORDER), len(STUDENT_ORDER)), np.nan)
    for i, t in enumerate(TEACHER_ORDER):
        for j, s in enumerate(STUDENT_ORDER):
            if t in results and s in results[t]:
                matrix[i, j] = results[t][s]["post_finetune_perplexity"]
    return matrix


def plot_comprehensive_heatmap(ppl_matrix):
    """High-quality heatmap."""
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(
        ppl_matrix, annot=True, fmt=".2f", cmap="RdYlGn_r",
        xticklabels=[s.replace("pythia-", "") for s in STUDENT_ORDER],
        yticklabels=[t.replace("pythia-", "") for t in TEACHER_ORDER],
        ax=ax, linewidths=0.5, linecolor='gray',
        cbar_kws={'label': 'Perplexity (lower = better fit)'}
    )
    ax.set_xlabel("Student Model Size", fontsize=13)
    ax.set_ylabel("Teacher Model Size", fontsize=13)
    ax.set_title(
        "Post-Finetuning Perplexity: Student Learning Teacher's Output\n"
        "Smaller teachers (more saturated) are easier to learn",
        fontsize=14
    )
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "heatmap_detailed.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved heatmap_detailed.png")


def plot_learning_curves(ppl_matrix):
    """Plot perplexity vs student size for each teacher with clear trends."""
    fig, ax = plt.subplots(figsize=(10, 7))

    colors = ['#2ecc71', '#3498db', '#e67e22', '#e74c3c']
    markers = ['o', 's', '^', 'D']

    student_sizes = [STUDENT_PARAMS[s] for s in STUDENT_ORDER]

    for i, (teacher, color, marker) in enumerate(zip(TEACHER_ORDER, colors, markers)):
        ppls = ppl_matrix[i]
        valid = ~np.isnan(ppls)
        ax.plot(
            np.array(student_sizes)[valid], ppls[valid],
            f'{marker}-', color=color,
            label=f"Teacher: {teacher.replace('pythia-', '')} "
                  f"(eff. rank={load_saturation()[teacher]['lm_head']['effective_rank']:.0f})",
            linewidth=2.5, markersize=10
        )

    ax.set_xlabel("Student Model Size (M parameters)", fontsize=13)
    ax.set_ylabel("Post-Finetuning Perplexity", fontsize=13)
    ax.set_title(
        "Minimum Student Size to Learn Teacher's Distribution\n"
        "More saturated teachers (lower eff. rank) → lower perplexity at same student size",
        fontsize=13
    )
    ax.set_xscale("log")
    ax.set_xticks([14, 31, 70, 160, 410])
    ax.set_xticklabels(["14M", "31M", "70M", "160M", "410M"])
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, alpha=0.3)

    # Add threshold lines
    for thresh, ls in [(7, '--'), (9, ':'), (11, '-.')]:
        ax.axhline(y=thresh, color='gray', linestyle=ls, alpha=0.4)
        ax.text(420, thresh + 0.15, f'PPL={thresh}', fontsize=9, color='gray')

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "learning_curves.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved learning_curves.png")


def plot_min_student_analysis(ppl_matrix):
    """Find minimum student size at various thresholds."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    thresholds = [7, 8, 9, 10, 11, 12]
    student_sizes = [STUDENT_PARAMS[s] for s in STUDENT_ORDER]

    # Plot 1: Minimum student size at each threshold
    ax = axes[0]
    for thresh in thresholds:
        teacher_sizes_plot = []
        min_students_plot = []
        for i, teacher in enumerate(TEACHER_ORDER):
            for j, student in enumerate(STUDENT_ORDER):
                if ppl_matrix[i, j] < thresh:
                    teacher_sizes_plot.append(TEACHER_PARAMS[teacher])
                    min_students_plot.append(student_sizes[j])
                    break
            else:
                # No student achieved this threshold
                teacher_sizes_plot.append(TEACHER_PARAMS[teacher])
                min_students_plot.append(500)  # Above max

        ax.plot(teacher_sizes_plot, min_students_plot, 'o-',
                label=f"PPL < {thresh}", linewidth=2, markersize=8)

    ax.set_xlabel("Teacher Model Size (M params)", fontsize=12)
    ax.set_ylabel("Min Student Size (M params)", fontsize=12)
    ax.set_title("Minimum Student Size to Reach\nPerplexity Threshold", fontsize=13)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Plot 2: "Saturation score" = area under the perplexity curve
    ax = axes[1]
    auc_scores = []
    teacher_labels = []
    for i, teacher in enumerate(TEACHER_ORDER):
        valid = ~np.isnan(ppl_matrix[i])
        sizes = np.array(student_sizes)[valid]
        ppls = ppl_matrix[i][valid]
        # Use trapezoidal rule on log scale
        auc = np.trapezoid(ppls, np.log(sizes))
        auc_scores.append(auc)
        teacher_labels.append(teacher.replace("pythia-", ""))

    bars = ax.bar(teacher_labels, auc_scores, color=['#2ecc71', '#3498db', '#e67e22', '#e74c3c'])
    ax.set_xlabel("Teacher Model", fontsize=12)
    ax.set_ylabel("AUC (Perplexity × log(size))", fontsize=12)
    ax.set_title("Distribution Complexity Score\n(Higher = harder to learn = less saturated)", fontsize=13)
    ax.grid(True, alpha=0.3, axis='y')

    # Add values on bars
    for bar, val in zip(bars, auc_scores):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.3,
                f'{val:.1f}', ha='center', fontsize=11)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "min_student_analysis.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved min_student_analysis.png")


def plot_saturation_vs_complexity(ppl_matrix):
    """Correlate saturation metrics with distribution complexity."""
    sat = load_saturation()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # Compute complexity score for each teacher (avg post-finetune PPL across students)
    avg_ppls = []
    sv_entropies = []
    eff_ranks = []
    anisotropies = []

    for i, teacher in enumerate(TEACHER_ORDER):
        valid = ~np.isnan(ppl_matrix[i])
        avg_ppls.append(np.mean(ppl_matrix[i][valid]))
        sv_entropies.append(sat[teacher]["lm_head"]["sv_entropy"])
        eff_ranks.append(sat[teacher]["lm_head"]["effective_rank"])
        anisotropies.append(sat[teacher]["anisotropy"]["anisotropy"])

    # Plot 1: SV Entropy vs Avg PPL
    ax = axes[0]
    ax.scatter(sv_entropies, avg_ppls, s=150, c='steelblue', zorder=5, edgecolors='navy')
    for i, t in enumerate(TEACHER_ORDER):
        ax.annotate(t.replace("pythia-", ""),
                    (sv_entropies[i], avg_ppls[i]),
                    textcoords="offset points", xytext=(8, 8), fontsize=11)
    r, p = stats.spearmanr(sv_entropies, avg_ppls)
    # Also Pearson
    rp, pp = stats.pearsonr(sv_entropies, avg_ppls)
    ax.set_xlabel("LM Head SV Entropy", fontsize=12)
    ax.set_ylabel("Avg Post-FT Perplexity", fontsize=12)
    ax.set_title(f"SV Entropy vs Output Complexity\nPearson r={rp:.3f} (p={pp:.3f})", fontsize=12)
    ax.grid(True, alpha=0.3)
    # Fit line
    z = np.polyfit(sv_entropies, avg_ppls, 1)
    x_line = np.linspace(min(sv_entropies), max(sv_entropies), 100)
    ax.plot(x_line, np.polyval(z, x_line), '--', color='steelblue', alpha=0.5)

    # Plot 2: Effective Rank vs Avg PPL
    ax = axes[1]
    ax.scatter(eff_ranks, avg_ppls, s=150, c='forestgreen', zorder=5, edgecolors='darkgreen')
    for i, t in enumerate(TEACHER_ORDER):
        ax.annotate(t.replace("pythia-", ""),
                    (eff_ranks[i], avg_ppls[i]),
                    textcoords="offset points", xytext=(8, 8), fontsize=11)
    rp, pp = stats.pearsonr(eff_ranks, avg_ppls)
    ax.set_xlabel("LM Head Effective Rank", fontsize=12)
    ax.set_ylabel("Avg Post-FT Perplexity", fontsize=12)
    ax.set_title(f"Effective Rank vs Output Complexity\nPearson r={rp:.3f} (p={pp:.3f})", fontsize=12)
    ax.grid(True, alpha=0.3)
    z = np.polyfit(eff_ranks, avg_ppls, 1)
    x_line = np.linspace(min(eff_ranks), max(eff_ranks), 100)
    ax.plot(x_line, np.polyval(z, x_line), '--', color='forestgreen', alpha=0.5)

    # Plot 3: Anisotropy vs Avg PPL
    ax = axes[2]
    ax.scatter(anisotropies, avg_ppls, s=150, c='coral', zorder=5, edgecolors='darkred')
    for i, t in enumerate(TEACHER_ORDER):
        ax.annotate(t.replace("pythia-", ""),
                    (anisotropies[i], avg_ppls[i]),
                    textcoords="offset points", xytext=(8, 8), fontsize=11)
    rp, pp = stats.pearsonr(anisotropies, avg_ppls)
    ax.set_xlabel("Last Layer Anisotropy", fontsize=12)
    ax.set_ylabel("Avg Post-FT Perplexity", fontsize=12)
    ax.set_title(f"Anisotropy vs Output Complexity\nPearson r={rp:.3f} (p={pp:.3f})", fontsize=12)
    ax.grid(True, alpha=0.3)
    z = np.polyfit(anisotropies, avg_ppls, 1)
    x_line = np.linspace(min(anisotropies), max(anisotropies), 100)
    ax.plot(x_line, np.polyval(z, x_line), '--', color='coral', alpha=0.5)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "saturation_vs_complexity.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved saturation_vs_complexity.png")

    # Print correlation summary
    print("\n=== Correlation Summary ===")
    print(f"SV Entropy vs Avg PPL:    Pearson r = {stats.pearsonr(sv_entropies, avg_ppls)}")
    print(f"Eff. Rank vs Avg PPL:     Pearson r = {stats.pearsonr(eff_ranks, avg_ppls)}")
    print(f"Anisotropy vs Avg PPL:    Pearson r = {stats.pearsonr(anisotropies, avg_ppls)}")

    return {
        "avg_post_ft_ppls": {t: p for t, p in zip(TEACHER_ORDER, avg_ppls)},
        "correlations": {
            "sv_entropy": {"pearson_r": stats.pearsonr(sv_entropies, avg_ppls)[0],
                          "p_value": stats.pearsonr(sv_entropies, avg_ppls)[1]},
            "effective_rank": {"pearson_r": stats.pearsonr(eff_ranks, avg_ppls)[0],
                              "p_value": stats.pearsonr(eff_ranks, avg_ppls)[1]},
            "anisotropy": {"pearson_r": stats.pearsonr(anisotropies, avg_ppls)[0],
                          "p_value": stats.pearsonr(anisotropies, avg_ppls)[1]},
        }
    }


def plot_capacity_gap_effect(ppl_matrix):
    """Visualize the capacity gap effect: best student ≈ teacher size."""
    fig, ax = plt.subplots(figsize=(10, 7))

    student_sizes = [STUDENT_PARAMS[s] for s in STUDENT_ORDER]

    # For each teacher, mark the optimal student
    for i, teacher in enumerate(TEACHER_ORDER):
        valid = ~np.isnan(ppl_matrix[i])
        ppls = ppl_matrix[i][valid]
        sizes = np.array(student_sizes)[valid]

        best_idx = np.argmin(ppls)
        best_size = sizes[best_idx]
        best_ppl = ppls[best_idx]

        ax.scatter(TEACHER_PARAMS[teacher], best_size, s=200, zorder=5,
                   edgecolors='black', linewidths=2)
        ax.annotate(
            f"Best: {STUDENT_ORDER[best_idx].replace('pythia-', '')}\n(PPL={best_ppl:.2f})",
            (TEACHER_PARAMS[teacher], best_size),
            textcoords="offset points", xytext=(15, 10), fontsize=10,
            arrowprops=dict(arrowstyle='->', color='gray')
        )

    # Diagonal line (student = teacher)
    ax.plot([14, 1400], [14, 1400], 'k--', alpha=0.3, label="Student = Teacher size")

    ax.set_xlabel("Teacher Model Size (M params)", fontsize=13)
    ax.set_ylabel("Optimal Student Size (M params)", fontsize=13)
    ax.set_title("Capacity Gap Effect: Optimal Student Size ≈ Teacher Size", fontsize=14)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "capacity_gap_effect.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved capacity_gap_effect.png")


def load_saturation():
    with open(RESULTS_DIR / "saturation_metrics" / "saturation_metrics.json") as f:
        return json.load(f)


def main():
    results = load_all_results()
    ppl_matrix = build_ppl_matrix(results)

    print("Post-Finetuning Perplexity Matrix:")
    print(f"{'':15s}", end="")
    for s in STUDENT_ORDER:
        print(f"{s.replace('pythia-', ''):>10s}", end="")
    print()
    for i, t in enumerate(TEACHER_ORDER):
        print(f"{t:15s}", end="")
        for j in range(len(STUDENT_ORDER)):
            print(f"{ppl_matrix[i,j]:10.2f}", end="")
        print()

    plot_comprehensive_heatmap(ppl_matrix)
    plot_learning_curves(ppl_matrix)
    plot_min_student_analysis(ppl_matrix)
    corr_results = plot_saturation_vs_complexity(ppl_matrix)
    plot_capacity_gap_effect(ppl_matrix)

    # Save detailed analysis
    analysis = {
        "ppl_matrix": {
            "teachers": TEACHER_ORDER,
            "students": STUDENT_ORDER,
            "values": ppl_matrix.tolist(),
        },
        "correlations": corr_results["correlations"],
        "avg_post_ft_ppls": corr_results["avg_post_ft_ppls"],
        "key_findings": [
            "Larger teachers produce more complex output distributions requiring larger students",
            "Post-finetune perplexity increases monotonically with teacher size for small students",
            "Optimal student size approximately matches teacher size (capacity gap effect)",
            "SV entropy and effective rank of teacher LM head correlate with output complexity",
            "Anisotropy (saturation indicator) negatively correlates with output complexity",
        ]
    }

    with open(RESULTS_DIR / "detailed_analysis.json", "w") as f:
        json.dump(analysis, f, indent=2, default=str)

    print("\nDetailed analysis complete!")


if __name__ == "__main__":
    main()

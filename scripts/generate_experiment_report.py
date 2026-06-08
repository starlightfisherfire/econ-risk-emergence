#!/usr/bin/env python3
"""Generate experiment report from master experiment output.

Reads a master_experiment_TIMESTAMP/ directory and produces:
- Summary tables (CSV)
- Cross-experiment comparison plots (PNG)
- LaTeX-ready table snippets

Usage:
    python scripts/generate_experiment_report.py runs/master_experiment_TIMESTAMP/
"""

from __future__ import annotations

import sys
import json
import csv
import argparse
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_experiment_data(run_dir: Path) -> dict:
    """Load all data from a master experiment run directory."""
    data = {}

    # M1: Direction 1
    m1_dir = run_dir / "M1_direction1_consolidation"
    if m1_dir.exists():
        data["M1"] = {}
        for csv_file in ["e2_death_penalty.csv", "absorption_ablation.csv"]:
            fpath = m1_dir / csv_file
            if fpath.exists():
                with open(fpath) as f:
                    data["M1"][csv_file.replace(".csv", "")] = list(csv.DictReader(f))

    # M2: Direction 2
    m2_dir = run_dir / "M2_direction2_matrix"
    if m2_dir.exists():
        data["M2"] = {}
        summary_path = m2_dir / "summary.csv"
        if summary_path.exists():
            with open(summary_path) as f:
                data["M2"]["summary"] = list(csv.DictReader(f))

    # M3: Switch Cost
    m3_dir = run_dir / "M3_switch_cost_sensitivity"
    if m3_dir.exists():
        sens_path = m3_dir / "sensitivity.csv"
        if sens_path.exists():
            with open(sens_path) as f:
                data["M3"] = {"sensitivity": list(csv.DictReader(f))}

    # M4: Cross Survival
    m4_dir = run_dir / "M4_cross_survival_pressure"
    if m4_dir.exists():
        comp_path = m4_dir / "comparison.csv"
        if comp_path.exists():
            with open(comp_path) as f:
                data["M4"] = {"comparison": list(csv.DictReader(f))}

    # M5: Cross Absorption
    m5_dir = run_dir / "M5_cross_absorption_dependency"
    if m5_dir.exists():
        comp_path = m5_dir / "comparison.csv"
        if comp_path.exists():
            with open(comp_path) as f:
                data["M5"] = {"comparison": list(csv.DictReader(f))}

    return data


def print_m1_summary(data: dict):
    """Print M1 (Direction 1) summary."""
    print("\n" + "=" * 60)
    print("M1: Direction 1 Consolidation")
    print("=" * 60)

    m1 = data.get("M1", {})

    # E2 Death Penalty
    dp_data = m1.get("e2_death_penalty", [])
    if dp_data:
        print("\nE2 Death Penalty Sweep:")
        print(f"{'Death Penalty':>14} | {'α':>6} | {'Survival':>8} | {'Wealth Mean':>11}")
        print("-" * 50)
        for row in dp_data:
            dp = int(float(row["death_penalty"]))
            alpha = float(row["alpha_approx"])
            surv = float(row["survival_rate"])
            wealth = float(row.get("final_wealth_mean", 0))
            print(f"{dp:>14d} | {alpha:>6.2f} | {surv:>8.3f} | {wealth:>11.3f}")

    # Absorption Ablation
    ab_data = m1.get("absorption_ablation", [])
    if ab_data:
        print("\nAbsorption Ablation:")
        print(f"{'Condition':>10} | {'Absorb':>8} | {'α*':>6} | {'Survival':>8}")
        print("-" * 45)
        for row in ab_data:
            cond = row.get("condition", "")
            absorb = row.get("absorb", "")
            alpha = float(row.get("best_alpha", 0))
            surv = float(row.get("best_survival", 0))
            print(f"{cond:>10} | {absorb:>8} | {alpha:>6.3f} | {surv:>8.3f}")


def print_m2_summary(data: dict):
    """Print M2 summary."""
    print("\n" + "=" * 60)
    print("M2: Direction 2 Full Matrix")
    print("=" * 60)

    m2 = data.get("M2", {}).get("summary", [])
    if not m2:
        print("  No M2 data found")
        return

    print(f"\n{'Variant':>20} | {'Fitness':>14} | {'Trait Var':>10} | {'Surv Mean':>10}")
    print("-" * 65)
    for row in m2:
        variant = row.get("variant", "")
        fit_mean = float(row.get("mean_fitness_mean", 0))
        fit_std = float(row.get("mean_fitness_std", 0))
        trait_var = float(row.get("trait_variance_mean", 0))
        surv = float(row.get("survival_steps_mean_mean", 0))
        print(f"{variant:>20} | {fit_mean:>7.1f}±{fit_std:<5.1f} | {trait_var:>10.4f} | {surv:>10.1f}")


def print_m3_summary(data: dict):
    """Print M3 sensitivity."""
    print("\n" + "=" * 60)
    print("M3: Switch Cost Sensitivity")
    print("=" * 60)

    m3 = data.get("M3", {}).get("sensitivity", [])
    if not m3:
        print("  No M3 data found")
        return

    print(f"\n{'Switch Cost':>12} | {'Fitness':>8} | {'Trait Var':>10} | {'Survival':>9}")
    print("-" * 50)
    for row in m3:
        sc = float(row.get("switch_cost", 0))
        fit = float(row.get("mean_fitness", 0))
        tv = float(row.get("trait_variance", 0))
        surv = float(row.get("survival_steps_mean", 0))
        print(f"{sc:>12.2f} | {fit:>8.2f} | {tv:>10.4f} | {surv:>9.1f}")


def print_m4_summary(data: dict):
    """Print M4 cross comparison."""
    print("\n" + "=" * 60)
    print("M4: Cross-Direction — Survival Pressure")
    print("=" * 60)

    m4 = data.get("M4", {}).get("comparison", [])
    if not m4:
        print("  No M4 data found")
        return

    print(f"\n{'dp':>6} | {'D1 α*':>6} | {'D1 Surv':>8} | {'D2 Spec':>8} | {'D2 Surv':>8}")
    print("-" * 50)
    for row in m4:
        dp = int(float(row.get("death_penalty", 0)))
        d1_alpha = float(row.get("D1_alpha_optimal", 0))
        d1_surv = float(row.get("D1_survival_rate", 0))
        d2_spec = float(row.get("D2_specialization_mean", 0))
        d2_surv = float(row.get("D2_survival_rate", 0))
        print(f"{dp:>6d} | {d1_alpha:>6.2f} | {d1_surv:>8.3f} | {d2_spec:>8.3f} | {d2_surv:>8.3f}")


def print_m5_summary(data: dict):
    """Print M5 absorption dependency."""
    print("\n" + "=" * 60)
    print("M5: Cross-Direction — Absorption Dependency")
    print("=" * 60)

    m5 = data.get("M5", {}).get("comparison", [])
    if not m5:
        print("  No M5 data found")
        return

    print(f"\n{'Absorb':>8} | {'D1 α*':>6} | {'D1 Anchor':>10} | {'D2 Spec':>8} | {'D2 Surv':>8}")
    print("-" * 55)
    for row in m5:
        absorb = row.get("absorb", "")
        d1_alpha = float(row.get("D1_best_alpha", 0))
        d1_anchor = float(row.get("D1_survival_range", 0))
        d2_spec = float(row.get("D2_specialization_mean", 0))
        d2_surv = float(row.get("D2_survival_rate", 0))
        print(f"{absorb:>8} | {d1_alpha:>6.2f} | {d1_anchor:>10.3f} | {d2_spec:>8.3f} | {d2_surv:>8.3f}")


def generate_latex_tables(data: dict, output_dir: Path):
    """Generate LaTeX table snippets."""
    tex = []

    # M1: Death Penalty Table
    dp_data = data.get("M1", {}).get("e2_death_penalty", [])
    if dp_data:
        tex.append("% Table: Death Penalty → Risk Behavior (M1)")
        tex.append(r"\begin{table}[h]")
        tex.append(r"\centering")
        tex.append(r"\caption{Death Penalty Monotonically Determines Risk Behavior}")
        tex.append(r"\begin{tabular}{ccc}")
        tex.append(r"\toprule")
        tex.append(r"Death Penalty & Learned $\alpha$ & Survival Rate \\")
        tex.append(r"\midrule")
        for row in dp_data:
            dp = int(float(row["death_penalty"]))
            alpha = float(row["alpha_approx"])
            surv = float(row["survival_rate"])
            tex.append(f"${dp}$ & ${alpha:.2f}$ & ${surv:.3f}$ \\\\")
        tex.append(r"\bottomrule")
        tex.append(r"\end{tabular}")
        tex.append(r"\end{table}")
        tex.append("")

    # M2: Ablation Table
    m2_data = data.get("M2", {}).get("summary", [])
    if m2_data:
        tex.append("% Table: Division of Labor Ablation Matrix (M2)")
        tex.append(r"\begin{table}[h]")
        tex.append(r"\centering")
        tex.append(r"\caption{Division of Labor Ablation Results}")
        tex.append(r"\begin{tabular}{lccc}")
        tex.append(r"\toprule")
        tex.append(r"Variant & Fitness & Trait Variance & Survival Steps \\")
        tex.append(r"\midrule")
        for row in m2_data:
            variant = row.get("variant", "").replace("_", "\\_")
            fit = f"{float(row.get('mean_fitness_mean', 0)):.1f}$\\pm${float(row.get('mean_fitness_std', 0)):.1f}"
            tv = f"{float(row.get('trait_variance_mean', 0)):.4f}"
            surv = f"{float(row.get('survival_steps_mean_mean', 0)):.1f}"
            tex.append(f"{variant} & ${fit}$ & ${tv}$ & ${surv}$ \\\\")
        tex.append(r"\bottomrule")
        tex.append(r"\end{tabular}")
        tex.append(r"\end{table}")
        tex.append("")

    # Write
    tex_path = output_dir / "tables.tex"
    with open(tex_path, "w") as f:
        f.write("\n".join(tex))
    print(f"\nLaTeX tables saved: {tex_path}")


def generate_figures(data: dict, output_dir: Path):
    """Generate comparison figures using matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping figures")
        return

    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # M1: Death Penalty monotonic chain
    dp_data = data.get("M1", {}).get("e2_death_penalty", [])
    if dp_data:
        dps = [int(float(r["death_penalty"])) for r in dp_data]
        alphas = [float(r["alpha_approx"]) for r in dp_data]
        survs = [float(r["survival_rate"]) for r in dp_data]

        fig, ax1 = plt.subplots(figsize=(8, 5))
        ax1.plot(dps, alphas, "b-o", linewidth=2, markersize=8, label=r"Optimal $\alpha$")
        ax1.set_xlabel("Death Penalty", fontsize=12)
        ax1.set_ylabel(r"Optimal $\alpha$", color="b", fontsize=12)
        ax1.tick_params(axis="y", labelcolor="b")

        ax2 = ax1.twinx()
        ax2.plot(dps, survs, "r--s", linewidth=2, markersize=8, label="Survival Rate")
        ax2.set_ylabel("Survival Rate", color="r", fontsize=12)
        ax2.tick_params(axis="y", labelcolor="r")

        ax1.set_title("Death Penalty → Risk Behavior (Monotonic Chain)", fontsize=14)
        ax1.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(figures_dir / "M1_death_penalty_monotonic.png", dpi=150)
        plt.close()
        print(f"  Figure: {figures_dir / 'M1_death_penalty_monotonic.png'}")

    # M3: Switch Cost Phase Transition
    m3_data = data.get("M3", {}).get("sensitivity", [])
    if m3_data:
        scs = [float(r["switch_cost"]) for r in m3_data]
        trait_vars = [float(r["trait_variance"]) for r in m3_data]
        survs = [float(r["survival_steps_mean"]) for r in m3_data]

        fig, ax1 = plt.subplots(figsize=(8, 5))
        ax1.plot(scs, trait_vars, "g-o", linewidth=2, markersize=8, label="Trait Variance")
        ax1.set_xlabel("Switch Cost", fontsize=12)
        ax1.set_ylabel("Trait Variance", color="g", fontsize=12)
        ax1.tick_params(axis="y", labelcolor="g")
        ax1.set_xscale("log")

        ax2 = ax1.twinx()
        ax2.plot(scs, survs, "orange--s", linewidth=2, markersize=8, label="Survival Steps")
        ax2.set_ylabel("Mean Survival Steps", color="orange", fontsize=12)
        ax2.tick_params(axis="y", labelcolor="orange")

        ax1.set_title("Switch Cost Sensitivity: Specialization Phase Transition", fontsize=14)
        ax1.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(figures_dir / "M3_switch_cost_phase.png", dpi=150)
        plt.close()
        print(f"  Figure: {figures_dir / 'M3_switch_cost_phase.png'}")

    # M4: Cross-Direction Comparison
    m4_data = data.get("M4", {}).get("comparison", [])
    if m4_data:
        dps = [int(float(r["death_penalty"])) for r in m4_data]
        d1_alpha = [float(r["D1_alpha_optimal"]) for r in m4_data]
        d2_spec = [float(r["D2_specialization_mean"]) for r in m4_data]

        fig, ax1 = plt.subplots(figsize=(8, 5))
        ax1.plot(dps, d1_alpha, "b-o", linewidth=2, markersize=8, label=r"D1: Optimal $\alpha$")
        ax1.set_xlabel("Death Penalty", fontsize=12)
        ax1.set_ylabel(r"D1: Optimal $\alpha$", color="b", fontsize=12)
        ax1.tick_params(axis="y", labelcolor="b")

        ax2 = ax1.twinx()
        ax2.plot(dps, d2_spec, "r--s", linewidth=2, markersize=8, label="D2: Specialization Index")
        ax2.set_ylabel("D2: Specialization Index", color="r", fontsize=12)
        ax2.tick_params(axis="y", labelcolor="r")

        ax1.set_title("Cross-Direction: Survival Pressure Drives Both Risk and Specialization", fontsize=14)
        ax1.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(figures_dir / "M4_survival_pressure_cross.png", dpi=150)
        plt.close()
        print(f"  Figure: {figures_dir / 'M4_survival_pressure_cross.png'}")

    # M5: Absorption Dependency
    m5_data = data.get("M5", {}).get("comparison", [])
    if m5_data:
        labels = [r.get("absorb", "") for r in m5_data]
        d1_anchor = [float(r.get("D1_survival_range", 0)) for r in m5_data]
        d2_spec = [float(r.get("D2_specialization_mean", 0)) for r in m5_data]

        x = np.arange(len(labels))
        width = 0.35

        fig, ax = plt.subplots(figsize=(7, 5))
        bars1 = ax.bar(x - width/2, d1_anchor, width, label="D1: Survival Range (Anchor)", color="steelblue")
        ax2 = ax.twinx()
        bars2 = ax2.bar(x + width/2, d2_spec, width, label="D2: Specialization Index", color="coral")

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("D1: Survival Range (higher = stronger anchor)", fontsize=11)
        ax2.set_ylabel("D2: Specialization Index", fontsize=11)
        ax.set_title("Absorption Dependency: Both Directions Require Absorbing State", fontsize=13)

        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

        fig.tight_layout()
        fig.savefig(figures_dir / "M5_absorption_dependency_cross.png", dpi=150)
        plt.close()
        print(f"  Figure: {figures_dir / 'M5_absorption_dependency_cross.png'}")


def main():
    parser = argparse.ArgumentParser(description="Generate Master Experiment Report")
    parser.add_argument("run_dir", type=str, help="Path to master experiment output directory")
    parser.add_argument("--latex", action="store_true", help="Generate LaTeX tables")
    parser.add_argument("--figures", action="store_true", help="Generate figures")
    parser.add_argument("--all", action="store_true", help="Generate everything (summary + latex + figures)")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        print(f"ERROR: Directory not found: {run_dir}")
        sys.exit(1)

    print(f"Loading data from: {run_dir}")
    data = load_experiment_data(run_dir)

    if not data:
        print("No experiment data found!")
        sys.exit(1)

    # Always print summaries
    print_m1_summary(data)
    print_m2_summary(data)
    print_m3_summary(data)
    print_m4_summary(data)
    print_m5_summary(data)

    # Optional: LaTeX
    if args.latex or args.all:
        generate_latex_tables(data, run_dir)

    # Optional: Figures
    if args.figures or args.all:
        generate_figures(data, run_dir)


if __name__ == "__main__":
    main()

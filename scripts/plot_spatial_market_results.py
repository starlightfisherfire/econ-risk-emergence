#!/usr/bin/env python3
"""Plot Spatial Market experiment results.

Generates a multi-panel figure from experiment output (metrics.json,
trades.csv, prices.csv, positions.csv).

Usage:
    python scripts/plot_spatial_market_results.py --input runs/spatial_market_base_20250101_120000
    python scripts/plot_spatial_market_results.py --input runs/spatial_market_base_20250101_120000 --output my_plots/
"""

from __future__ import annotations

import sys
import json
import argparse
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Graceful matplotlib import
try:
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("WARNING: matplotlib not available. Plotting disabled.")


def load_metrics(metrics_path: Path) -> dict:
    """Load metrics.json and flatten if it's a list of repeats."""
    with open(metrics_path) as f:
        data = json.load(f)

    if isinstance(data, list):
        # Multi-repeat: average numeric fields
        result = {}
        for key in data[0].keys():
            values = [d.get(key, 0) for d in data if isinstance(d.get(key), (int, float))]
            if values:
                result[key] = float(np.mean(values))
            else:
                result[key] = data[0][key]
        result["_n_repeats"] = len(data)
        return result
    elif isinstance(data, dict) and "liquidity" in data:
        # Old nested format
        return flatten_nested(data)
    return data


def flatten_nested(data: dict) -> dict:
    """Flatten old-style nested metrics dict."""
    result = {}
    for section, section_data in data.items():
        if isinstance(section_data, dict):
            for k, v in section_data.items():
                result[f"{section}_{k}"] = v
        else:
            result[section] = section_data
    return result


def load_trades(trades_path: Path) -> dict:
    """Load trades.csv into arrays."""
    import csv
    prices_A = []
    prices_B = []
    distances = []
    costs = []

    with open(trades_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            good = row.get("good", "")
            price = float(row.get("clearing_price", 0))
            dist = float(row.get("distance", 0))
            cost = float(row.get("transaction_cost", 0))

            distances.append(dist)
            costs.append(cost)
            if good == "A":
                prices_A.append(price)
            elif good == "B":
                prices_B.append(price)

    return {
        "prices_A": np.array(prices_A),
        "prices_B": np.array(prices_B),
        "distances": np.array(distances),
        "costs": np.array(costs),
    }


def load_positions(positions_path: Path) -> dict:
    """Load positions.csv into arrays."""
    import csv
    xs = []
    ys = []
    wealths = []
    alive = []

    with open(positions_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            xs.append(float(row.get("x", 0)))
            ys.append(float(row.get("y", 0)))
            wealths.append(float(row.get("wealth", 0)))
            alive.append(int(row.get("alive", 0)))

    return {
        "x": np.array(xs),
        "y": np.array(ys),
        "wealth": np.array(wealths),
        "alive": np.array(alive, dtype=bool),
    }


def plot_market_summary(
    metrics: dict,
    trades: dict,
    positions: dict,
    output_dir: Path,
    config_name: str,
):
    """Generate multi-panel summary plot."""
    if not HAS_MPL:
        print("Skipping plot: matplotlib not available.")
        return

    fig, axes = plt.subplots(3, 3, figsize=(16, 14))
    fig.suptitle(f"Spatial Market Results — {config_name}", fontsize=14, fontweight="bold")

    # ── Panel 1: Key metrics text ──
    ax = axes[0, 0]
    ax.axis("off")
    lines = [
        f"n_agents: {metrics.get('n_agents', '?')}",
        f"n_trades: {metrics.get('n_trades', '?')}",
        f"survival_rate: {metrics.get('survival_rate', 0):.3f}",
        f"n_alive: {metrics.get('n_alive', '?')}",
        f"mean_wealth: {metrics.get('mean_wealth', 0):.3f}",
        f"median_wealth: {metrics.get('median_wealth', 0):.3f}",
        f"gini_wealth: {metrics.get('gini_wealth', 0):.3f}",
        f"gini_energy: {metrics.get('gini_energy', 0):.3f}",
        f"mean_energy: {metrics.get('mean_energy', 0):.3f}",
    ]
    for i, line in enumerate(lines):
        ax.text(0.05, 0.95 - i * 0.10, line, transform=ax.transAxes,
                fontsize=10, fontfamily="monospace")
    ax.set_title("Key Metrics", fontsize=11)

    # ── Panel 2: Price time series ──
    ax = axes[0, 1]
    if len(trades["prices_A"]) > 0:
        ax.plot(trades["prices_A"], "o-", alpha=0.4, markersize=2, label="Good A")
    if len(trades["prices_B"]) > 0:
        ax.plot(trades["prices_B"], "s-", alpha=0.4, markersize=2, label="Good B")
    ax.set_xlabel("Trade index")
    ax.set_ylabel("Clearing price")
    ax.set_title("Price Time Series")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # ── Panel 3: Price histograms ──
    ax = axes[0, 2]
    if len(trades["prices_A"]) > 0:
        ax.hist(trades["prices_A"], bins=20, alpha=0.6, label="Good A", density=True)
    if len(trades["prices_B"]) > 0:
        ax.hist(trades["prices_B"], bins=20, alpha=0.6, label="Good B", density=True)
    ax.set_xlabel("Price")
    ax.set_ylabel("Density")
    ax.set_title("Price Distribution")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # ── Panel 4: Distance histogram ──
    ax = axes[1, 0]
    if len(trades["distances"]) > 0:
        ax.hist(trades["distances"], bins=25, color="steelblue", edgecolor="white")
        ax.axvline(np.mean(trades["distances"]), color="red", linestyle="--",
                   label=f"mean={np.mean(trades['distances']):.2f}")
    ax.set_xlabel("Transaction distance")
    ax.set_ylabel("Count")
    ax.set_title("Transaction Distance Distribution")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # ── Panel 5: Transaction cost vs distance ──
    ax = axes[1, 1]
    if len(trades["distances"]) > 0 and len(trades["costs"]) > 0:
        ax.scatter(trades["distances"], trades["costs"], alpha=0.3, s=10)
    ax.set_xlabel("Distance")
    ax.set_ylabel("Transaction cost")
    ax.set_title("Transaction Cost vs Distance")
    ax.grid(True, alpha=0.3)

    # ── Panel 6: Wealth distribution ──
    ax = axes[1, 2]
    alive_wealth = positions["wealth"][positions["alive"]]
    if len(alive_wealth) > 0:
        ax.hist(alive_wealth, bins=25, color="forestgreen", edgecolor="white")
        ax.axvline(metrics.get("mean_wealth", np.mean(alive_wealth)),
                   color="red", linestyle="--", label=f"mean={np.mean(alive_wealth):.2f}")
    ax.set_xlabel("Wealth")
    ax.set_ylabel("Count")
    ax.set_title("Wealth Distribution (Alive Agents)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # ── Panel 7: Agent positions ──
    ax = axes[2, 0]
    alive_pos = positions["alive"]
    if np.any(alive_pos):
        ax.scatter(positions["x"][alive_pos], positions["y"][alive_pos],
                   c=positions["wealth"][alive_pos], cmap="YlOrRd",
                   s=40, edgecolors="black", linewidth=0.5, label="Alive")
    dead_pos = ~positions["alive"]
    if np.any(dead_pos):
        ax.scatter(positions["x"][dead_pos], positions["y"][dead_pos],
                   c="gray", s=20, marker="x", label="Dead")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title("Agent Positions (colored by wealth)")
    ax.legend(fontsize=8)
    ax.set_xlim(0, metrics.get("world_size", 10))
    ax.set_ylim(0, metrics.get("world_size", 10))
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    # ── Panel 8: Spatial metrics ──
    ax = axes[2, 1]
    ax.axis("off")
    lines = [
        f"n_clusters: {metrics.get('n_clusters', '?')}",
        f"max_cluster_size: {metrics.get('max_cluster_size', '?')}",
        f"top_region_trade_share: {metrics.get('top_region_trade_share', 0):.3f}",
        f"",
        f"Network:",
        f"  mean_degree: {metrics.get('trade_network_mean_degree', 0):.2f}",
        f"  centralization: {metrics.get('trade_network_centralization', 0):.3f}",
        f"  n_components: {metrics.get('trade_network_n_components', '?')}",
        f"  largest_comp: {metrics.get('trade_network_largest_component', '?')}",
    ]
    for i, line in enumerate(lines):
        ax.text(0.05, 0.95 - i * 0.10, line, transform=ax.transAxes,
                fontsize=10, fontfamily="monospace")
    ax.set_title("Spatial & Network", fontsize=11)

    # ── Panel 9: Price convergence indicator ──
    ax = axes[2, 2]
    ax.axis("off")
    price_var_A = metrics.get("price_variance_A", 0)
    price_var_B = metrics.get("price_variance_B", 0)
    price_cv_A = metrics.get("price_cv_A", 0)
    price_cv_B = metrics.get("price_cv_B", 0)
    lop_A = metrics.get("lop_weak_convergence_A", False)
    lop_B = metrics.get("lop_weak_convergence_B", False)

    lines = [
        f"Price Dispersion:",
        f"  variance A: {price_var_A:.4f}",
        f"  variance B: {price_var_B:.4f}",
        f"  CV A: {price_cv_A:.4f}",
        f"  CV B: {price_cv_B:.4f}",
        f"",
        f"LOP Weak Convergence:",
        f"  Good A: {'✓' if lop_A else '✗'}",
        f"  Good B: {'✓' if lop_B else '✗'}",
        f"",
        f"Transaction:",
        f"  cost_mode: {metrics.get('transaction_cost_mode', '?')}",
        f"  kappa: {metrics.get('kappa', '?')}",
        f"  avg_dist: {metrics.get('average_transaction_distance', 0):.3f}",
    ]
    for i, line in enumerate(lines):
        ax.text(0.05, 0.95 - i * 0.07, line, transform=ax.transAxes,
                fontsize=9, fontfamily="monospace")
    ax.set_title("Prices & Costs", fontsize=11)

    plt.tight_layout()
    fig.savefig(output_dir / "market_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: market_summary.png")


def main():
    parser = argparse.ArgumentParser(description="Plot Spatial Market results")
    parser.add_argument("--input", type=str, required=True,
                        help="Path to experiment output directory")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory for plots (default: same as input)")
    args = parser.parse_args()

    input_dir = Path(args.input)
    if not input_dir.is_dir():
        print(f"ERROR: Input directory not found: {input_dir}")
        sys.exit(1)

    output_dir = Path(args.output) if args.output else input_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    config_name = input_dir.name

    # Load data
    metrics_path = input_dir / "metrics.json"
    if not metrics_path.exists():
        print(f"ERROR: metrics.json not found in {input_dir}")
        sys.exit(1)

    metrics = load_metrics(metrics_path)

    # For multi-repeat, try to find first repeat directory
    trades_path = input_dir / "trades.csv"
    positions_path = input_dir / "positions.csv"

    if not trades_path.exists():
        # Look for repeat subdirectories
        repeat_dirs = sorted(input_dir.glob("repeat_*"))
        if repeat_dirs:
            trades_path = repeat_dirs[0] / "trades.csv"
            positions_path = repeat_dirs[0] / "positions.csv"

    trades = {}
    positions = {}

    if trades_path.exists():
        trades = load_trades(trades_path)
    else:
        print(f"WARNING: trades.csv not found")

    if positions_path.exists():
        positions = load_positions(positions_path)
    else:
        print(f"WARNING: positions.csv not found")

    # Generate plots
    print(f"\nGenerating plots for: {config_name}")

    if HAS_MPL and trades and positions:
        plot_market_summary(metrics, trades, positions, output_dir, config_name)
    elif not HAS_MPL:
        print("matplotlib not available — skipping plots")
    else:
        print("Missing data — skipping plots")
        print(f"  trades: {bool(trades)}, positions: {bool(positions)}")

    print(f"\nDone. Plots in: {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

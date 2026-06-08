#!/usr/bin/env python3
"""Analyze spatial market experiment results.

Standalone script that loads saved run outputs (metrics.json, trades.csv,
prices.csv, positions.csv) and prints summary statistics.  Supports
single-run analysis and side-by-side comparison of multiple runs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_metrics(run_dir: str | Path) -> dict[str, Any]:
    """Load metrics.json from a run directory."""
    path = Path(run_dir) / "metrics.json"
    if not path.exists():
        raise FileNotFoundError(f"metrics.json not found in {run_dir}")
    with open(path) as f:
        return json.load(f)


def load_trades(run_dir: str | Path) -> list[dict]:
    """Load trades.csv as a list of dicts."""
    import csv

    path = Path(run_dir) / "trades.csv"
    if not path.exists():
        return []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def load_prices(run_dir: str | Path) -> dict[str, list[float]]:
    """Load prices.csv, returning {'price_A': [...], 'price_B': [...]}."""
    import csv

    path = Path(run_dir) / "prices.csv"
    if not path.exists():
        return {"price_A": [], "price_B": []}

    data: dict[str, list[float]] = {"price_A": [], "price_B": []}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if "price_A" in row:
                data["price_A"].append(float(row["price_A"]))
            if "price_B" in row:
                data["price_B"].append(float(row["price_B"]))
    return data


def load_positions(run_dir: str | Path) -> dict[int, np.ndarray]:
    """Load positions.csv, indexed by time-step.

    Returns
    -------
    dict[int, np.ndarray]
        Mapping t → array of shape (n_agents, 2).
    """
    import csv

    path = Path(run_dir) / "positions.csv"
    if not path.exists():
        return {}

    positions_by_t: dict[int, list[tuple[float, float]]] = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t = int(row["t"])
            agent_id = int(row["agent_id"])
            x = float(row["x"])
            y = float(row["y"])
            if t not in positions_by_t:
                positions_by_t[t] = []
            # Ensure list is long enough
            while len(positions_by_t[t]) <= agent_id:
                positions_by_t[t].append((float("nan"), float("nan")))
            positions_by_t[t][agent_id] = (x, y)

    return {t: np.array(coords, dtype=np.float64) for t, coords in positions_by_t.items()}


def load_results(run_dir: str | Path) -> dict[str, Any]:
    """Load all results from a run directory.

    Parameters
    ----------
    run_dir : str or Path

    Returns
    -------
    dict
        Keys: ``metrics``, ``trades``, ``prices``, ``positions``,
        ``run_dir``.
    """
    run_dir = Path(run_dir)
    return {
        "run_dir": str(run_dir),
        "metrics": load_metrics(run_dir),
        "trades": load_trades(run_dir),
        "prices": load_prices(run_dir),
        "positions": load_positions(run_dir),
    }


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def analyze_run(run_dir: str | Path) -> None:
    """Compute and print summary statistics for a single run.

    Parameters
    ----------
    run_dir : str or Path
        Path to the run output directory.
    """
    data = load_results(run_dir)
    metrics = data["metrics"]
    trades = data["trades"]
    prices = data["prices"]

    print("=" * 60)
    print(f"Run: {data['run_dir']}")
    print("=" * 60)

    # ── Survival ──────────────────────────────────────────────────────
    surv = metrics.get("survival", {})
    print(f"\n📊 Survival & Welfare")
    print(f"  Survival rate     : {surv.get('survival_rate', 'N/A'):.3f}")
    print(f"  Mean energy       : {surv.get('mean_energy', 'N/A'):.3f}")
    print(f"  Mean wealth       : {surv.get('mean_wealth', 'N/A'):.3f}")
    print(f"  Gini wealth       : {surv.get('gini_wealth', 'N/A'):.3f}")

    # ── Liquidity ─────────────────────────────────────────────────────
    liq = metrics.get("liquidity", {})
    print(f"\n💧 Liquidity")
    print(f"  Trades executed   : {liq.get('n_trades', 0)}")
    print(f"  Candidates        : {liq.get('n_candidates', 0)}")
    print(f"  Match rate        : {liq.get('match_rate', 0):.3f}")
    print(f"  Avg trade dist    : {liq.get('avg_transaction_distance', 0):.3f}")
    vol = liq.get("trade_volume", {})
    for g, v in vol.items():
        print(f"  Volume {g}         : {v:.1f}")

    # ── Prices ────────────────────────────────────────────────────────
    pstats = metrics.get("prices", {})
    print(f"\n💰 Prices")
    for g in ["A", "B"]:
        pg = pstats.get(g, {})
        print(f"  {g} mean           : {pg.get('mean', 'N/A'):.4f}")
        print(f"  {g} variance       : {pg.get('variance', 'N/A'):.4f}")
        print(f"  {g} CV             : {pg.get('cv', 'N/A'):.4f}")

    lop = pstats.get("law_of_one_price", {})
    print(f"  LOP converged?    : {lop.get('converged', 'N/A')}")
    print(f"  LOP trailing var  : {lop.get('trailing_variance', 'N/A')}")

    # ── Spatial ───────────────────────────────────────────────────────
    spat = metrics.get("spatial", {})
    print(f"\n🗺️  Spatial")
    print(f"  Clusters          : {spat.get('n_clusters', 'N/A')}")
    sizes = spat.get("cluster_sizes", [])
    print(f"  Cluster sizes     : {sizes[:5]}{'...' if len(sizes) > 5 else ''}")
    print(f"  Top region share  : {spat.get('top_region_trade_share', 'N/A'):.3f}")
    print(f"  Moran wealth proxy: {spat.get('moran_wealth_proxy', 'N/A'):.3f}")

    # ── Network ───────────────────────────────────────────────────────
    net = metrics.get("network", {})
    print(f"\n🔗 Network")
    print(f"  Total edges       : {net.get('total_edges', 'N/A')}")
    print(f"  Mean degree       : {net.get('mean_degree', 'N/A'):.2f}")
    print(f"  Largest component : {net.get('largest_component_size', 'N/A')}")
    print(f"  Components        : {net.get('n_connected_components', 'N/A')}")

    # ── Meta ──────────────────────────────────────────────────────────
    meta = metrics.get("meta", {})
    print(f"\n⚙️  Config")
    print(f"  Agents            : {meta.get('n_agents', 'N/A')}")
    print(f"  World size        : {meta.get('world_size', 'N/A')}")
    print(f"  Cost mode         : {meta.get('transaction_cost_mode', 'N/A')}")
    print(f"  Kappa             : {meta.get('kappa', 'N/A')}")

    print()


def compare_runs(run_dirs: list[str], labels: list[str] | None = None) -> None:
    """Compare multiple runs side-by-side.

    Parameters
    ----------
    run_dirs : list of str
        Paths to run directories.
    labels : list of str or None
        Human-readable labels for each run.  Defaults to directory names.
    """
    if labels is None:
        labels = [Path(d).name for d in run_dirs]
    if len(labels) != len(run_dirs):
        raise ValueError("Number of labels must match number of run dirs.")

    all_data = [load_results(d) for d in run_dirs]

    # Build comparison table
    keys = [
        ("survival_rate", "survival", "survival_rate", "{:.3f}"),
        ("mean_wealth", "survival", "mean_wealth", "{:.3f}"),
        ("gini_wealth", "survival", "gini_wealth", "{:.3f}"),
        ("n_trades", "liquidity", "n_trades", "{}"),
        ("match_rate", "liquidity", "match_rate", "{:.3f}"),
        ("avg_trade_dist", "liquidity", "avg_transaction_distance", "{:.3f}"),
        ("price_A_mean", "prices", "A", lambda d: f"{d['prices'].get('A', {}).get('mean', 0):.4f}"),
        ("price_B_mean", "prices", "B", lambda d: f"{d['prices'].get('B', {}).get('mean', 0):.4f}"),
        ("n_clusters", "spatial", "n_clusters", "{}"),
        ("top_region_share", "spatial", "top_region_trade_share", "{:.3f}"),
        ("lop_converged", "prices", "law_of_one_price", lambda d: str(d['prices'].get('law_of_one_price', {}).get('converged', 'N/A'))),
    ]

    # Header
    col_width = 22
    header = f"{'Metric':<{col_width}}"
    for lbl in labels:
        header += f"{lbl:>{col_width}}"
    print(header)
    print("-" * len(header))

    for key_name, section, subkey, fmt in keys:
        row = f"{key_name:<{col_width}}"
        for data in all_data:
            metrics = data["metrics"]
            if callable(fmt):
                val = fmt(metrics)
            else:
                section_dict = metrics.get(section, {})
                if isinstance(subkey, str):
                    val = section_dict.get(subkey, "N/A")
                else:
                    val = "N/A"
                if isinstance(fmt, str) and isinstance(val, (int, float)):
                    val = fmt.format(val)
                else:
                    val = str(val)
            row += f"{val:>{col_width}}"
        print(row)

    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze spatial market experiment results."
    )
    parser.add_argument(
        "--run_dir", type=str, required=True,
        help="Path to run output directory.",
    )
    parser.add_argument(
        "--compare", nargs="*", default=None,
        help="Additional run directories for comparison.",
    )
    parser.add_argument(
        "--labels", nargs="*", default=None,
        help="Labels for comparison runs (must match --compare count).",
    )

    args = parser.parse_args()

    # Load and print single run
    analyze_run(args.run_dir)

    # Compare if requested
    if args.compare:
        all_dirs = [args.run_dir] + list(args.compare)
        labels = None
        if args.labels:
            # First label is for the primary run_dir
            labels = list(args.labels)
            if len(labels) != len(all_dirs):
                print(
                    f"Warning: {len(labels)} labels provided for {len(all_dirs)} runs. "
                    f"Using directory names.",
                    file=sys.stderr,
                )
                labels = None
        compare_runs(all_dirs, labels)


if __name__ == "__main__":
    main()

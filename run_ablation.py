import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
TRAIN_SCRIPT = ROOT / "Deep_Q_Learning_Maze.py"
DOCS_DIR = ROOT / "docs"


def read_final_window_metrics(csv_path: Path):
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"No rows found in metrics CSV: {csv_path}")
    last = rows[-1]
    return {
        "episode": int(last["episode"]),
        "success_rate": float(last["success_rate"]),
        "avg_steps_success": float(last["avg_steps_success"]),
        "wall_hit_rate": float(last["wall_hit_rate"]),
        "avg_reward": float(last["avg_reward"]),
    }


def run_one(exp_name: str, extra_flags, episodes: int, max_steps: int):
    output_prefix = DOCS_DIR / f"ablation_{exp_name}"
    cmd = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--episodes",
        str(episodes),
        "--max-steps",
        str(max_steps),
        "--output-prefix",
        str(output_prefix).replace("\\", "/"),
    ] + list(extra_flags)

    print(f"\n=== Running: {exp_name} ===")
    print("Command:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    metrics_csv = Path(f"{output_prefix}_window_metrics.csv")
    metrics = read_final_window_metrics(metrics_csv)
    metrics["experiment"] = exp_name
    metrics["metrics_csv"] = str(metrics_csv)
    return metrics


def save_summary_csv(results, summary_csv: Path):
    fieldnames = [
        "experiment",
        "episode",
        "success_rate",
        "avg_steps_success",
        "wall_hit_rate",
        "avg_reward",
        "metrics_csv",
    ]
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)


def save_summary_plot(results, summary_png: Path):
    names = [r["experiment"] for r in results]
    sr = [r["success_rate"] for r in results]
    steps = [r["avg_steps_success"] for r in results]
    whr = [r["wall_hit_rate"] for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].bar(names, sr, color="#1f77b4")
    axes[0].set_title("Success Rate")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(names, steps, color="#ff7f0e")
    axes[1].set_title("Avg Steps (Success)")
    axes[1].grid(True, axis="y", alpha=0.3)

    axes[2].bar(names, whr, color="#2ca02c")
    axes[2].set_title("Wall-hit Rate")
    axes[2].grid(True, axis="y", alpha=0.3)

    for ax in axes:
        ax.tick_params(axis="x", labelrotation=20)

    fig.suptitle("Ablation Summary (Final Window Metrics)")
    fig.tight_layout()
    fig.savefig(summary_png, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run ablation experiments for DQN maze improvements")
    parser.add_argument("--episodes", type=int, default=1200)
    parser.add_argument("--max-steps", type=int, default=100)
    args = parser.parse_args()

    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    experiments = [
        ("imp12", ["--no-curriculum", "--no-her"]),
        ("imp123", ["--no-her"]),
        ("imp124", ["--no-curriculum"]),
        ("all5", []),
    ]

    results = []
    for name, flags in experiments:
        results.append(run_one(name, flags, episodes=args.episodes, max_steps=args.max_steps))

    summary_csv = DOCS_DIR / "ablation_summary.csv"
    summary_png = DOCS_DIR / "ablation_summary.png"

    save_summary_csv(results, summary_csv)
    save_summary_plot(results, summary_png)

    print("\n=== Ablation Done ===")
    print(f"Saved summary CSV: {summary_csv}")
    print(f"Saved summary PNG: {summary_png}")
    print("\nRanking hint:")
    print("1) Higher success_rate is better")
    print("2) Lower avg_steps_success is better")
    print("3) Lower wall_hit_rate is better")


if __name__ == "__main__":
    main()

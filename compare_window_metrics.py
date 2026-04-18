import csv
import matplotlib.pyplot as plt


CSV_1500 = "d:/Year3_Mao_Projects/Reinforcement Learning_Maze/docs/dql_12_1500_window_metrics.csv"
CSV_2000 = "d:/Year3_Mao_Projects/Reinforcement Learning_Maze/docs/dql_12_2000_window_metrics.csv"
OUT_PNG = "d:/Year3_Mao_Projects/Reinforcement Learning_Maze/docs/dql_12_1500_vs_2000_overlay.png"


def load_metrics(path):
    episodes, success_rate, avg_steps, wall_hit_rate = [], [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            episodes.append(int(row["episode"]))
            success_rate.append(float(row["success_rate"]))
            avg_steps.append(float(row["avg_steps_success"]))
            wall_hit_rate.append(float(row["wall_hit_rate"]))
    return episodes, success_rate, avg_steps, wall_hit_rate


def main():
    e1, sr1, st1, wh1 = load_metrics(CSV_1500)
    e2, sr2, st2, wh2 = load_metrics(CSV_2000)

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    axes[0].plot(e1, sr1, "o-", label="1+2 @1500")
    axes[0].plot(e2, sr2, "o-", label="1+2 @2000")
    axes[0].set_ylabel("Success Rate")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(e1, st1, "o-", label="1+2 @1500")
    axes[1].plot(e2, st2, "o-", label="1+2 @2000")
    axes[1].set_ylabel("Avg Steps (Success)")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(e1, wh1, "o-", label="1+2 @1500")
    axes[2].plot(e2, wh2, "o-", label="1+2 @2000")
    axes[2].set_ylabel("Wall-hit Rate")
    axes[2].set_xlabel("Episode")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("1+2 Baseline: 1500 vs 2000 Episodes (w=100)")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)

    print(f"Saved overlay figure: {OUT_PNG}")


if __name__ == "__main__":
    main()

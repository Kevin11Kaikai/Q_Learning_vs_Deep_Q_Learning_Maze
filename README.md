# Reinforcement Learning Maze (DQN)

A reproducible Deep Q Learning project for a 10x10 maze navigation task, with focused engineering improvements, ablation studies, and trajectory visualizations.

## Highlights

1. DQN training pipeline with metric export and rollout visualization
2. Improvement switches for:
   - No wall-hit termination (environment dynamics fix)
   - Potential-Based Reward Shaping (PBRS)
   - Curriculum learning
   - Hindsight Experience Replay (HER)
3. Strict and combined ablation scripts
4. Ready-to-use docs and plots under `docs/`

## Repository Structure

```text
.
├─ Deep_Q_Learning_Maze.py              # Main training script
├─ run_ablation.py                      # Combined ablation runner
├─ run_ablation_strict_core12.py        # Strict ablation for improvement #1/#2
├─ compare_window_metrics.py            # 1500 vs 2000 overlay plot
├─ visualize_trained_agent.py           # Deterministic rollout visualization
├─ RF_Geek.ipynb                        # Original notebook workflow
├─ RF_Q_Learning_VS_Deep_Q_Learning.ipynb # Q-learning vs Improved DQN notebook
├─ requirements.txt
├─ LICENSE
├─ .gitignore
└─ docs/
   ├─ Deep_Q_Learning_Improvement.md
   ├─ Progress_Report.md
   ├─ ... (metrics CSV, model PT, and figure PNG artifacts)
```

## Environment

Recommended Python: 3.10+ (validated in conda environment)

Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start

### 1) Train baseline with improvements #1 + #2

```bash
python Deep_Q_Learning_Maze.py --episodes 2000 --max-steps 100 --no-curriculum --no-her --output-prefix docs/dql_12_2000
```

### 2) Compare 1500 vs 2000 curves

```bash
python compare_window_metrics.py
```

### 3) Run strict core ablation (#1/#2)

```bash
python run_ablation_strict_core12.py --episodes 1200 --max-steps 100
```

### 4) Run combined ablation

```bash
python run_ablation.py --episodes 1200 --max-steps 100
```

### 5) Visualize trained agent path

```bash
python visualize_trained_agent.py
```

## Output Artifacts

Training and analysis outputs are saved in `docs/`:

1. Window metrics CSV (success rate, avg success steps, wall-hit rate, avg reward)
2. Window metrics plots (PNG)
3. Trained model weights (`.pt`)
4. Maze rollout path visualizations
5. Ablation summary tables and charts

## GitHub Upload Checklist

Before pushing, make sure these files are included in the commit:

1. Core scripts: `Deep_Q_Learning_Maze.py`, `run_ablation.py`, `run_ablation_strict_core12.py`, `compare_window_metrics.py`, `visualize_trained_agent.py`
2. Notebooks: `RF_Geek.ipynb`, `RF_Q_Learning_VS_Deep_Q_Learning.ipynb`
3. Docs: `docs/Deep_Q_Learning_Improvement.md`, `docs/Progress_Report.md`
4. Project metadata: `README.md`, `requirements.txt`, `.gitignore`, `LICENSE`
5. Optional generated artifacts in `docs/`: CSV/PNG outputs and model checkpoints (`.pt`) if you want full reproducibility from published results

## Evaluation Metrics

The project uses windowed metrics (default window = 100 episodes):

1. Success Rate (SR)
2. Avg Steps on successful episodes
3. Wall-hit Rate (per step)

Model selection recommendation:

1. Maximize SR
2. Minimize Avg Steps
3. Minimize Wall-hit Rate

## Notes

1. The strict ablation shows improvement #1 is the major enabler.
2. PBRS (#2) improves behavior quality when combined with #1.
3. Curriculum/HER can improve aggregate metrics but may require extra controls for fixed-start generalization.

## License

This project is released under the MIT License. See `LICENSE`.

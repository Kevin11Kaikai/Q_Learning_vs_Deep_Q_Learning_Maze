import argparse
import csv
import os
import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


Coord = Tuple[int, int]


MAZE = np.array(
    [
        [0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        [1, 1, 1, 0, 1, 0, 1, 1, 0, 1],
        [1, 0, 0, 0, 0, 0, 1, 0, 0, 1],
        [1, 0, 1, 1, 1, 1, 1, 0, 1, 1],
        [1, 0, 1, 0, 0, 0, 0, 0, 1, 1],
        [1, 0, 1, 0, 1, 1, 1, 0, 1, 1],
        [1, 0, 1, 0, 1, 0, 0, 0, 1, 1],
        [1, 0, 1, 0, 1, 0, 1, 0, 0, 1],
        [1, 1, 1, 0, 1, 1, 1, 1, 0, 0],
    ],
    dtype=np.int64,
)

ACTIONS: Sequence[Coord] = ((0, -1), (0, 1), (-1, 0), (1, 0))


@dataclass
class Config:
    episodes: int = 1500
    max_steps: int = 120
    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 128
    hidden_dim: int = 128
    target_update_every: int = 50
    buffer_size: int = 120000

    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay: float = 0.995

    reward_step: float = -0.2
    reward_wall: float = -1.0
    reward_goal: float = 30.0

    pbrs_beta: float = 0.6

    use_no_wall_termination: bool = True
    use_pbrs: bool = True
    use_curriculum: bool = True
    use_her: bool = True

    curriculum_init_radius: int = 2
    curriculum_radius_step: int = 1
    curriculum_threshold: float = 0.95
    curriculum_window: int = 100
    curriculum_streak_needed: int = 2

    her_ratio: float = 0.4
    eval_window: int = 100
    save_curves: bool = True
    output_prefix: str = "docs/dql_12_baseline"
    save_model: bool = True
    save_rollout_plot: bool = True
    rollout_trials: int = 200

    seed: int = 42


class MazeEnv:
    def __init__(
        self,
        maze: np.ndarray,
        goal: Coord,
        actions: Sequence[Coord],
        reward_step: float,
        reward_wall: float,
        reward_goal: float,
        max_steps: int,
        terminate_on_wall: bool,
    ):
        self.maze = maze
        self.h, self.w = maze.shape
        self.goal = goal
        self.actions = actions
        self.reward_step = reward_step
        self.reward_wall = reward_wall
        self.reward_goal = reward_goal
        self.max_steps = max_steps
        self.terminate_on_wall = terminate_on_wall

        self.valid_cells: List[Coord] = [
            (r, c)
            for r in range(self.h)
            for c in range(self.w)
            if self.maze[r, c] == 0
        ]

        self.state: Coord = (0, 0)
        self.steps = 0

    def is_valid(self, pos: Coord) -> bool:
        r, c = pos
        if r < 0 or r >= self.h:
            return False
        if c < 0 or c >= self.w:
            return False
        return self.maze[r, c] == 0

    def reset(self, start: Optional[Coord] = None) -> np.ndarray:
        if start is None:
            candidates = [p for p in self.valid_cells if p != self.goal]
            start = random.choice(candidates)
        self.state = start
        self.steps = 0
        return np.array(self.state, dtype=np.float32)

    def step(self, action_idx: int):
        move = self.actions[action_idx]
        self.steps += 1

        cand = (self.state[0] + move[0], self.state[1] + move[1])
        wall_hit = not self.is_valid(cand)

        if wall_hit:
            next_state = self.state
            reward = self.reward_wall
            done = self.terminate_on_wall
            success = False
        else:
            next_state = cand
            if next_state == self.goal:
                reward = self.reward_goal
                done = True
                success = True
            else:
                reward = self.reward_step
                done = False
                success = False

        if self.steps >= self.max_steps:
            done = True

        self.state = next_state
        info = {
            "success": success,
            "wall_hit": wall_hit,
            "timed_out": self.steps >= self.max_steps and not success,
            "position": self.state,
        }
        return np.array(next_state, dtype=np.float32), reward, done, info


class CurriculumMazeWrapper:
    def __init__(self, env: MazeEnv, cfg: Config):
        self.env = env
        self.cfg = cfg
        self.goal = env.goal
        self.max_radius = env.h + env.w
        self.current_radius = cfg.curriculum_init_radius

        self.success_window: Deque[int] = deque(maxlen=cfg.curriculum_window)
        self._streak = 0

    def _manhattan(self, a: Coord, b: Coord) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _sample_start(self) -> Coord:
        candidates = [
            p
            for p in self.env.valid_cells
            if p != self.goal and self._manhattan(p, self.goal) <= self.current_radius
        ]
        if not candidates:
            candidates = [p for p in self.env.valid_cells if p != self.goal]
        return random.choice(candidates)

    def reset(self) -> np.ndarray:
        start = self._sample_start()
        return self.env.reset(start=start)

    def step(self, action_idx: int):
        return self.env.step(action_idx)

    def update(self, success: bool):
        self.success_window.append(1 if success else 0)
        if len(self.success_window) < self.cfg.curriculum_window:
            return

        sr = float(sum(self.success_window)) / float(len(self.success_window))
        if sr >= self.cfg.curriculum_threshold:
            self._streak += 1
        else:
            self._streak = 0

        if self._streak >= self.cfg.curriculum_streak_needed:
            self.current_radius = min(
                self.current_radius + self.cfg.curriculum_radius_step,
                self.max_radius,
            )
            self._streak = 0


class GoalConditionedDQN(nn.Module):
    def __init__(self, input_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HindsightReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer: Deque[Tuple[np.ndarray, int, float, np.ndarray, float]] = deque(maxlen=capacity)

    def push(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool):
        self.buffer.append((state, action, reward, next_state, float(done)))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, ns, d = zip(*batch)
        return (
            np.stack(s).astype(np.float32),
            np.array(a, dtype=np.int64),
            np.array(r, dtype=np.float32),
            np.stack(ns).astype(np.float32),
            np.array(d, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


def manhattan(a: Coord, b: Coord) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def phi(state: Coord, goal: Coord) -> float:
    return -float(manhattan(state, goal))


def shaped_reward(base_reward: float, s: Coord, sp: Coord, goal: Coord, gamma: float, beta: float) -> float:
    return base_reward + beta * (gamma * phi(sp, goal) - phi(s, goal))


def encode_goal_conditioned(state: Coord, goal: Coord, h: int, w: int) -> np.ndarray:
    # Normalize to [0, 1] for stable optimization.
    return np.array(
        [
            state[0] / max(1.0, h - 1),
            state[1] / max(1.0, w - 1),
            goal[0] / max(1.0, h - 1),
            goal[1] / max(1.0, w - 1),
        ],
        dtype=np.float32,
    )


def optimize(policy_net, target_net, optimizer, buffer: HindsightReplayBuffer, cfg: Config, device: torch.device):
    if len(buffer) < cfg.batch_size:
        return None

    s, a, r, ns, d = buffer.sample(cfg.batch_size)
    s_t = torch.from_numpy(s).to(device)
    a_t = torch.from_numpy(a).unsqueeze(1).to(device)
    r_t = torch.from_numpy(r).unsqueeze(1).to(device)
    ns_t = torch.from_numpy(ns).to(device)
    d_t = torch.from_numpy(d).unsqueeze(1).to(device)

    q = policy_net(s_t).gather(1, a_t)
    with torch.no_grad():
        next_q = target_net(ns_t).max(dim=1, keepdim=True)[0]
        target = r_t + cfg.gamma * next_q * (1.0 - d_t)

    loss = nn.functional.smooth_l1_loss(q, target)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=10.0)
    optimizer.step()
    return float(loss.item())


def greedy_rollout(
    policy_net: nn.Module,
    env: MazeEnv,
    goal: Coord,
    device: torch.device,
    start: Optional[Coord] = None,
) -> Tuple[List[Coord], bool, int, int, Coord]:
    obs = env.reset(start=start)
    state = (int(obs[0]), int(obs[1]))
    episode_start = state
    path = [state]
    wall_hits = 0
    steps = 0
    done = False
    success = False

    while not done:
        steps += 1
        s_enc = encode_goal_conditioned(state, goal, env.h, env.w)
        with torch.no_grad():
            qvals = policy_net(torch.from_numpy(s_enc).unsqueeze(0).to(device))
            action_idx = int(qvals.argmax(dim=1).item())

        n_obs, _reward, done, info = env.step(action_idx)
        state = (int(n_obs[0]), int(n_obs[1]))
        path.append(state)
        if info["wall_hit"]:
            wall_hits += 1
        if info["success"]:
            success = True

    return path, success, steps, wall_hits, episode_start


def save_rollout_maze_plot(path: List[Coord], maze: np.ndarray, start: Coord, goal: Coord, save_path: str):
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap

        cmap = ListedColormap(["#eef8ea", "#a8c79c"])

        fig = plt.figure(figsize=(8, 8))
        plt.imshow(maze, cmap=cmap)

        plt.scatter(start[1], start[0], marker="o", color="#81c784", edgecolors="black", s=200, label="Start", zorder=5)
        plt.scatter(goal[1], goal[0], marker="*", color="#388e3c", edgecolors="black", s=300, label="Goal", zorder=5)

        rows, cols = zip(*path)
        plt.plot(cols, rows, color="#60b37a", linewidth=4, label="DQN Path", zorder=4)

        plt.title("Deep Q Learning: Maze Navigation")
        plt.gca().invert_yaxis()
        plt.xticks(range(maze.shape[1]))
        plt.yticks(range(maze.shape[0]))
        plt.grid(True, alpha=0.2)
        plt.legend()
        plt.tight_layout()
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        print(f"Saved rollout path PNG: {save_path}")
    except Exception as e:
        print(f"Could not render rollout path PNG: {e}")


def train_loop(cfg: Config):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    goal = (9, 9)

    base_env = MazeEnv(
        maze=MAZE,
        goal=goal,
        actions=ACTIONS,
        reward_step=cfg.reward_step,
        reward_wall=cfg.reward_wall,
        reward_goal=cfg.reward_goal,
        max_steps=cfg.max_steps,
        terminate_on_wall=not cfg.use_no_wall_termination,
    )

    env = CurriculumMazeWrapper(base_env, cfg) if cfg.use_curriculum else base_env

    policy_net = GoalConditionedDQN(input_dim=4, action_dim=len(ACTIONS), hidden_dim=cfg.hidden_dim).to(device)
    target_net = GoalConditionedDQN(input_dim=4, action_dim=len(ACTIONS), hidden_dim=cfg.hidden_dim).to(device)
    target_net.load_state_dict(policy_net.state_dict())

    optimizer = optim.Adam(policy_net.parameters(), lr=cfg.lr)
    replay = HindsightReplayBuffer(cfg.buffer_size)

    epsilon = cfg.eps_start

    rewards_history: List[float] = []
    success_history: List[int] = []
    step_history: List[int] = []
    wall_hit_history: List[int] = []
    window_metrics: List[Tuple[int, float, float, float, float]] = []

    for episode in range(cfg.episodes):
        obs = env.reset() if cfg.use_curriculum else base_env.reset()
        state = (int(obs[0]), int(obs[1]))
        goal_now = goal

        done = False
        ep_reward = 0.0
        ep_steps = 0
        ep_wall_hits = 0
        ep_success = 0

        # Store raw episode for HER relabeling.
        raw_episode: List[Dict] = []

        while not done:
            ep_steps += 1
            s_enc = encode_goal_conditioned(state, goal_now, base_env.h, base_env.w)

            if random.random() < epsilon:
                action_idx = random.randrange(len(ACTIONS))
            else:
                with torch.no_grad():
                    qvals = policy_net(torch.from_numpy(s_enc).unsqueeze(0).to(device))
                    action_idx = int(qvals.argmax(dim=1).item())

            n_obs, base_reward, done, info = env.step(action_idx) if cfg.use_curriculum else base_env.step(action_idx)
            next_state = (int(n_obs[0]), int(n_obs[1]))

            reward = base_reward
            if cfg.use_pbrs:
                reward = shaped_reward(
                    base_reward=base_reward,
                    s=state,
                    sp=next_state,
                    goal=goal_now,
                    gamma=cfg.gamma,
                    beta=cfg.pbrs_beta,
                )

            ns_enc = encode_goal_conditioned(next_state, goal_now, base_env.h, base_env.w)
            replay.push(s_enc, action_idx, reward, ns_enc, done)

            raw_episode.append(
                {
                    "s": state,
                    "a": action_idx,
                    "sp": next_state,
                    "wall_hit": bool(info["wall_hit"]),
                    "done": bool(done),
                    "success": bool(info["success"]),
                }
            )

            _ = optimize(policy_net, target_net, optimizer, replay, cfg, device)

            if info["wall_hit"]:
                ep_wall_hits += 1
            if info["success"]:
                ep_success = 1

            ep_reward += reward
            state = next_state

        # HER: relabel failed trajectory with pseudo-goal as final reached position.
        if cfg.use_her and ep_success == 0 and len(raw_episode) > 0:
            pseudo_goal = raw_episode[-1]["sp"]
            for tr in raw_episode:
                if random.random() > cfg.her_ratio:
                    continue
                s = tr["s"]
                sp = tr["sp"]
                done_her = sp == pseudo_goal
                # Recompute base reward under pseudo-goal.
                if tr["wall_hit"]:
                    base_r_her = cfg.reward_wall
                elif done_her:
                    base_r_her = cfg.reward_goal
                else:
                    base_r_her = cfg.reward_step

                r_her = base_r_her
                if cfg.use_pbrs:
                    r_her = shaped_reward(
                        base_reward=base_r_her,
                        s=s,
                        sp=sp,
                        goal=pseudo_goal,
                        gamma=cfg.gamma,
                        beta=cfg.pbrs_beta,
                    )

                s_enc_her = encode_goal_conditioned(s, pseudo_goal, base_env.h, base_env.w)
                sp_enc_her = encode_goal_conditioned(sp, pseudo_goal, base_env.h, base_env.w)
                replay.push(s_enc_her, tr["a"], r_her, sp_enc_her, done_her)

        if cfg.use_curriculum:
            env.update(success=bool(ep_success))

        rewards_history.append(ep_reward)
        success_history.append(ep_success)
        step_history.append(ep_steps)
        wall_hit_history.append(ep_wall_hits)

        epsilon = max(cfg.eps_end, epsilon * cfg.eps_decay)

        if (episode + 1) % cfg.target_update_every == 0:
            target_net.load_state_dict(policy_net.state_dict())

        if (episode + 1) % cfg.eval_window == 0:
            w = cfg.eval_window
            sr = float(sum(success_history[-w:])) / float(w)

            succ_steps = [
                step_history[-w + i]
                for i in range(w)
                if success_history[-w + i] == 1
            ]
            avg_steps_success = float(np.mean(succ_steps)) if succ_steps else float("inf")

            total_wall_hits = sum(wall_hit_history[-w:])
            total_steps = sum(step_history[-w:])
            wall_hit_rate = float(total_wall_hits) / float(max(1, total_steps))

            avg_reward = float(np.mean(rewards_history[-w:]))
            window_metrics.append((episode + 1, sr, avg_steps_success, wall_hit_rate, avg_reward))

            radius = env.current_radius if cfg.use_curriculum else "N/A"
            print(
                f"Ep {episode + 1:4d} | eps={epsilon:.3f} | SR@{w}={sr:.3f} | "
                f"AvgSteps(success)={avg_steps_success:.2f} | WHR={wall_hit_rate:.3f} | "
                f"AvgR={avg_reward:.2f} | radius={radius}"
            )

    # Final summary
    w = min(cfg.eval_window, len(success_history))
    sr = float(sum(success_history[-w:])) / float(w)

    succ_steps = [
        step_history[-w + i]
        for i in range(w)
        if success_history[-w + i] == 1
    ]
    avg_steps_success = float(np.mean(succ_steps)) if succ_steps else float("inf")

    total_wall_hits = sum(wall_hit_history[-w:])
    total_steps = sum(step_history[-w:])
    wall_hit_rate = float(total_wall_hits) / float(max(1, total_steps))

    print("\n=== Final Window Metrics ===")
    print(f"Window size: {w}")
    print(f"Success Rate: {sr:.3f}")
    print(f"Average Steps (Success Episodes): {avg_steps_success:.2f}")
    print(f"Wall-hit Rate (per step): {wall_hit_rate:.3f}")

    if cfg.save_model:
        out_dir = os.path.dirname(cfg.output_prefix)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        model_path = f"{cfg.output_prefix}_policy.pt"
        torch.save(policy_net.state_dict(), model_path)
        print(f"Saved policy model: {model_path}")

    if cfg.save_curves and window_metrics:
        out_dir = os.path.dirname(cfg.output_prefix)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        csv_path = f"{cfg.output_prefix}_window_metrics.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["episode", "success_rate", "avg_steps_success", "wall_hit_rate", "avg_reward"])
            writer.writerows(window_metrics)

        try:
            import matplotlib.pyplot as plt

            episodes = [x[0] for x in window_metrics]
            srs = [x[1] for x in window_metrics]
            avg_steps = [x[2] for x in window_metrics]
            whrs = [x[3] for x in window_metrics]

            fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

            axes[0].plot(episodes, srs, color="#1f77b4", marker="o")
            axes[0].set_ylabel("Success Rate")
            axes[0].set_title(f"Window Metrics (w={cfg.eval_window})")
            axes[0].grid(True, alpha=0.3)

            axes[1].plot(episodes, avg_steps, color="#ff7f0e", marker="o")
            axes[1].set_ylabel("Avg Steps (Success)")
            axes[1].grid(True, alpha=0.3)

            axes[2].plot(episodes, whrs, color="#2ca02c", marker="o")
            axes[2].set_ylabel("Wall-hit Rate")
            axes[2].set_xlabel("Episode")
            axes[2].grid(True, alpha=0.3)

            fig.tight_layout()
            png_path = f"{cfg.output_prefix}_window_metrics.png"
            fig.savefig(png_path, dpi=150)
            plt.close(fig)
            print(f"Saved curve PNG: {png_path}")
        except Exception as e:
            print(f"Could not render PNG curve: {e}")

        print(f"Saved metric CSV: {csv_path}")

    if cfg.save_rollout_plot:
        eval_env = MazeEnv(
            maze=MAZE,
            goal=goal,
            actions=ACTIONS,
            reward_step=cfg.reward_step,
            reward_wall=cfg.reward_wall,
            reward_goal=cfg.reward_goal,
            max_steps=cfg.max_steps,
            terminate_on_wall=not cfg.use_no_wall_termination,
        )

        # Prefer classic maze start for visualization.
        best_path, best_success, best_steps, best_wh, best_start = greedy_rollout(
            policy_net=policy_net,
            env=eval_env,
            goal=goal,
            device=device,
            start=(0, 0),
        )

        # If fixed start fails, search for a successful rollout among random starts.
        if not best_success:
            for _ in range(cfg.rollout_trials):
                path, success, steps, wh, start_pos = greedy_rollout(
                    policy_net=policy_net,
                    env=eval_env,
                    goal=goal,
                    device=device,
                    start=None,
                )
                if success and (not best_success or steps < best_steps):
                    best_path, best_success, best_steps, best_wh, best_start = path, success, steps, wh, start_pos

        if best_success:
            print(
                f"Selected successful rollout | start={best_start} | steps={best_steps} | wall_hits={best_wh}"
            )
            save_rollout_maze_plot(
                path=best_path,
                maze=MAZE,
                start=best_start,
                goal=goal,
                save_path=f"{cfg.output_prefix}_rollout_path.png",
            )
        else:
            print("No successful greedy rollout found for visualization in current agent.")



def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="DQN Maze with 5 improvements (Dynamics + PBRS + Curriculum + HER + Metrics)")

    parser.add_argument("--episodes", type=int, default=1500)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--no-wall-fix", action="store_true", help="Disable improvement #1 and terminate episode on wall hit.")
    parser.add_argument("--no-pbrs", action="store_true", help="Disable PBRS shaping.")
    parser.add_argument("--no-curriculum", action="store_true", help="Disable curriculum learning.")
    parser.add_argument("--no-her", action="store_true", help="Disable HER relabeling.")
    parser.add_argument("--no-save-curves", action="store_true", help="Disable saving window metric curves.")
    parser.add_argument("--no-save-model", action="store_true", help="Disable saving trained policy model.")
    parser.add_argument("--no-save-rollout-plot", action="store_true", help="Disable saving successful rollout maze plot.")
    parser.add_argument("--rollout-trials", type=int, default=200, help="Random-start greedy rollout trials when fixed start rollout fails.")
    parser.add_argument("--output-prefix", type=str, default="docs/dql_12_baseline")

    args = parser.parse_args()

    cfg = Config()
    cfg.episodes = args.episodes
    cfg.max_steps = args.max_steps
    cfg.seed = args.seed

    cfg.use_no_wall_termination = not args.no_wall_fix
    cfg.use_pbrs = not args.no_pbrs
    cfg.use_curriculum = not args.no_curriculum
    cfg.use_her = not args.no_her
    cfg.save_curves = not args.no_save_curves
    cfg.save_model = not args.no_save_model
    cfg.save_rollout_plot = not args.no_save_rollout_plot
    cfg.rollout_trials = args.rollout_trials
    cfg.output_prefix = args.output_prefix

    return cfg


if __name__ == "__main__":
    config = parse_args()
    print("Running config:")
    print(config)
    train_loop(config)

import torch

from Deep_Q_Learning_Maze import (
    ACTIONS,
    MAZE,
    Config,
    GoalConditionedDQN,
    MazeEnv,
    greedy_rollout,
    save_rollout_maze_plot,
)


def main():
    cfg = Config()
    cfg.use_no_wall_termination = True
    cfg.max_steps = 100

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    goal = (9, 9)

    model_path = "d:/Year3_Mao_Projects/Reinforcement Learning_Maze/docs/dql_12_2000_policy.pt"
    out_png = "d:/Year3_Mao_Projects/Reinforcement Learning_Maze/docs/dql_12_2000_rollout_from_origin.png"

    env = MazeEnv(
        maze=MAZE,
        goal=goal,
        actions=ACTIONS,
        reward_step=cfg.reward_step,
        reward_wall=cfg.reward_wall,
        reward_goal=cfg.reward_goal,
        max_steps=cfg.max_steps,
        terminate_on_wall=not cfg.use_no_wall_termination,
    )

    policy_net = GoalConditionedDQN(input_dim=4, action_dim=len(ACTIONS), hidden_dim=cfg.hidden_dim).to(device)
    policy_net.load_state_dict(torch.load(model_path, map_location=device))
    policy_net.eval()

    path, success, steps, wall_hits, start = greedy_rollout(
        policy_net=policy_net,
        env=env,
        goal=goal,
        device=device,
        start=(0, 0),
    )

    print(f"Rollout start={start}, success={success}, steps={steps}, wall_hits={wall_hits}")

    save_rollout_maze_plot(
        path=path,
        maze=MAZE,
        start=start,
        goal=goal,
        save_path=out_png,
    )


if __name__ == "__main__":
    main()

# Deep Q Learning Maze Progress Report

## 1. 项目目标

本项目目标是在 10x10 迷宫任务中，基于 DQN 构建稳定、高成功率、低撞墙率的导航策略，并通过系统消融实验回答以下问题：

1. Deep Q Learning 早期不收敛的根因是什么。
2. 提出的改进项中，哪些真正有效。
3. 如何在成功率、路径效率、行为稳定性之间达到平衡。

## 2. 已完成工作

### 2.1 核心算法重构

已完成并验证以下核心实现：

1. 基础 DQN 训练脚本：`Deep_Q_Learning_Maze.py`
2. 训练后自动导出窗口指标 CSV 与曲线 PNG
3. 训练后自动导出策略模型参数 (`.pt`)
4. 训练后自动寻找成功 rollout 并生成路径可视化

### 2.2 核心改进实现

已实现并可通过开关组合控制：

1. 改进 #1：撞墙不终止（修正环境动力学）
2. 改进 #2：PBRS 势能奖励塑形
3. 改进 #3：课程学习（起点半径自适应）
4. 改进 #4：HER 事后经验回放
5. 改进 #5：多指标评估体系（SR / AvgSteps / WHR）

### 2.3 实验与可视化脚本

1. `run_ablation.py`：组合消融
2. `run_ablation_strict_core12.py`：严格核心消融（#1/#2 单项因果）
3. `compare_window_metrics.py`：1500 vs 2000 叠图对比
4. `visualize_trained_agent.py`：固定起点 (0,0) 可复现路径图

## 3. 关键实验结果

### 3.1 1+2 配置稳定性验证（关闭课程学习与 HER）

2000 episodes（窗口大小 100）下的最终指标：

1. Success Rate = 1.000
2. Avg Steps (Success) = 12.73
3. Wall-hit Rate = 0.0299

对应产物：

1. `docs/dql_12_2000_window_metrics.csv`
2. `docs/dql_12_2000_window_metrics.png`
3. `docs/dql_12_2000_rollout_from_origin.png`

### 3.2 1500 vs 2000 训练收益

叠图显示 2000 相比 1500 仍有明显收益：

1. 成功率从接近满分提升到稳定满分
2. 成功步数进一步下降
3. 撞墙率进一步下降

对应产物：

1. `docs/dql_12_1500_vs_2000_overlay.png`

### 3.3 严格核心消融（最小严格集合）

已完成 4 组（均关闭课程学习和 HER）：

1. `none`（#1 关、#2 关）
2. `only_1`（仅 #1 开）
3. `only_2`（仅 #2 开）
4. `imp12`（#1 + #2 开）

最终窗口结论：

1. `none`：SR=0.050（几乎失败）
2. `only_1`：SR=0.990（显著提升）
3. `only_2`：SR=0.160（单独不足）
4. `imp12`：SR=0.910，WHR 最低（行为更干净）

结论：

1. 改进 #1（撞墙不终止）是必要条件和主增益来源。
2. 改进 #2（PBRS）单独不足，但与 #1 组合能显著改善行为质量（撞墙率）。

对应产物：

1. `docs/ablation_strict_core12_summary.csv`
2. `docs/ablation_strict_core12_summary.png`

### 3.4 组合消融补充结论

在 1200 episodes 的组合消融中，`all5` 的随机起点评估达到较高 SR，但固定起点 (0,0) 泛化不稳定；`imp12` 在固定起点更可靠。

这说明：

1. 课程学习 / HER 能提升总体窗口指标；
2. 但需要额外控制分布偏移，避免对特定起点泛化退化。

对应产物：

1. `docs/ablation_summary.csv`
2. `docs/ablation_summary.png`

## 4. 当前阶段结论

在当前实验预算与结果下，推荐把 `imp12` 作为主干 baseline：

1. 训练稳定
2. 从起点 (0,0) 可复现成功
3. 行为质量好（低撞墙）

并将课程学习与 HER 作为下一阶段增益模块，在更严格泛化约束下调参接入。

## 5. 剩余收尾事项

进入最终报告与开源前，建议仅保留以下收尾动作：

1. 报告定稿（方法、消融、讨论、局限）
2. 补 3-5 个随机种子重复实验（提升结论可信度）
3. GitHub 开源材料完善（README、依赖、复现命令、许可证）

## 6. 复现命令（已验证）

1. 1+2 配置 2000 训练：
   `python Deep_Q_Learning_Maze.py --episodes 2000 --max-steps 100 --no-curriculum --no-her --output-prefix docs/dql_12_2000`
2. 严格核心消融：
   `python run_ablation_strict_core12.py --episodes 1200 --max-steps 100`
3. 组合消融：
   `python run_ablation.py --episodes 1200 --max-steps 100`
4. 固定起点路径可视化：
   `python visualize_trained_agent.py`

---

本阶段状态：核心实验链路已闭环，具备报告与开源条件。

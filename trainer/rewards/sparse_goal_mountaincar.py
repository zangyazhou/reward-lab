"""稀疏 goal reward：每步 -1，到达目标终止时给大奖励（等价原生 reward + 成功加成）。

这是 MountainCar 的"无偏"奖励——不对如何爬山做任何假设，
只告诉智能体"尽快到顶"。配合 DQN 的 ε-greedy 探索可以稳定求解。
"""


def compute_reward(obs, terminated):
    position, velocity = obs
    # 每步时间惩罚（尽快到顶）
    step_penalty = -1.0
    # 到达目标（terminated=True）大奖励
    goal_bonus = 100.0 if terminated else 0.0
    return float(step_penalty + goal_bonus)

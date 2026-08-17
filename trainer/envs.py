"""环境注册表：reward 设计闭环使用的标准任务集。

每个条目给 LLM 提供它写 reward 函数所需的全部信息：
gymnasium id、观测空间说明、以及独立于 reward 的"成功判据"（用于评测真值，与设计的 reward 解耦）。
"""

ENVS = {
    "cartpole": {
        "gym_id": "CartPole-v1",
        "task_name": "倒立摆：保持杆竖直、小车不出界",
        "obs_spec": (
            "observation 是 numpy 数组 [x, x_dot, theta, theta_dot]：\n"
            "  x         : 小车位置, 范围 [-4.8, 4.8]\n"
            "  x_dot     : 小车速度\n"
            "  theta     : 杆相对竖直方向的夹角(弧度), 约 [-0.418, 0.418]\n"
            "  theta_dot : 杆角速度\n"
            "terminated 为 True 表示杆倒了或车出界，任务失败。"
        ),
        "success_rule": "survive",  # 成功 = 撑满整个 episode
        "max_steps": 500,
        # 诊断配置：progress_idx=None → 用回合长度作进度；motion_idx=1 → 小车速度 x_dot
        "diagnostics": {"progress_idx": None, "motion_idx": 1, "goal_value": None},
    },
    "mountaincar": {
        "gym_id": "MountainCar-v0",
        "task_name": "爬山车：把车开到右山顶的旗帜处",
        "obs_spec": (
            "observation 是 numpy 数组 [position, velocity]：\n"
            "  position : 位置, 范围 [-1.2, 0.6]\n"
            "  velocity : 速度, 范围 [-0.07, 0.07]\n"
            "terminated 为 True 表示车到达旗帜(目标达成)。"
        ),
        "success_rule": "goal",  # 成功 = 提前 terminated(到达目标)
        "max_steps": 200,
        # 诊断配置：progress_idx=0 → position（目标 0.5）；motion_idx=1 → velocity
        "diagnostics": {"progress_idx": 0, "motion_idx": 1, "goal_value": 0.5},
    },
    # 注：LunarLander-v3 需要额外安装 box2d（gymnasium[box2d]），作为后续扩展。
}


def get_env(key: str) -> dict:
    if key not in ENVS:
        raise KeyError(f"未知环境 {key!r}，可选: {sorted(ENVS)}")
    return ENVS[key]

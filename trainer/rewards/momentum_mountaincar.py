"""纯动量奖励：只奖励速度大小(动能)，方向无关，无任何位置势能。

关键洞察：MountainCar 的正确奖励必须避免"位置势能"——因为
sin(3*position) 这类高度势能会在左墙处形成伪局部最优，把车困住
（reward hacking）。纯动量奖励在位置空间没有局部最优，车学会左右
摆动蓄力，摆动幅度自然增大后冲顶。
"""


def compute_reward(obs, terminated):
    position, velocity = obs
    # 动能奖励：|velocity| 放大 10 倍，给 DQN 一个有意义的逐步梯度信号
    momentum = 10.0 * abs(velocity)
    # 冲顶大奖励（terminated=True 表示到达旗帜）
    goal_bonus = 100.0 if terminated else 0.0
    return float(momentum + goal_bonus)

"""人工设计的 MountainCar 奖励（已知能解任务的 baseline）。

关键：不奖励「离目标多近」（那会让车在谷底 reward hacking），
而是奖励「速度大小(动能)」——方向无关，让车学会左右摆动蓄力，
再靠高度势能引导冲顶，最后给出到达目标的大奖励。
"""
import math


def compute_reward(obs, terminated):
    position, velocity = obs

    # 1) 动量奖励：|velocity|，方向无关 —— 让车学会「先左后右」的蓄力摆动
    momentum = abs(velocity)

    # 2) 高度奖励：MountainCar 山形 height = sin(3 * position)，
    #    越靠近右侧山顶越高，提供冲顶的势能引导
    height = math.sin(3.0 * position)

    # 3) 冲顶大奖励：terminated=True 表示车到达旗帜(目标达成)
    goal_bonus = 100.0 if terminated else 0.0

    return float(momentum + 0.5 * height + goal_bonus)

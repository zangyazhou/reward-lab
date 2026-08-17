# 人工 baseline 奖励函数（CartPole-v1）
# observation: [x, x_dot, theta, theta_dot]
# 思路：越接近竖直(theta→0)分越高，轻微惩罚小车偏离中心，避免只顾竖直而漂移出界。
def compute_reward(obs, terminated):
    x, x_dot, theta, theta_dot = obs
    return 1.0 - abs(theta) - 0.05 * abs(x)

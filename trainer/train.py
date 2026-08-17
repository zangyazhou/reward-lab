"""reward-lab 训练 worker。

输入：一个环境 key + 一个由 LLM 生成的 reward 函数文件。
输出：训练 + 评测后的统计 JSON。

关键设计：训练用「LLM 设计的 reward」，评测用「环境原生 reward」作为真值——
两者解耦，才能客观判断一个 reward 好不好（这是本课题的立论基础，也是后续
反 reward hacking 检测的伏笔）。

用法示例：
  python train.py --env cartpole --reward-file rewards/baseline_cartpole.py \
      --out ../results/baseline.json --steps 100000
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

# 让本脚本在任意 CWD 下运行都能 import 同目录的 envs.py
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, DQN

from envs import get_env


def load_reward_fn(path: str):
    """从文件加载 compute_reward(obs, terminated) -> float。"""
    spec = importlib.util.spec_from_file_location("reward_module", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "compute_reward"):
        raise ValueError(
            f"reward 文件必须定义 compute_reward(obs, terminated)，见 {path}"
        )
    return mod.compute_reward


class CustomRewardWrapper(gym.Wrapper):
    """用设计的 reward 替换环境原生 reward，仅用于训练阶段。"""

    def __init__(self, env, reward_fn):
        super().__init__(env)
        self.reward_fn = reward_fn

    def step(self, action):
        obs, _reward, terminated, truncated, info = self.env.step(action)
        custom = float(self.reward_fn(np.asarray(obs, dtype=float), bool(terminated)))
        return obs, custom, terminated, truncated, info


def validate_reward(reward_fn, env, n_samples=500):
    """运行时健全性检查：在环境观测空间采样，确认返回值有限、非 NaN、非恒定。

    注意：对 terminated 的两种取值（False/True）都采样——否则像
    `-1/步 + 100*到达` 这种合法的稀疏 goal reward 会被误判成"恒定"。
    """
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(n_samples):
        obs = env.observation_space.sample()
        for term in (False, True):
            v = reward_fn(np.asarray(obs, dtype=float), term)
            if not isinstance(v, (int, float, np.number)) or not np.isfinite(v):
                raise ValueError(f"reward 返回非法值 {v!r}")
            vals.append(float(v))
    vals = np.asarray(vals)
    if vals.std() < 1e-9:
        raise ValueError("reward 函数近似恒定（对任何状态与终止信号都返回同值），无法提供学习信号")
    return {
        "reward_mean": float(vals.mean()),
        "reward_std": float(vals.std()),
        "reward_min": float(vals.min()),
        "reward_max": float(vals.max()),
    }


def train_and_eval(env_key, reward_fn, steps, eval_episodes, seed, algo="ppo"):
    spec = get_env(env_key)
    gym_id = spec["gym_id"]

    raw_env = gym.make(gym_id)
    # 1) 校验 reward
    reward_stats = validate_reward(reward_fn, raw_env)

    # 2) 用自定义 reward 训练
    train_env = CustomRewardWrapper(gym.make(gym_id), reward_fn)
    if algo == "dqn":
        # DQN：离策略 + ε-greedy 探索，适合稀疏奖励/探索难环境（如 MountainCar）
        model = DQN("MlpPolicy", train_env, seed=seed, verbose=0,
                    buffer_size=50000, exploration_fraction=0.5)
    else:
        model = PPO("MlpPolicy", train_env, seed=seed, verbose=0)
    model.learn(total_timesteps=steps)
    train_env.close()

    # 3) 用原生 reward 评测（真值）
    eval_env = gym.make(gym_id)
    rule = spec["success_rule"]
    max_steps = spec["max_steps"]
    diag_cfg = spec.get("diagnostics", {})
    prog_idx = diag_cfg.get("progress_idx")
    motion_idx = diag_cfg.get("motion_idx")
    goal_value = diag_cfg.get("goal_value")

    returns, lengths, successes = [], [], []
    # 诊断统计：进度（接近目标程度）、动量、振荡
    prog_max, prog_min = -1e18, 1e18
    motion_abs_sum, motion_cnt = 0.0, 0
    motion_flips, prev_motion = 0, None

    for ep in range(eval_episodes):
        obs, _ = eval_env.reset(seed=seed + ep)
        terminated, truncated = False, False
        ep_ret, length = 0.0, 0
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, r, terminated, truncated, _ = eval_env.step(action)
            ep_ret += float(r)
            length += 1
            if prog_idx is not None:
                p = float(obs[prog_idx])
                prog_max = max(prog_max, p)
                prog_min = min(prog_min, p)
            if motion_idx is not None:
                m = float(obs[motion_idx])
                motion_abs_sum += abs(m)
                motion_cnt += 1
                if prev_motion is not None and m * prev_motion < 0:
                    motion_flips += 1
                prev_motion = m
        returns.append(ep_ret)
        lengths.append(length)
        if rule == "survive":
            ok = length >= 0.95 * max_steps
        else:  # "goal"
            ok = terminated
        successes.append(ok)
    eval_env.close()

    # 汇总诊断指标
    diagnostics = {}
    if prog_idx is not None:
        diagnostics["max_progress"] = float(prog_max)
        diagnostics["min_progress"] = float(prog_min)
        if goal_value is not None:
            diagnostics["goal_value"] = float(goal_value)
    elif rule == "survive":
        diagnostics["mean_length"] = float(np.mean(lengths))
    if motion_cnt > 0:
        diagnostics["mean_abs_motion"] = float(motion_abs_sum / motion_cnt)
        diagnostics["oscillation_rate"] = float(motion_flips / motion_cnt)

    return {
        "env": env_key,
        "gym_id": gym_id,
        "algo": algo,
        "timesteps": steps,
        "reward_stats": reward_stats,
        "mean_native_return": float(np.mean(returns)),
        "success_rate": float(np.mean(successes)),
        "eval_returns": [float(x) for x in returns],
        "eval_lengths": lengths,
        "diagnostics": diagnostics,
    }


def main():
    ap = argparse.ArgumentParser(description="reward-lab 训练 worker")
    ap.add_argument("--env", default="cartpole")
    ap.add_argument("--reward-file", required=True, help="reward 函数文件路径")
    ap.add_argument("--out", required=True, help="stats JSON 输出路径")
    ap.add_argument("--steps", type=int, default=100000, help="训练步数")
    ap.add_argument("--eval-episodes", type=int, default=20, help="评测回合数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--algo", default="ppo", choices=["ppo", "dqn"],
                    help="RL 算法（ppo 适合密集 reward 连续控制；dqn 适合稀疏 reward 探索难环境）")
    args = ap.parse_args()

    spec = get_env(args.env)
    reward_fn = load_reward_fn(args.reward_file)
    result = train_and_eval(args.env, reward_fn, args.steps, args.eval_episodes, args.seed, args.algo)
    result["task_name"] = spec["task_name"]
    result["reward_file"] = str(Path(args.reward_file).resolve())

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

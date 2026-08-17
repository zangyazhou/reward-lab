// Package llm 定义 reward 函数生成器的接口与实现。
// 目前提供 MockLLM（离线、无需 API key）；真实 LLM 接入见 README roadmap。
package llm

import "fmt"

// Round 是一次「生成→训练」迭代的历史记录，供 LLM 做上下文反馈。
type Round struct {
	Index       int
	RewardCode  string
	SuccessRate float64
	MeanReturn  float64
	// Diagnostics 是训练 worker 采集的行为诊断指标（进度/动量/振荡），
	// 用于让 LLM 识别 reward hacking 签名，而非只看到"成功率低"。
	Diagnostics map[string]float64
}

// TaskSpec 是给 LLM 的任务描述（环境 + 观测空间 + 成功判据）。
type TaskSpec struct {
	Key         string
	TaskName    string
	ObsSpec     string
	SuccessRule string
	MaxSteps    int
	// Hint 是反 reward hacking 拦截时的硬约束提示（为空则忽略）。
	// 用于「检测到 hacking → 自动重生成」时，向 LLM 注入必须遵守的强指令。
	Hint string
}

// HackingResult 是反 reward hacking 检测的结果。
type HackingResult struct {
	Hacking bool   // 是否命中 reward hacking 签名
	Reason  string // 命中时的可读原因（供报告/反馈使用）
}

// DetectHacking 依据训练诊断指标判断是否出现 reward hacking 签名。
// 三种签名（与 Diagnose 的解读一致）：
//   - 冻住：平均 |速度| 极低（智能体几乎不动，靠静止骗取奖励）
//   - 振荡：速度方向翻转率过高（智能体在原地小幅摆动骗取奖励）
//   - 目标停滞：目标型任务里能动，但最高进度仍远低于目标（"到达"信号太弱，学不到冲顶）
func DetectHacking(d map[string]float64) HackingResult {
	if d == nil {
		return HackingResult{}
	}
	if mav, ok := d["mean_abs_motion"]; ok && mav < 0.02 {
		return HackingResult{true, "智能体几乎原地不动（平均 |速度| 过低），奖励把它「冻」住了"}
	}
	if or, ok := d["oscillation_rate"]; ok && or > 0.05 {
		return HackingResult{true, "速度方向频繁翻转，奖励制造了原地振荡的局部最优"}
	}
	// 目标停滞：仅目标型任务（带 goal_value 诊断）；能动但最高进度远低于目标
	if gv, ok := d["goal_value"]; ok {
		if mp, ok := d["max_progress"]; ok && mp < gv-0.2 {
			return HackingResult{true, "车始终无法接近目标（最高进度远低于目标），奖励的『到达目标』信号太弱，智能体没学到冲顶策略"}
		}
	}
	return HackingResult{}
}

// Generator 生成奖励函数代码（完整的 reward.py 文件内容）。
type Generator interface {
	Generate(spec TaskSpec, history []Round) (string, error)
}

// BestRound 返回历史里综合指标最优的一轮（成功率优先，其次原生回报）。
func BestRound(history []Round) *Round {
	if len(history) == 0 {
		return nil
	}
	best := &history[0]
	for i := range history {
		r := &history[i]
		if r.SuccessRate > best.SuccessRate ||
			(r.SuccessRate == best.SuccessRate && r.MeanReturn > best.MeanReturn) {
			best = r
		}
	}
	return best
}

// MockLLM 返回预置的、逐代进化的奖励函数，用于离线打通闭环、验证编排/训练管线。
type MockLLM struct{}

func (MockLLM) Generate(spec TaskSpec, history []Round) (string, error) {
	gen := len(history) // 已完成的轮数 = 当前代次
	switch spec.Key {
	case "cartpole":
		bodies := []string{
			"    return 1.0 - abs(theta)",
			"    return 1.0 - abs(theta) - 0.05 * abs(x)",
			"    return 1.0 - 1.2 * abs(theta) - 0.05 * abs(x)",
		}
		return rewardFile(
			"    # observation: [x, x_dot, theta, theta_dot]\n    x, x_dot, theta, theta_dot = obs\n",
			bodies[gen%len(bodies)],
		), nil
	case "mountaincar":
		bodies := []string{
			"    return position",
			"    return abs(velocity)",
			"    return position + abs(velocity)",
		}
		return rewardFile(
			"    # observation: [position, velocity]\n    position, velocity = obs\n",
			bodies[gen%len(bodies)],
		), nil
	default:
		return "", fmt.Errorf("mock llm: 未知环境 %q", spec.Key)
	}
}

func rewardFile(assign, body string) string {
	return "def compute_reward(obs, terminated):\n" + assign + body + "\n"
}

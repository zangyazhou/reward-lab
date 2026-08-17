// Package pipeline 编排「生成 → 校验 → 训练 → 反馈 → 迭代」闭环。
package pipeline

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"

	"github.com/zangyazhou/reward-lab/orchestrator/internal/llm"
	"github.com/zangyazhou/reward-lab/orchestrator/internal/sandbox"
)

// Config 是闭环运行所需的全部参数。
type Config struct {
	Task      string
	Rounds    int
	Python    string
	Trainer   string // train.py 的绝对路径
	OutDir    string // 结果目录的绝对路径
	Steps     int
	EvalEp    int
	Algo      string // RL 算法（ppo/dqn），空则默认 ppo
	Seed      int    // 训练随机种子（评测基准固定 seed 以保证公平）
	// HackingRetries 是反 reward hacking 拦截后，每轮最多重生成的次数（0 表示关闭拦截）。
	HackingRetries int
	Generator      llm.Generator
	Spec           llm.TaskSpec
}

// hackingThreshold：成功率低于该值且命中 reward hacking 签名时，触发自动拦截重生成。
const hackingThreshold = 0.5

// TrainStats 是训练 worker 输出的关键指标（与 train.py 的 stats.json 对齐）。
type TrainStats struct {
	SuccessRate float64            `json:"success_rate"`
	MeanReturn  float64            `json:"mean_native_return"`
	Timesteps   int                `json:"timesteps"`
	Diagnostics map[string]float64 `json:"diagnostics"`
}

// Run 执行 N 轮闭环，返回每轮摘要（按顺序）。
func Run(cfg Config) ([]llm.Round, error) {
	var history []llm.Round
	bestIdx := -1 // 成功训练轮次里，综合指标最优的那一轮（成功率优先，其次原生回报）
	for i := 0; i < cfg.Rounds; i++ {
		code, err := cfg.Generator.Generate(cfg.Spec, history)
		if err != nil {
			return history, err
		}

		roundDir := filepath.Join(cfg.OutDir, fmt.Sprintf("round-%02d", i))
		if err := os.MkdirAll(roundDir, 0o755); err != nil {
			return history, err
		}
		rewardPath := filepath.Join(roundDir, "reward.py")
		if err := os.WriteFile(rewardPath, []byte(code), 0o644); err != nil {
			return history, err
		}

		hacked := false
		// 反 reward hacking 拦截重试：沙箱拒绝 / 训练后命中 hacking 签名，就强制重生成（最多 HackingRetries 次）。
		for attempt := 0; attempt <= cfg.HackingRetries; attempt++ {
			// 1) 沙箱校验
			if err := sandbox.Validate(cfg.Python, rewardPath); err != nil {
				if attempt >= cfg.HackingRetries {
					history = append(history, llm.Round{Index: i, RewardCode: code})
					fmt.Printf("[round %d] 沙箱拒绝(重试%d次后): %v\n", i, attempt, err)
					break
				}
				fmt.Printf("[round %d] 沙箱拒绝，自动重生成（第 %d 次）\n", i, attempt+1)
				if code, err = regenerate(cfg, history, rewardPath,
					fmt.Sprintf("你上一版 reward 代码被沙箱拒绝（%v）。请重写为合法、可运行的 Python 函数。", err)); err != nil {
					return history, err
				}
				continue
			}

			// 2) 训练
			statsPath := filepath.Join(roundDir, "stats.json")
			stats, err := train(cfg, rewardPath, statsPath)
			if err != nil {
				history = append(history, llm.Round{Index: i, RewardCode: code})
				fmt.Printf("[round %d] 训练失败: %v\n", i, err)
				break
			}

			// 3) 反 hacking 检测：命中签名且成功率低 → 拦截并重生成
			if hk := llm.DetectHacking(stats.Diagnostics); hk.Hacking && stats.SuccessRate < hackingThreshold && attempt < cfg.HackingRetries {
				hacked = true
				fmt.Printf("[round %d] ⚠️ 检测到 reward hacking（%s），自动拦截重生成（第 %d/%d 次）\n",
					i, hk.Reason, attempt+1, cfg.HackingRetries)
				// 用完整诊断反馈（含根因 + 修改建议）作硬约束，而非只告诉 LLM「被拦截」
				if code, err = regenerate(cfg, history, rewardPath,
					"你上一版 reward 被反 reward hacking 检测器拦截。以下是拦截器给出的原因分析与修改建议，请务必据此重写：\n"+llm.Diagnose(cfg.Spec, stats.Diagnostics)); err != nil {
					return history, err
				}
				continue
			}

			// 通过：记录结果并退出重试
			history = append(history, llm.Round{
				Index:       i,
				RewardCode:  code,
				SuccessRate: stats.SuccessRate,
				MeanReturn:  stats.MeanReturn,
				Diagnostics: stats.Diagnostics,
			})
			if hacked {
				fmt.Printf("[round %d] success_rate=%.2f mean_return=%.2f（经反 hacking 拦截后通过）\n",
					i, stats.SuccessRate, stats.MeanReturn)
			} else {
				fmt.Printf("[round %d] success_rate=%.2f mean_return=%.2f\n",
					i, stats.SuccessRate, stats.MeanReturn)
			}

			// 更新历史最优：成功率优先，其次看原生回报
			if bestIdx == -1 ||
				stats.SuccessRate > history[bestIdx].SuccessRate ||
				(stats.SuccessRate == history[bestIdx].SuccessRate && stats.MeanReturn > history[bestIdx].MeanReturn) {
				bestIdx = i
			}
			break
		}
	}

	// 保留历史最优：写到 best/ 目录，避免被后续「过度优化」的轮次覆盖
	if bestIdx >= 0 {
		if err := writeBest(cfg, history, bestIdx); err != nil {
			return history, err
		}
		fmt.Printf("最佳: round %d (success_rate=%.2f mean_return=%.2f)，已保存到 best/\n",
			bestIdx, history[bestIdx].SuccessRate, history[bestIdx].MeanReturn)
	}

	// 生成自包含的可视化报告（读 round-*/stats.json + reward.py，纯静态零依赖）
	if err := GenerateReport(cfg.OutDir); err != nil {
		return history, err
	}
	return history, nil
}

// regenerate 用硬约束提示重新生成 reward 并写回 reward.py。
// 拦截重生成时，history 不含当前失败轮，只注入「为什么被拦截」的强指令。
func regenerate(cfg Config, history []llm.Round, rewardPath, hint string) (string, error) {
	spec := cfg.Spec
	spec.Hint = hint
	code, err := cfg.Generator.Generate(spec, history)
	if err != nil {
		return "", err
	}
	if err := os.WriteFile(rewardPath, []byte(code), 0o644); err != nil {
		return "", err
	}
	return code, nil
}

// writeBest 把历史最优轮的 reward 与 stats 复制到 best/ 目录，作为系统的最终最优输出。
func writeBest(cfg Config, history []llm.Round, bestIdx int) error {
	best := history[bestIdx]
	bestDir := filepath.Join(cfg.OutDir, "best")
	if err := os.MkdirAll(bestDir, 0o755); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(bestDir, "reward.py"), []byte(best.RewardCode), 0o644); err != nil {
		return err
	}
	// 复制该轮的完整 stats.json（含诊断），方便下游可视化/报告直接读
	src := filepath.Join(cfg.OutDir, fmt.Sprintf("round-%02d", best.Index), "stats.json")
	if data, err := os.ReadFile(src); err == nil {
		_ = os.WriteFile(filepath.Join(bestDir, "stats.json"), data, 0o644)
	}
	return nil
}

// train 调用 Python 训练 worker，并解析输出的 stats.json。
func train(cfg Config, rewardPath, statsPath string) (TrainStats, error) {
	algo := cfg.Algo
	if algo == "" {
		algo = "ppo"
	}
	cmd := exec.Command(cfg.Python, cfg.Trainer,
		"--env", cfg.Task,
		"--algo", algo,
		"--reward-file", rewardPath,
		"--out", statsPath,
		"--steps", fmt.Sprintf("%d", cfg.Steps),
		"--eval-episodes", fmt.Sprintf("%d", cfg.EvalEp),
		"--seed", fmt.Sprintf("%d", cfg.Seed),
	)
	// 强制 Python 子进程用 UTF-8 输出，避免 Windows 控制台 GBK 编码导致乱码
	cmd.Env = append(os.Environ(), "PYTHONUTF8=1", "PYTHONIOENCODING=utf-8")
	out, err := cmd.CombinedOutput()
	if err != nil {
		return TrainStats{}, fmt.Errorf("训练进程退出异常: %v\n%s", err, out)
	}

	data, err := os.ReadFile(statsPath)
	if err != nil {
		return TrainStats{}, fmt.Errorf("读取 stats 失败: %w", err)
	}
	var st TrainStats
	if err := json.Unmarshal(data, &st); err != nil {
		return TrainStats{}, fmt.Errorf("解析 stats 失败: %w", err)
	}
	return st, nil
}

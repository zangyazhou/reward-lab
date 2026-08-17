// reward-lab 编排器：驱动「LLM 生成 reward → 校验 → 训练 → 反馈 → 迭代」闭环。
//
// 当前提供 mock 后端（离线、无需 API key）用于打通全链路；真实 LLM 接入见 README roadmap。
package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"github.com/zangyazhou/reward-lab/orchestrator/internal/llm"
	"github.com/zangyazhou/reward-lab/orchestrator/internal/pipeline"
)

func main() {
	task := flag.String("task", "cartpole", "环境 key (cartpole/mountaincar)")
	rounds := flag.Int("rounds", 3, "迭代轮数")
	llmName := flag.String("llm", "mock", "LLM 后端 (mock/deepseek)")
	python := flag.String("python", "python", "python 可执行文件")
	trainer := flag.String("trainer", "../trainer/train.py", "train.py 路径")
	out := flag.String("out", "../results", "结果目录")
	steps := flag.Int("steps", 100000, "每轮训练步数")
	evalEp := flag.Int("eval-episodes", 20, "评测回合数")
	algo := flag.String("algo", "", "RL 算法（留空则按环境自动选：mountaincar→dqn，其它→ppo）")
	seed := flag.Int("seed", 0, "训练随机种子（评测基准固定 seed 保证公平）")
	report := flag.String("report", "", "仅生成可视化报告：读取给定结果目录的 round-*/stats.json 生成 report.html 后退出")
	benchmark := flag.Bool("benchmark", false, "跑三档评测基准（人工/首轮LLM/进化LLM）生成 benchmark.html")
	hackingRetries := flag.Int("hacking-retries", 2, "反 reward hacking 拦截后每轮最多重生成次数（0 关闭拦截）")
	flag.Parse()

	// 独立报告模式：不训练，只把已有结果渲染成 report.html
	if *report != "" {
		dir, err := filepath.Abs(*report)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		if err := pipeline.GenerateReport(dir); err != nil {
			fmt.Fprintln(os.Stderr, "生成报告失败:", err)
			os.Exit(1)
		}
		fmt.Println("报告已生成:", filepath.Join(dir, "report.html"))
		return
	}

	spec, err := taskSpec(*task)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}

	useAlgo := *algo
	if useAlgo == "" {
		if *task == "mountaincar" {
			useAlgo = "dqn" // 探索难/稀疏奖励环境，PPO 解不动
		} else {
			useAlgo = "ppo"
		}
	}

	var gen llm.Generator
	switch *llmName {
	case "mock":
		gen = llm.MockLLM{}
	case "deepseek":
		d := llm.NewDeepSeek()
		if d.APIKey == "" {
			fmt.Fprintln(os.Stderr, "错误：使用 deepseek 后端需设置环境变量 DEEPSEEK_API_KEY（可选 DEEPSEEK_BASE_URL / DEEPSEEK_MODEL）")
			os.Exit(1)
		}
		gen = d
	default:
		fmt.Fprintf(os.Stderr, "未知 LLM 后端 %q（可选 mock / deepseek）\n", *llmName)
		os.Exit(1)
	}

	// 转绝对路径，保证子进程调用 trainer 时不依赖 CWD
	trainerAbs, err := filepath.Abs(*trainer)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	outAbs, err := filepath.Abs(*out)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}

	// 三档评测基准模式：人工 baseline / 首轮 LLM / 进化多轮 LLM 对照
	if *benchmark {
		benchOut := filepath.Join(outAbs, "benchmark-"+*task)
		bench, err := pipeline.RunBenchmark(pipeline.BenchConfig{
			Train: pipeline.Config{
				Task:           *task,
				Python:         *python,
				Trainer:        trainerAbs,
				Steps:          *steps,
				EvalEp:         *evalEp,
				Algo:           useAlgo,
				Seed:           *seed,
				HackingRetries: *hackingRetries,
				Generator:      gen,
				Spec:           spec,
			},
			OutDir: benchOut,
			Rounds: *rounds,
		})
		if err != nil {
			fmt.Fprintln(os.Stderr, "评测基准失败:", err)
			os.Exit(1)
		}
		fmt.Println("\n==== 评测基准汇总 ====")
		for _, t := range bench.Tiers {
			fmt.Printf("%-24s 最优: success_rate=%.2f mean_return=%.2f\n",
				t.Label, t.Best.SuccessRate, t.Best.MeanReturn)
		}
		fmt.Println("报告已生成:", filepath.Join(benchOut, "benchmark.html"))
		return
	}

	history, err := pipeline.Run(pipeline.Config{
		Task:           *task,
		Rounds:         *rounds,
		Python:         *python,
		Trainer:        trainerAbs,
		OutDir:         outAbs,
		Steps:          *steps,
		EvalEp:         *evalEp,
		Algo:           useAlgo,
		Seed:           *seed,
		HackingRetries: *hackingRetries,
		Generator:      gen,
		Spec:           spec,
	})
	if err != nil {
		fmt.Fprintln(os.Stderr, "闭环失败:", err)
		os.Exit(1)
	}

	fmt.Println("\n==== 汇总 ====")
	for _, r := range history {
		fmt.Printf("round %d: success_rate=%.2f mean_return=%.2f\n",
			r.Index, r.SuccessRate, r.MeanReturn)
	}
}

func taskSpec(key string) (llm.TaskSpec, error) {
	switch key {
	case "cartpole":
		return llm.TaskSpec{
			Key:         key,
			TaskName:    "倒立摆：保持杆竖直、小车不出界",
			ObsSpec:     "observation 是 numpy 数组 [x, x_dot, theta, theta_dot]：\n  x         : 小车位置, 范围 [-4.8, 4.8]\n  x_dot     : 小车速度\n  theta     : 杆相对竖直方向的夹角(弧度), 约 [-0.418, 0.418]\n  theta_dot : 杆角速度\nterminated 为 True 表示杆倒了或车出界，任务失败。",
			SuccessRule: "survive",
			MaxSteps:    500,
		}, nil
	case "mountaincar":
		return llm.TaskSpec{
			Key:         key,
			TaskName:    "爬山车：把车开到右山顶的旗帜处",
			ObsSpec:     "observation 是 numpy 数组 [position, velocity]：\n  position : 位置, 范围 [-1.2, 0.6]，到达 position >= 0.5 即成功\n  velocity : 速度, 范围 [-0.07, 0.07]\nterminated 为 True 表示车到达旗帜(目标达成)。注意：车动力不足，无法从谷底直接冲上右坡。",
			SuccessRule: "goal",
			MaxSteps:    200,
		}, nil
	default:
		return llm.TaskSpec{}, fmt.Errorf("未知环境 %q（可选 cartpole/mountaincar）", key)
	}
}

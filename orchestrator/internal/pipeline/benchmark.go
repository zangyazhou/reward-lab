// 评测基准：固定「单候选训练预算」下，对比三种 reward 生成策略——
// 人工 baseline / 首轮 LLM（无反馈）/ 进化多轮 LLM（诊断反馈 + keep-best）。
// 三档统一用相同的 (steps, algo, eval_episodes, seed)，差异只来自 reward 候选的产生方式。
package pipeline

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/zangyazhou/reward-lab/orchestrator/internal/llm"
)

// humanReward 是一个人工 baseline reward 的元信息。
type humanReward struct {
	Name string // 报告里显示的候选名
	File string // 相对 trainer/rewards/ 的文件名
	Desc string // 一句话设计思路（用于报告）
}

// humanRewards 是「环境 → 人工 baseline 列表」的映射。
var humanRewards = map[string][]humanReward{
	"cartpole": {
		{"人工 baseline（杆角惩罚）", "baseline_cartpole.py", "越接近竖直分越高，轻微惩罚偏离中心"},
	},
	"mountaincar": {
		{"人工 baseline（动量+高度势能）", "baseline_mountaincar.py", "|v| + 0.5·sin(3x)：高度势能在左墙形成伪局部最优"},
		{"人工稀疏 goal", "sparse_goal_mountaincar.py", "每步 -1 + 到达大奖励：无偏但收敛慢"},
		{"人工纯动量", "momentum_mountaincar.py", "10·|v| + 到达奖励：无位置势能，稳定求解"},
	},
}

// BenchCandidate 是评测基准里的一个 reward 候选。
type BenchCandidate struct {
	Name        string  `json:"name"`
	Desc        string  `json:"desc,omitempty"`
	SuccessRate float64 `json:"success_rate"`
	MeanReturn  float64 `json:"mean_return"`
}

// BenchTier 是一档（人工 / 首轮 LLM / 进化多轮 LLM）。
type BenchTier struct {
	Key        string           `json:"key"`
	Label      string           `json:"label"`
	Candidates []BenchCandidate `json:"candidates"`
	Best       BenchCandidate   `json:"best"`
}

// Benchmark 是完整的评测基准结果。
type Benchmark struct {
	Env        string      `json:"env"`
	TaskName   string      `json:"task_name"`
	Algo       string      `json:"algo"`
	Steps      int         `json:"steps"`
	Seed       int         `json:"seed"`
	Tiers      []BenchTier `json:"tiers"`
	Conclusion string      `json:"conclusion"`
}

// BenchConfig 评测基准的输入。
type BenchConfig struct {
	Train  Config // 复用的训练/闭环配置（含 Seed/Algo/Steps/Generator/Spec）
	OutDir string // 输出目录（内含 human/、single/、evolved/ 与 benchmark.html）
	Rounds int    // 进化档（llm-evolved）的闭环轮数
}

// RunBenchmark 跑三档对照并生成 benchmark.json + benchmark.html。
func RunBenchmark(cfg BenchConfig) (Benchmark, error) {
	env := cfg.Train.Task
	b := Benchmark{
		Env:      env,
		TaskName: cfg.Train.Spec.TaskName,
		Algo:     cfg.Train.Algo,
		Steps:    cfg.Train.Steps,
		Seed:     cfg.Train.Seed,
	}

	// —— 档 1：人工 baseline ——
	humanTier := BenchTier{Key: "human", Label: "人工 baseline"}
	for _, hr := range humanRewards[env] {
		rewardPath := filepath.Join(filepath.Dir(cfg.Train.Trainer), "rewards", hr.File)
		outDir := filepath.Join(cfg.OutDir, "human", strings.TrimSuffix(hr.File, ".py"))
		cand, err := evalCandidate(cfg.Train, hr.Name, hr.Desc, rewardPath, outDir)
		if err != nil {
			// 训练失败也如实记录（不中断基准）
			cand = BenchCandidate{Name: hr.Name + "（训练失败）", Desc: err.Error(), SuccessRate: 0}
		}
		humanTier.Candidates = append(humanTier.Candidates, cand)
	}
	humanTier.Best = bestCandidate(humanTier.Candidates)
	b.Tiers = append(b.Tiers, humanTier)

	// —— 档 2：首轮 LLM（无反馈，只生成一次）——
	singleTier := BenchTier{Key: "llm-single", Label: "首轮 LLM（无反馈）"}
	code, err := cfg.Train.Generator.Generate(cfg.Train.Spec, nil)
	if err != nil {
		return b, fmt.Errorf("首轮 LLM 生成失败: %w", err)
	}
	singleDir := filepath.Join(cfg.OutDir, "single")
	_ = os.MkdirAll(singleDir, 0o755)
	singlePath := filepath.Join(singleDir, "reward.py")
	if err := os.WriteFile(singlePath, []byte(code), 0o644); err != nil {
		return b, err
	}
	singleCand, err := evalCandidate(cfg.Train, "LLM 首次设计", "不看任何训练反馈的一次生成", singlePath, singleDir)
	if err != nil {
		singleCand = BenchCandidate{Name: "LLM 首次设计（训练失败）", Desc: err.Error(), SuccessRate: 0}
	}
	singleTier.Candidates = []BenchCandidate{singleCand}
	singleTier.Best = singleCand
	b.Tiers = append(b.Tiers, singleTier)

	// —— 档 3：进化多轮 LLM（诊断反馈 + keep-best）——
	evolvedTier := BenchTier{Key: "llm-evolved", Label: fmt.Sprintf("进化多轮 LLM（%d 轮）", cfg.Rounds)}
	ecfg := cfg.Train
	ecfg.OutDir = filepath.Join(cfg.OutDir, "evolved")
	ecfg.Rounds = cfg.Rounds
	history, err := Run(ecfg)
	if err != nil {
		return b, fmt.Errorf("进化档闭环失败: %w", err)
	}
	best := llm.BestRound(history)
	if best == nil {
		return b, fmt.Errorf("进化档无有效轮次")
	}
	evolvedCand := BenchCandidate{
		Name:        fmt.Sprintf("进化最优（第 %d 轮）", best.Index),
		Desc:        fmt.Sprintf("%d 轮闭环 + 诊断反馈 + keep-best，取历史最优", cfg.Rounds),
		SuccessRate: best.SuccessRate,
		MeanReturn:  best.MeanReturn,
	}
	evolvedTier.Candidates = []BenchCandidate{evolvedCand}
	evolvedTier.Best = evolvedCand
	b.Tiers = append(b.Tiers, evolvedTier)

	b.Conclusion = buildConclusion(b)
	if err := writeBenchmark(cfg.OutDir, b); err != nil {
		return b, err
	}
	return b, nil
}

// evalCandidate 用统一训练配置评测一个 reward 候选，返回其成功率/回报。
func evalCandidate(cfg Config, name, desc, rewardPath, outDir string) (BenchCandidate, error) {
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return BenchCandidate{}, err
	}
	stats, err := train(cfg, rewardPath, filepath.Join(outDir, "stats.json"))
	if err != nil {
		return BenchCandidate{}, err
	}
	return BenchCandidate{
		Name:        name,
		Desc:        desc,
		SuccessRate: stats.SuccessRate,
		MeanReturn:  stats.MeanReturn,
	}, nil
}

// bestCandidate 返回一组候选中综合指标最优者（成功率优先，其次原生回报）。
func bestCandidate(cs []BenchCandidate) BenchCandidate {
	if len(cs) == 0 {
		return BenchCandidate{}
	}
	best := cs[0]
	for i := range cs {
		c := &cs[i]
		if c.SuccessRate > best.SuccessRate ||
			(c.SuccessRate == best.SuccessRate && c.MeanReturn > best.MeanReturn) {
			best = *c
		}
	}
	return best
}

// tierBest 返回指定档的最优候选。
func tierBest(b Benchmark, key string) BenchCandidate {
	for _, t := range b.Tiers {
		if t.Key == key {
			return t.Best
		}
	}
	return BenchCandidate{}
}

// buildConclusion 依据三档数据生成一段结论文字。
func buildConclusion(b Benchmark) string {
	human := tierBest(b, "human")
	single := tierBest(b, "llm-single")
	evolved := tierBest(b, "llm-evolved")

	var s strings.Builder
	fmt.Fprintf(&s, "在 %s（%s，%d 步/候选，seed=%d）上，三档最优成功率：人工 %.0f%%、首轮 LLM %.0f%%、进化多轮 LLM %.0f%%。",
		b.Env, b.Algo, b.Steps, b.Seed,
		human.SuccessRate*100, single.SuccessRate*100, evolved.SuccessRate*100)

	if evolved.SuccessRate > single.SuccessRate {
		fmt.Fprintf(&s, "诊断反馈闭环把首轮 LLM 的成功率从 %.0f%% 提升到 %.0f%%（+%.0f 个百分点）。",
			single.SuccessRate*100, evolved.SuccessRate*100, (evolved.SuccessRate-single.SuccessRate)*100)
	}

	if evolved.SuccessRate > 0 && evolved.SuccessRate >= human.SuccessRate {
		s.WriteString("进化后的 reward 达到（或超过）人工最优水平，且无需人工领域知识——这正是本系统的价值。")
	} else if human.SuccessRate > evolved.SuccessRate {
		fmt.Fprintf(&s, "人工最优（%.0f%%）仍高于进化结果（%.0f%%），说明该任务上人工领域知识仍有优势，是后续改进方向。",
			human.SuccessRate*100, evolved.SuccessRate*100)
	}
	return s.String()
}

// writeBenchmark 写出 benchmark.json 与自包含 benchmark.html。
func writeBenchmark(outDir string, b Benchmark) error {
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return err
	}
	raw, err := json.MarshalIndent(b, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(outDir, "benchmark.json"), raw, 0o644); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(outDir, "benchmark.html"), []byte(renderBenchmark(b)), 0o644); err != nil {
		return err
	}
	return nil
}

// renderBenchmark 把基准结果内嵌进 HTML 模板。
func renderBenchmark(b Benchmark) string {
	raw, err := json.Marshal(b)
	if err != nil {
		return ""
	}
	jsonStr := strings.ReplaceAll(string(raw), "</", "<\\/")
	return strings.Replace(benchmarkTemplate, "__DATA_JSON__", jsonStr, 1)
}

// benchmarkTemplate 是自包含的三档对照报告（内联 CSS/JS，零外部依赖）。
const benchmarkTemplate = `<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>reward-lab · 评测基准</title>
<style>
  :root {
    --bg: #f7f8fa; --card: #ffffff; --border: #e5e7eb;
    --text: #111827; --muted: #6b7280; --accent: #4f46e5;
    --green: #16a34a; --red: #dc2626;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text);
    font: 15px/1.5 -apple-system, "Segoe UI", "Microsoft YaHei", system-ui, sans-serif; }
  .container { max-width: 1080px; margin: 0 auto; padding: 28px 20px 60px; }
  header h1 { margin: 0 0 6px; font-size: 24px; }
  header .sub { color: var(--muted); margin: 0 0 14px; }
  .chips { display: flex; flex-wrap: wrap; gap: 8px; }
  .chip { background: var(--card); border: 1px solid var(--border); border-radius: 999px;
    padding: 4px 12px; font-size: 13px; color: var(--muted); }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px;
    padding: 20px; margin-top: 20px; box-shadow: 0 1px 2px rgba(16,24,40,.04); }
  .card h2 { margin: 0 0 14px; font-size: 16px; }
  .tiers { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }
  @media (max-width: 820px) { .tiers { grid-template-columns: 1fr; } }
  .tier { border: 1px solid var(--border); border-radius: 12px; padding: 14px; background: #fff; }
  .tier-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 12px; }
  .tier-label { font-weight: 700; font-size: 14px; }
  .tier-best { font-size: 12px; color: var(--accent); font-weight: 600; }
  .cand { margin-bottom: 12px; }
  .cand:last-child { margin-bottom: 0; }
  .cand-top { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; }
  .cand-name { font-weight: 600; font-size: 13px; }
  .cand-rate { font-weight: 700; font-size: 13px; font-variant-numeric: tabular-nums; }
  .cand-desc { font-size: 12px; color: var(--muted); margin: 2px 0 6px; }
  .bar { height: 8px; background: var(--bg); border-radius: 999px; overflow: hidden; }
  .bar .fill { height: 100%; border-radius: 999px; }
  .cand-ret { font-size: 12px; color: var(--muted); margin-top: 4px; }
  .conclusion { border-left: 4px solid var(--accent); }
  .conclusion p { margin: 0; line-height: 1.7; }
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>奖励函数评测基准</h1>
    <p class="sub" id="taskname"></p>
    <div class="chips" id="meta"></div>
  </header>

  <section class="card">
    <h2>三档对照</h2>
    <div class="tiers" id="tiers"></div>
  </section>

  <section class="card conclusion">
    <h2>结论</h2>
    <p id="conclusion"></p>
  </section>
</div>

<script>
var DATA = __DATA_JSON__;

function esc(s){ return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }
function rateColor(v){ return v >= 0.999 ? '#16a34a' : (v <= 0.001 ? '#dc2626' : '#4f46e5'); }

document.getElementById('taskname').textContent = DATA.task_name;
document.getElementById('meta').innerHTML =
  '<span class="chip">环境 ' + esc(DATA.env) + '</span>' +
  '<span class="chip">算法 ' + esc(DATA.algo).toUpperCase() + '</span>' +
  '<span class="chip">' + DATA.steps + ' 步/候选</span>' +
  '<span class="chip">seed=' + DATA.seed + '</span>';

var th='';
DATA.tiers.forEach(function(t){
  var chtml='';
  t.candidates.forEach(function(c){
    var w = Math.round(c.success_rate*100);
    chtml +=
      '<div class="cand">' +
        '<div class="cand-top"><span class="cand-name">'+esc(c.name)+'</span><span class="cand-rate" style="color:'+rateColor(c.success_rate)+'">'+w+'%</span></div>' +
        (c.desc ? '<div class="cand-desc">'+esc(c.desc)+'</div>' : '') +
        '<div class="bar"><div class="fill" style="width:'+w+'%;background:'+rateColor(c.success_rate)+'"></div></div>' +
        '<div class="cand-ret">原生回报 ' + c.mean_return.toFixed(1) + '</div>' +
      '</div>';
  });
  th +=
    '<div class="tier">' +
      '<div class="tier-head"><span class="tier-label">'+esc(t.label)+'</span><span class="tier-best">最优 '+Math.round(t.best.success_rate*100)+'%</span></div>' +
      chtml +
    '</div>';
});
document.getElementById('tiers').innerHTML = th;
document.getElementById('conclusion').textContent = DATA.conclusion;
</script>
</body>
</html>
`

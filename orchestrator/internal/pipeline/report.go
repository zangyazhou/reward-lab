// Package pipeline 里的报告生成器：把一轮闭环的结果渲染成自包含的 report.html。
// 纯静态零依赖——数据内嵌进 HTML，双击 file:// 即可查看，无需起服务器。
package pipeline

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

// reportRound 是报告里单轮的展示数据。
type reportRound struct {
	Index       int                `json:"index"`
	SuccessRate float64            `json:"success_rate"`
	MeanReturn  float64            `json:"mean_return"`
	Diagnostics map[string]float64 `json:"diagnostics"`
	Code        string             `json:"code"`
}

// reportData 是注入到 HTML 里的完整数据。
type reportData struct {
	TaskName string        `json:"task_name"`
	Env      string        `json:"env"`
	Algo     string        `json:"algo"`
	Steps    int           `json:"steps"`
	BestIdx  int           `json:"best_index"`
	Rounds   []reportRound `json:"rounds"`
}

// statsFile 是 train.py 输出的 stats.json 中报告所需字段。
type statsFile struct {
	SuccessRate float64            `json:"success_rate"`
	MeanReturn  float64            `json:"mean_native_return"`
	Diagnostics map[string]float64 `json:"diagnostics"`
	TaskName    string             `json:"task_name"`
	Env         string             `json:"env"`
	Algo        string             `json:"algo"`
	Timesteps   int                `json:"timesteps"`
}

// GenerateReport 读取结果目录下的 round-*/stats.json 与 reward.py，生成 report.html。
func GenerateReport(resultsDir string) error {
	entries, err := os.ReadDir(resultsDir)
	if err != nil {
		return fmt.Errorf("读取结果目录失败: %w", err)
	}

	var rounds []reportRound
	var taskName, env, algo string
	var steps int

	for _, e := range entries {
		if !e.IsDir() || !strings.HasPrefix(e.Name(), "round-") {
			continue
		}
		idx, err := strconv.Atoi(strings.TrimPrefix(e.Name(), "round-"))
		if err != nil {
			continue
		}
		statsPath := filepath.Join(resultsDir, e.Name(), "stats.json")
		codePath := filepath.Join(resultsDir, e.Name(), "reward.py")

		var sf statsFile
		data, err := os.ReadFile(statsPath)
		if err != nil {
			continue // 该轮可能被沙箱拒绝/训练失败，没有 stats
		}
		if err := json.Unmarshal(data, &sf); err != nil {
			continue
		}
		code, _ := os.ReadFile(codePath)

		// 用第一份成功的 stats 填充元信息
		if taskName == "" {
			taskName = sf.TaskName
			env = sf.Env
			algo = sf.Algo
			steps = sf.Timesteps
		}
		rounds = append(rounds, reportRound{
			Index:       idx,
			SuccessRate: sf.SuccessRate,
			MeanReturn:  sf.MeanReturn,
			Diagnostics: sf.Diagnostics,
			Code:        string(code),
		})
	}

	if len(rounds) == 0 {
		return fmt.Errorf("目录 %s 下没有可用的 round-*/stats.json", resultsDir)
	}
	sort.Slice(rounds, func(i, j int) bool { return rounds[i].Index < rounds[j].Index })

	data := reportData{
		TaskName: taskName,
		Env:      env,
		Algo:     algo,
		Steps:    steps,
		BestIdx:  bestRoundIndex(rounds),
		Rounds:   rounds,
	}

	html := renderReport(data)
	outPath := filepath.Join(resultsDir, "report.html")
	if err := os.WriteFile(outPath, []byte(html), 0o644); err != nil {
		return fmt.Errorf("写 report.html 失败: %w", err)
	}
	return nil
}

// bestRoundIndex 返回综合指标最优的一轮（成功率优先，其次原生回报）。
func bestRoundIndex(rounds []reportRound) int {
	best := 0
	for i := range rounds {
		r := &rounds[i]
		b := &rounds[best]
		if r.SuccessRate > b.SuccessRate ||
			(r.SuccessRate == b.SuccessRate && r.MeanReturn > b.MeanReturn) {
			best = i
		}
	}
	return rounds[best].Index
}

// renderReport 把数据内嵌进 HTML 模板。
func renderReport(data reportData) string {
	b, err := json.Marshal(data)
	if err != nil {
		return ""
	}
	// 防止 reward 代码里的 </ 提前闭合 <script>
	jsonStr := strings.ReplaceAll(string(b), "</", "<\\/")
	return strings.Replace(reportTemplate, "__DATA_JSON__", jsonStr, 1)
}

// reportTemplate 是自包含的 HTML（内联 CSS/JS，无任何外部资源）。
const reportTemplate = `<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>reward-lab · 奖励进化报告</title>
<style>
  :root {
    --bg: #f7f8fa; --card: #ffffff; --border: #e5e7eb;
    --text: #111827; --muted: #6b7280; --accent: #4f46e5;
    --green: #16a34a; --red: #dc2626; --amber: #d97706;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text);
    font: 15px/1.5 -apple-system, "Segoe UI", "Microsoft YaHei", system-ui, sans-serif; }
  .container { max-width: 920px; margin: 0 auto; padding: 28px 20px 60px; }
  header h1 { margin: 0 0 6px; font-size: 24px; }
  header .sub { color: var(--muted); margin: 0 0 14px; }
  .chips { display: flex; flex-wrap: wrap; gap: 8px; }
  .chip { background: var(--card); border: 1px solid var(--border); border-radius: 999px;
    padding: 4px 12px; font-size: 13px; color: var(--muted); }
  .chip.accent { color: var(--accent); border-color: var(--accent); background: #eef2ff; font-weight: 600; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px;
    padding: 20px; margin-top: 20px; box-shadow: 0 1px 2px rgba(16,24,40,.04); }
  .card h2 { margin: 0 0 14px; font-size: 16px; }
  .axis { fill: var(--muted); font-size: 11px; }
  .val { fill: var(--text); font-size: 12px; font-weight: 600; }
  .rounds { display: grid; gap: 16px; }
  .round { border: 1px solid var(--border); border-radius: 12px; padding: 16px; background: #fff; }
  .round.best { border: 2px solid var(--green); background: #f0fdf4; }
  .rh { display: flex; align-items: center; gap: 10px; margin-bottom: 10px; }
  .rn { font-weight: 700; font-size: 15px; }
  .badge { background: var(--green); color: #fff; font-size: 12px; border-radius: 999px; padding: 1px 10px; font-weight: 600; }
  .metrics { display: flex; flex-wrap: wrap; gap: 18px; margin-bottom: 12px; }
  .m .ml { font-size: 12px; color: var(--muted); }
  .m .mv { font-size: 20px; font-weight: 700; }
  .d { font-size: 12px; color: var(--muted); background: var(--bg); border-radius: 6px; padding: 3px 8px; }
  pre.code { margin: 0; background: #0f172a; color: #e2e8f0; border-radius: 10px;
    padding: 14px; overflow-x: auto; font: 12.5px/1.5 "JetBrains Mono", Consolas, "Courier New", monospace; }
  .empty { color: var(--muted); }
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>奖励函数进化报告</h1>
    <p class="sub" id="taskname"></p>
    <div class="chips" id="meta"></div>
  </header>

  <section class="card">
    <h2>成功率进化曲线</h2>
    <svg id="chart" viewBox="0 0 720 240" style="width:100%;height:auto"></svg>
  </section>

  <section class="card">
    <h2>逐轮 reward</h2>
    <div class="rounds" id="rounds"></div>
  </section>
</div>

<script>
var DATA = __DATA_JSON__;

function esc(s){ return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }
function rateColor(v){ return v >= 0.999 ? '#16a34a' : (v <= 0.001 ? '#dc2626' : '#4f46e5'); }

document.getElementById('taskname').textContent = DATA.task_name;

var meta = document.getElementById('meta');
meta.innerHTML =
  '<span class="chip">环境 ' + esc(DATA.env) + '</span>' +
  '<span class="chip">算法 ' + esc(DATA.algo).toUpperCase() + '</span>' +
  '<span class="chip">每轮 ' + DATA.steps + ' 步</span>' +
  '<span class="chip">共 ' + DATA.rounds.length + ' 轮</span>' +
  '<span class="chip accent">最优 · 第 ' + DATA.best_index + ' 轮</span>';

// ---- 成功率折线图（纯 SVG，无依赖） ----
var W=720, H=240, L=46, R=18, T=18, B=30;
var plotW=W-L-R, plotH=H-T-B, rs=DATA.rounds, n=rs.length;
function px(i){ return n<=1 ? L+plotW/2 : L + plotW*(i/(n-1)); }
function py(v){ return T + plotH*(1-v); }

var svg = document.getElementById('chart');
var parts = [];
[0,0.5,1].forEach(function(g){
  var gy = py(g);
  parts.push('<line x1="'+L+'" y1="'+gy+'" x2="'+(W-R)+'" y2="'+gy+'" stroke="#e5e7eb" stroke-width="1"/>');
  parts.push('<text x="'+(L-8)+'" y="'+(gy+4)+'" text-anchor="end" class="axis">'+Math.round(g*100)+'%</text>');
});
rs.forEach(function(r,i){
  parts.push('<text x="'+px(i)+'" y="'+(H-8)+'" text-anchor="middle" class="axis">'+r.index+'</text>');
});
var pts = rs.map(function(r,i){ return px(i)+','+py(r.success_rate); }).join(' ');
parts.push('<polyline points="'+pts+'" fill="none" stroke="#4f46e5" stroke-width="2.5" stroke-linejoin="round"/>');
rs.forEach(function(r,i){
  var cx=px(i), cy=py(r.success_rate);
  parts.push('<circle cx="'+cx+'" cy="'+cy+'" r="4.5" fill="'+rateColor(r.success_rate)+'" stroke="#fff" stroke-width="1.5"/>');
  parts.push('<text x="'+cx+'" y="'+(cy-9)+'" text-anchor="middle" class="val">'+Math.round(r.success_rate*100)+'%</text>');
});
svg.innerHTML = parts.join('');

// ---- 逐轮卡片 ----
var rh='';
rs.forEach(function(r){
  var isBest = (r.index === DATA.best_index);
  var d = r.diagnostics || {};
  var diags = [];
  if (d.max_progress !== undefined) diags.push('进度 ' + d.max_progress.toFixed(2) + (d.goal_value!==undefined ? ' / '+d.goal_value : ''));
  if (d.mean_length !== undefined) diags.push('存活 ' + d.mean_length.toFixed(0) + ' 步');
  if (d.mean_abs_motion !== undefined) diags.push('平均|速度| ' + d.mean_abs_motion.toFixed(3));
  if (d.oscillation_rate !== undefined) diags.push('振荡率 ' + d.oscillation_rate.toFixed(2) + '/步');
  var diagHtml = diags.map(function(t){ return '<span class="d">'+esc(t)+'</span>'; }).join('');

  rh += '<div class="round'+(isBest?' best':'')+'">' +
    '<div class="rh"><span class="rn">第 '+r.index+' 轮</span>'+(isBest?'<span class="badge">最优</span>':'')+'</div>' +
    '<div class="metrics">' +
      '<div class="m"><div class="ml">成功率</div><div class="mv" style="color:'+rateColor(r.success_rate)+'">'+Math.round(r.success_rate*100)+'%</div></div>' +
      '<div class="m"><div class="ml">原生回报</div><div class="mv">'+r.mean_return.toFixed(1)+'</div></div>' +
    '</div>' +
    (diagHtml ? '<div class="metrics" style="gap:8px;margin-bottom:12px">'+diagHtml+'</div>' : '') +
    '<pre class="code">'+esc(r.code)+'</pre>' +
  '</div>';
});
document.getElementById('rounds').innerHTML = rh;
</script>
</body>
</html>
`

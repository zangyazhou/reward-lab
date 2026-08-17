// DeepSeek（OpenAI 兼容）LLM 后端：让真实大模型根据任务与历史训练反馈设计 reward。
package llm

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

// DeepSeek 通过 OpenAI 兼容的 /chat/completions 接口生成 reward 函数。
// 配置从环境变量读取：
//
//	DEEPSEEK_API_KEY   （必填）
//	DEEPSEEK_BASE_URL  （默认 https://api.deepseek.com，使用 new-api 等转发时改为你的网关地址）
//	DEEPSEEK_MODEL     （默认 deepseek-chat）
type DeepSeek struct {
	APIKey  string
	BaseURL string
	Model   string
	Client  *http.Client
}

// NewDeepSeek 从环境变量构建客户端。
func NewDeepSeek() *DeepSeek {
	return &DeepSeek{
		APIKey:  os.Getenv("DEEPSEEK_API_KEY"),
		BaseURL: orDefault(os.Getenv("DEEPSEEK_BASE_URL"), "https://api.deepseek.com"),
		Model:   orDefault(os.Getenv("DEEPSEEK_MODEL"), "deepseek-chat"),
		Client:  &http.Client{Timeout: 120 * time.Second},
	}
}

func orDefault(v, def string) string {
	if v == "" {
		return def
	}
	return v
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatRequest struct {
	Model       string        `json:"model"`
	Messages    []chatMessage `json:"messages"`
	Temperature float64       `json:"temperature"`
}

type chatResponse struct {
	Choices []struct {
		Message chatMessage `json:"message"`
	} `json:"choices"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error"`
}

// Generate 调用 DeepSeek 生成完整的 reward.py 文件内容。
func (d *DeepSeek) Generate(spec TaskSpec, history []Round) (string, error) {
	if d.APIKey == "" {
		return "", fmt.Errorf("缺少 DEEPSEEK_API_KEY 环境变量")
	}
	if d.Client == nil {
		d.Client = &http.Client{Timeout: 120 * time.Second}
	}

	reqBody := chatRequest{
		Model: d.Model,
		Messages: []chatMessage{
			{Role: "system", Content: rewardSystemPrompt},
			{Role: "user", Content: buildUserPrompt(spec, history)},
		},
		Temperature: 0.7,
	}
	payload, err := json.Marshal(reqBody)
	if err != nil {
		return "", err
	}

	url := strings.TrimRight(d.BaseURL, "/") + "/chat/completions"

	// 网络抖动重试：每次重建 request（http.Request 的 body 是一次性流），最多 3 次。
	var resp *http.Response
	for attempt := 1; ; attempt++ {
		req, rerr := http.NewRequest(http.MethodPost, url, bytes.NewReader(payload))
		if rerr != nil {
			return "", rerr
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Authorization", "Bearer "+d.APIKey)
		resp, err = d.Client.Do(req)
		if err == nil || attempt >= 3 {
			break
		}
		time.Sleep(time.Duration(attempt*300) * time.Millisecond)
	}
	if err != nil {
		return "", fmt.Errorf("请求 DeepSeek 失败(已重试3次): %w", err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20)) // 最多读 4MB
	if err != nil {
		return "", err
	}

	var cr chatResponse
	if err := json.Unmarshal(body, &cr); err != nil {
		return "", fmt.Errorf("解析响应失败(status=%d): %s", resp.StatusCode, truncate(string(body), 300))
	}
	if cr.Error != nil {
		return "", fmt.Errorf("DeepSeek API 错误: %s", cr.Error.Message)
	}
	if len(cr.Choices) == 0 {
		return "", fmt.Errorf("DeepSeek 返回空 choices(status=%d): %s", resp.StatusCode, truncate(string(body), 300))
	}

	code, err := extractRewardCode(cr.Choices[0].Message.Content)
	if err != nil {
		return "", fmt.Errorf("提取 reward 代码失败: %w\n原始输出:\n%s", err, truncate(cr.Choices[0].Message.Content, 1000))
	}
	return code, nil
}

// rewardSystemPrompt 是系统提示词（backtick 在双引号字符串中是普通字符）。
const rewardSystemPrompt = "你是一名强化学习奖励函数设计专家。你的唯一任务是根据给定的任务描述和过往训练反馈，设计一个强化学习的奖励函数。\n\n" +
	"硬性要求：\n" +
	"1. 只输出一个完整的 Python 函数，函数签名必须严格为：def compute_reward(obs, terminated):\n" +
	"2. obs 是一个 numpy 数组（观测向量），terminated 是布尔值（本回合是否已结束）。\n" +
	"3. 函数必须 return 一个标量浮点数作为该步的奖励。\n" +
	"4. 只能使用 numpy 与 Python 内置运算；禁止 import 任何模块，禁止文件/网络/系统调用、eval/exec。\n" +
	"5. 奖励数值范围应温和（典型在 -10 到 10 之间），避免过大导致训练不稳定。\n" +
	"6. 用 markdown 代码块包裹代码：```python\n...```，不要输出任何其它解释文字。\n" +
	"7. 不要用恒定奖励（否则智能体学不到任何东西）。"

// buildUserPrompt 根据任务与历史反馈构造本轮的用户提示词。
func buildUserPrompt(spec TaskSpec, history []Round) string {
	var b strings.Builder
	// 反 hacking 拦截的硬约束置顶，确保 LLM 不会忽略
	if spec.Hint != "" {
		fmt.Fprintf(&b, "## ⚠️ 硬约束（必须遵守，不可忽略）\n%s\n\n", spec.Hint)
	}
	fmt.Fprintf(&b, "## 任务\n%s\n\n", spec.TaskName)
	fmt.Fprintf(&b, "## 观测空间\n%s\n\n", spec.ObsSpec)
	fmt.Fprintf(&b, "## 成功判据\n%s\n\n", successDesc(spec))

	if len(history) == 0 {
		b.WriteString("## 历史训练反馈\n（无，这是第一次设计）\n\n")
		b.WriteString("请为上述任务设计一个合理的奖励函数。\n")
	} else {
		b.WriteString("## 历史训练反馈\n")
		for _, r := range history {
			fmt.Fprintf(&b, "第 %d 轮：success_rate=%.2f, mean_return=%.2f\n", r.Index, r.SuccessRate, r.MeanReturn)
			if d := Diagnose(spec, r.Diagnostics); d != "" {
				fmt.Fprintf(&b, "%s\n", d)
			}
			fmt.Fprintf(&b, "奖励代码：\n%s\n\n", r.RewardCode)
		}
		if best := BestRound(history); best != nil && best.SuccessRate > 0 {
			fmt.Fprintf(&b, "你目前的最优历史是第 %d 轮（success_rate=%.2f, mean_return=%.2f）。请在它的基础上改进；若无法进一步提升，至少保持接近，不要显著降低成功率。\n", best.Index, best.SuccessRate, best.MeanReturn)
		}
		b.WriteString("请根据以上反馈改进奖励函数，提升成功率与回报（尤其针对成功率低或失败的轮次）。\n")
	}
	return b.String()
}

func successDesc(spec TaskSpec) string {
	switch spec.SuccessRule {
	case "survive":
		return fmt.Sprintf("任务成功 = 智能体撑满整个回合（约 %d 步）不失败", spec.MaxSteps)
	case "goal":
		return fmt.Sprintf("任务成功 = 智能体在 %d 步内达成目标（terminated=True 且达成）", spec.MaxSteps)
	default:
		return spec.SuccessRule
	}
}

// Diagnose 把诊断指标转成给 LLM 的、可读的行为诊断文字。
// 目的：让 LLM 不只看到"成功率低"，还能看到"车在振荡/没接近目标"等 reward hacking 签名，
// 从而跳出"离目标越近奖励越高"这类错误范式。
func Diagnose(spec TaskSpec, d map[string]float64) string {
	if len(d) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString("诊断：")

	if maxP, ok := d["max_progress"]; ok {
		if gv, ok := d["goal_value"]; ok {
			fmt.Fprintf(&b, "最高到达进度 %.3f（目标 %.3f，还差 %.2f）", maxP, gv, gv-maxP)
		} else {
			fmt.Fprintf(&b, "最高到达进度 %.3f", maxP)
		}
	}
	if ml, ok := d["mean_length"]; ok {
		fmt.Fprintf(&b, "平均存活 %.1f 步", ml)
	}
	if mav, ok := d["mean_abs_motion"]; ok {
		fmt.Fprintf(&b, "；平均 |速度| %.3f", mav)
	}
	if or, ok := d["oscillation_rate"]; ok {
		fmt.Fprintf(&b, "；速度方向翻转率 %.2f/步", or)
	}
	b.WriteString("。\n解读：")

	gv, hasGoal := d["goal_value"]
	maxP, hasMaxP := d["max_progress"]
	or, hasOr := d["oscillation_rate"]
	mav, hasMav := d["mean_abs_motion"]

	closeEnough := hasGoal && hasMaxP && maxP >= gv-0.2
	stuck := hasMav && mav < 0.02     // 车几乎不动（冻在谷底）
	oscillating := hasOr && or > 0.05 // 速度方向频繁翻转（原地振荡）
	// 目标停滞：能动起来，但最高进度仍远低于目标（goal 信号太弱，学不到冲顶）
	stalled := hasGoal && hasMaxP && maxP < gv-0.2 && !stuck && !oscillating

	switch {
	case closeEnough:
		b.WriteString("车已能接近目标，可微调奖励让到达更稳定（例如加大到达奖励、减小时间惩罚）。")
	case stuck && hasGoal && hasMaxP:
		b.WriteString("车从未接近目标，且几乎原地不动（平均 |速度| 极低）——奖励把车『冻』在谷底，典型原因是你只奖励『朝目标方向(向右)』的速度、或惩罚了『向左』，而车恰恰需要先向左加速蓄力。")
		b.WriteString("根因：本任务车动力不足，必须先向左加速蓄力、再靠惯性冲上右坡，因此奖励必须对『速度大小(动能)』方向无关。")
		b.WriteString("建议：核心奖励项用 abs(velocity)（速度的绝对值，方向无关，可乘以系数放大），并给到达目标(terminated=True)一个超大额奖励（goal_bonus >= 100，远大于单步连续奖励）；不要对 position 或 velocity 的带符号值做奖励/惩罚。")
	case oscillating && hasGoal && hasMaxP:
		b.WriteString("车从未接近目标，且速度方向频繁翻转（原地振荡）——奖励制造了局部最优，车在小幅摆动骗取奖励。")
		b.WriteString("建议：核心奖励项用 abs(velocity)，并给到达目标(terminated=True)超大额奖励（goal_bonus >= 100）；移除任何让车在小幅摆动中获益的项（例如对 position 的连续奖励）。")
	case stalled:
		b.WriteString("车能动起来，但最高进度始终远低于目标——说明奖励的『到达目标』信号太弱，智能体学会了在谷底小幅蓄力，却没学会冲顶。")
		b.WriteString("根因：到达目标的奖励幅度不够（例如只给 +10，或又被 clamp 压到与单步连续奖励同量级），或额外加了 position 引导/恒定时间惩罚干扰蓄力。")
		b.WriteString("建议：把 goal_bonus 加大到 >= 100（远大于单步连续奖励的累计），并移除 reward 的 clamp（不要用 max(min(...)) 把 goal 信号压死）；核心奖励用 abs(velocity)，去掉 position_hint 与恒定时间惩罚。")
	default:
		b.WriteString("根据以上指标调整奖励，尤其关注是否陷入局部最优或原地振荡。")
	}
	return b.String()
}

// extractRewardCode 从 LLM 原始输出中稳健地提取 reward 代码。
func extractRewardCode(content string) (string, error) {
	content = strings.TrimSpace(content)
	// 1) 优先提取 ```python ... ``` 代码块
	if i := strings.Index(content, "```"); i >= 0 {
		rest := content[i+3:]
		rest = strings.TrimPrefix(rest, "python")
		rest = strings.TrimPrefix(rest, "Python")
		rest = strings.TrimSpace(rest)
		if j := strings.Index(rest, "```"); j >= 0 {
			code := strings.TrimSpace(rest[:j])
			if strings.Contains(code, "def compute_reward") {
				return code, nil
			}
		}
	}
	// 2) 兜底：从 def compute_reward 开始截取到结尾
	if i := strings.Index(content, "def compute_reward"); i >= 0 {
		return strings.TrimSpace(content[i:]), nil
	}
	return "", fmt.Errorf("LLM 输出中未找到 compute_reward 函数")
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}

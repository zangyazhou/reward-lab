package llm

import (
	"strings"
	"testing"
)

// TestDetectHacking 验证反 reward hacking 检测器的三种签名与边界。
func TestDetectHacking(t *testing.T) {
	cases := []struct {
		name string
		d    map[string]float64
		want bool // 是否命中 hacking
	}{
		{"nil 诊断不 panic", nil, false},
		{"空诊断", map[string]float64{}, false},
		{"冻住", map[string]float64{"mean_abs_motion": 0.01}, true},
		{"不冻(刚过阈值)", map[string]float64{"mean_abs_motion": 0.025}, false},
		{"振荡", map[string]float64{"oscillation_rate": 0.06}, true},
		{"不振荡(刚过阈值)", map[string]float64{"oscillation_rate": 0.04}, false},
		{"目标停滞(有 goal,进度远低于目标)", map[string]float64{
			"goal_value": 0.5, "max_progress": 0.2, "mean_abs_motion": 0.03, "oscillation_rate": 0.02,
		}, true},
		{"目标接近(不拦)", map[string]float64{
			"goal_value": 0.5, "max_progress": 0.45, "mean_abs_motion": 0.03, "oscillation_rate": 0.02,
		}, false},
		{"无 goal 环境(如 CartPole)不触发目标停滞", map[string]float64{
			"mean_length": 400.0, "mean_abs_motion": 0.5, "oscillation_rate": 0.02,
		}, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := DetectHacking(c.d).Hacking; got != c.want {
				t.Fatalf("DetectHacking(%v).Hacking = %v, 期望 %v", c.d, got, c.want)
			}
		})
	}
}

// TestDiagnose 验证诊断文本覆盖三种 hacking 形态，且给能量化建议。
func TestDiagnose(t *testing.T) {
	spec := TaskSpec{TaskName: "爬山车", SuccessRule: "goal", MaxSteps: 200}

	frozen := map[string]float64{
		"goal_value": 0.5, "max_progress": 0.1, "mean_abs_motion": 0.01, "oscillation_rate": 0.02,
	}
	if s := Diagnose(spec, frozen); !strings.Contains(s, "abs(velocity)") || !strings.Contains(s, "100") {
		t.Fatalf("冻住诊断应含 abs(velocity) 与量化的 goal_bonus>=100，得到: %s", s)
	}

	osc := map[string]float64{
		"goal_value": 0.5, "max_progress": 0.1, "mean_abs_motion": 0.03, "oscillation_rate": 0.08,
	}
	if s := Diagnose(spec, osc); !strings.Contains(s, "振荡") {
		t.Fatalf("振荡诊断应含『振荡』，得到: %s", s)
	}

	stalled := map[string]float64{
		"goal_value": 0.5, "max_progress": 0.2, "mean_abs_motion": 0.03, "oscillation_rate": 0.02,
	}
	if s := Diagnose(spec, stalled); !strings.Contains(s, "goal_bonus") {
		t.Fatalf("目标停滞诊断应含 goal_bonus 量化建议，得到: %s", s)
	}

	close := map[string]float64{
		"goal_value": 0.5, "max_progress": 0.45, "mean_abs_motion": 0.03, "oscillation_rate": 0.02,
	}
	if s := Diagnose(spec, close); !strings.Contains(s, "接近目标") {
		t.Fatalf("接近目标诊断应含『接近目标』，得到: %s", s)
	}

	if s := Diagnose(spec, nil); s != "" {
		t.Fatalf("空诊断应返回空串，得到: %s", s)
	}
}

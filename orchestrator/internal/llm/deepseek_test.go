package llm

import "testing"

func TestExtractRewardCode(t *testing.T) {
	cases := []struct {
		name  string
		in    string
		want  string
	}{
		{
			name: "标准代码块",
			in:   "```python\ndef compute_reward(obs, terminated):\n    return 1.0 - abs(obs[2])\n```",
			want: "def compute_reward(obs, terminated):\n    return 1.0 - abs(obs[2])",
		},
		{
			name: "代码块前有解释文字",
			in:   "好的，以下是奖励函数：\n\n```python\ndef compute_reward(obs, terminated):\n    return 1.0\n```\n希望有帮助",
			want: "def compute_reward(obs, terminated):\n    return 1.0",
		},
		{
			name: "无代码块裸函数",
			in:   "def compute_reward(obs, terminated):\n    return -1.0",
			want: "def compute_reward(obs, terminated):\n    return -1.0",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, err := extractRewardCode(c.in)
			if err != nil {
				t.Fatalf("extractRewardCode(%q) 出错: %v", c.in, err)
			}
			if got != c.want {
				t.Errorf("extractRewardCode(%q)\n  got  = %q\n  want = %q", c.in, got, c.want)
			}
		})
	}
}

func TestExtractRewardCodeNotFound(t *testing.T) {
	if _, err := extractRewardCode("抱歉，我无法完成这个任务"); err == nil {
		t.Fatal("期望在无函数输出时返回错误，实际为 nil")
	}
}

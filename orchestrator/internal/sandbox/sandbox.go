// Package sandbox 对 LLM 生成的 reward 代码做基础校验（沙箱）。
package sandbox

import (
	"fmt"
	"os"
	"os/exec"
	"strings"
)

// forbidden 是 reward 代码里不允许出现的调用，防止 LLM 生成危险/越界代码
// （reward 会在训练进程内被 exec 执行，故需做最小化的防御）。
var forbidden = []string{
	"import os", "import sys", "import subprocess", "import socket",
	"__import__", "open(", "eval(", "exec(",
}

// Validate 检查 reward 文件：禁止危险调用 + Python 语法检查。
func Validate(python, path string) error {
	if python == "" {
		python = "python"
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("读取 reward 文件失败: %w", err)
	}
	src := string(data)
	for _, bad := range forbidden {
		if strings.Contains(src, bad) {
			return fmt.Errorf("reward 代码含禁止的调用 %q（沙箱拒绝）", bad)
		}
	}

	// 语法检查（ast.parse 不执行代码，不产生 .pyc 残留）
	cmd := exec.Command(python, "-c",
		"import ast,sys; ast.parse(open(sys.argv[1], encoding='utf-8').read())", path)
	if out, err := cmd.CombinedOutput(); err != nil {
		return fmt.Errorf("reward 语法错误: %v\n%s", err, out)
	}
	return nil
}

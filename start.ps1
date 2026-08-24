<#
Evan Agent 一键启动脚本
运行环境：Windows PowerShell
放在 Evan Agent 根目录执行
#>
$workDir = $PSScriptRoot
Set-Location $workDir

# 检查 uv 是否可用
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "❌ 未检测到 uv，请先安装 uv：" -ForegroundColor Red
    Write-Host "irm https://astral.sh/uv/install.ps1 | iex"
    Read-Host "按回车退出"
    exit 1
}

# 检查 .env 密钥文件
if (-not (Test-Path ".env")) {
    Write-Host "❌ 未找到 .env 文件！请复制 .env.example 另存为 .env，填入阿里云百炼密钥" -ForegroundColor Red
    Read-Host "按回车退出"
    exit 1
}

# 仅初始化一次虚拟环境 & 同步依赖
if (-not (Test-Path ".venv")) {
    Write-Host "🔧 创建虚拟环境..."
    uv venv
}
Write-Host "🔧 同步依赖包..."
uv sync

# 主循环：执行完成回到菜单，无需重启脚本
while ($true) {
    Clear-Host
    Write-Host "===== Evan Agent 一键启动工具 =====" -ForegroundColor Cyan
    Write-Host "工作目录: $workDir"
    Write-Host "1: 运行单元测试 tests"
    Write-Host "2: 【公共主线】执行自动评测 eval.run_eval"
    Write-Host "3: 多角色协同 CLI 演示（常驻交互控制台）"
    Write-Host "4: 启动 Streamlit Trace可视化网页"
    Write-Host "5: MCP分支专项测试"
    Write-Host "6: MCP对照实验"
    Write-Host "7: 单Agent连续对话 Chat 控制台（Claude Code 风格）"
    Write-Host "8: Web 工作台（单Agent对话 + Session管理 + Trace面板）"
    Write-Host "q: 退出脚本"
    $sel = Read-Host "`n请输入数字选择功能"

    if ($sel -eq "q") {
        Write-Host "👋 退出启动脚本"
        break
    }

    try {
        switch ($sel) {
            "1" {
                uv run pytest tests/ -v
            }
            "2" {
                uv run python -m eval.run_eval
            }
            "3" {
                uv run python app/cli_demo.py
            }
            "4" {
                uv run streamlit run app/visualize/streamlit_app.py
            }
            "5" {
                uv run python -m mcp_ext.mcp_eval.mcp_test
            }
            "6" {
                uv run python -m mcp_ext.mcp_eval.mcp_compare
            }
            "7" {
                uv run python app/chat_loop.py
            }
            "8" {
                uv run streamlit run app/web/app.py
            }
            default {
                Write-Host "❌无效输入！" -ForegroundColor Red
            }
        }
    }
    catch {
        Write-Host "`n⚠️执行过程捕获异常：$_" -ForegroundColor Red
    }

    Write-Host "`n✅ 当前功能执行完成"
    Read-Host "按回车键返回主菜单"
}

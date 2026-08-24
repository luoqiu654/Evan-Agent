# Evan Agent — 手写多智能体 Coding Agent Runtime

从零手写的智能体运行时与多角色协同工作台。不使用 LangGraph、OpenAI Agents SDK、DeepSeek-Harness 等现成 Agent 框架，Runtime 内核全部自行实现：一个 ReAct 状态机驱动所有角色，上层按"内核唯一、演示分层"的原则组织多智能体编排、连续对话界面与全链路 Trace。

项目分三层：

1. 公共主线（内核）：手写 AgentLoop 状态机 + 多厂商 LLM 适配 + 工具系统（注册、Schema 校验、权限白名单、执行、重试退避降级）+ Session 状态隔离 + 全链路 Trace + 25 条自动评测；
2. 上层演示：10 个角色 Profile + 多智能体调度器（含产出验证与失败重派发）+ 连续对话 CLI + Streamlit Web 工作台 + Trace 可视化回放，主线正确性不依赖该层；
3. MCP 选做分支：自研 MCP Client / Server，经适配器接入工具系统，不改动内核源码，并附本地与远程工具的对照实验。

## 一、功能特性

### 1. 手写 Runtime 内核（core/agent.py）

- ReAct 循环状态机：LLM 推理、工具调用、观测回填、终止判定全部手写，无框架黑盒；
- 同一 Session 可反复调用 agent_run，消息历史自动累积，天然支持多轮连续对话，重派发机制也建立在这一能力之上；
- 运行限制器（core/limits.py）：max_step 与 max_run_seconds 双限制，超限以正常原因终止而非抛异常崩溃；
- 防死循环：连续重复的相同工具调用会被检测并强制终止。

### 2. 多厂商 LLM 统一接入（core/llm/）

- BaseLLM 抽象基类 + 工厂模式（create_llm），按 profile 或环境变量切换；
- 支持四类后端：DashScope（通义千问 qwen-max / qwen-plus 等）、智谱 GLM（glm-4-plus）、本地推理服务（LM Studio / Ollama 等 OpenAI 兼容端点）、Mock；
- MockLLM 离线确定性模拟：行为完全由任务文本中的指令驱动，无 API Key 也能端到端跑通全部流程，保证评测与测试离线可复现。

### 3. 工具系统（core/tools/ + tools_impl/）

- 注册中心：工具以 JSON Schema 声明参数，调用前做严格校验；
- 权限控制：每个角色的工具白名单在 Profile 中声明，越权调用直接拒绝；
- 容错执行（core/tools/resilience.py）：区分可重试与不可重试异常，可重试异常自动指数退避重试，重试耗尽自动降级或返回标准化错误观测；
- 标准化 observation：任何一层异常都被捕获并转为统一结构（success / result / error / attempts / duration_ms / degraded 等字段），程序全程不崩溃；
- Coding 工具集：file_read、file_write、file_edit（精确字符串替换）、dir_list（目录树，自动过滤噪声目录）、code_search（正则检索）、shell_run（超时防护与危险命令拦截）、code_run（隔离子进程执行 Python 片段）。

### 4. Session 管理与连续对话（app/session_manager.py、app/chat_loop.py）

- 用户级会话：创建、列出、切换、重命名、删除，state.json + messages.json 持久化，重启自动恢复；
- 隔离：每个会话独立 workspace 目录与 trace 目录，互不污染；
- Claude Code 风格 CLI：14 个内置命令（会话管理、模型切换、多行输入、历史查看等），支持在一个进程内连续多轮对话。

### 5. 多智能体协同调度（app/multi_agent_orchestrator.py）

- 10 角色流水线：项目规划分析师、开发总指挥、三个开发工程师、三个测试工程师、部署打包专家、主智能体汇总；
- 产出验证：每个角色执行完毕后校验是否真正完成工作。开发角色必须调用过工具且在 workspace 产出新文件；测试角色必须有工具调用或实质性方案输出；其余角色要求非空结论。解决子角色"只输出文字不产出文件、整条流水线空转"的问题；
- 失败重派发：验证失败时向同一 Session 追加失败原因与强制要求后再次执行（最多 2 次），利用连续对话机制让角色基于上一轮反馈自我修正，仍失败则告警并继续，不阻塞流水线；
- 运行隔离：每次 run_project 使用独立 workspace/{run_id}/ 目录，文件产出集中管理，结束后恢复现场。

### 6. Web 工作台（app/web/）

- Streamlit 三栏布局：左侧会话管理（新建、切换、重命名、删除）、中间单 Agent 连续对话（气泡消息、工具调用卡片、运行统计）、右侧 Trace 详情面板；
- Trace 面板支持文件选择、元信息指标、ReAct 步骤时间线与事件类型过滤；
- 与 CLI 共用同一套 SessionManager，会话数据互通。

### 7. 全链路 Trace（core/trace.py + app/visualize/）

- 每一步都留痕：llm_call、llm_response、tool_call、tool_observation、tool_retry、error、session_start、session_end；
- 记录参数、结果、耗时、重试次数、降级标记，按角色（agent_name）区分多智能体；
- JSON 导出，配套 Streamlit 回放界面（app/visualize/streamlit_app.py）逐步回看执行过程。

### 8. 自动评测与单元测试

- eval/：25 条评测 case 直接 import 内核运行，不经过任何上层演示代码，默认离线 Mock 模式，结果确定性可复现；
- tests/：56 条 pytest 单元测试，覆盖状态机、工具注册与执行、容错、Session 隔离、Coding 工具等内核模块。

### 9. MCP 选做分支（mcp_ext/）

- 自研 MCP Client 与 MCP Server（stdio 协议）；
- 适配器模式将远程 MCP 工具包装为内核可识别的工具对象接入工具系统，全程不修改 core 源码；
- 附本地工具与远程 MCP 工具的对照实验脚本与报告。

## 二、项目优势

1. 零框架依赖：内核约两千行可读 Python，每一行行为可审计、可调试，无框架黑盒与版本耦合风险；
2. 分层解耦：core 完全不依赖上层，可脱离 app 独立 import 运行；eval 与 tests 只验证内核，主线正确性不被演示层影响；MCP 经适配器接入，内核保持纯净；
3. 离线可复现：MockLLM 使评测、测试、演示全部可脱离网络与 API Key 运行，任何环境下一键复现相同结果；
4. 工程化容错：重试、指数退避、降级、标准化错误观测层层设防，单点故障不扩散为进程崩溃；
5. 防空转设计：多智能体流水线带产出验证与重派发，用工程手段约束 LLM"说到做到"，而不是放任其输出文字交差；
6. 全链路可追溯：从 LLM 调用到工具执行再到重试降级，每一步都有 Trace 记录与可视化回放，问题定位不靠猜。

## 三、目录结构

| 目录 | 职责 | 定位 |
|---|---|---|
| core/ | Runtime 内核：AgentLoop 状态机、LLM 抽象与多厂商客户端、工具注册/校验/执行/容错、Session 隔离、Trace、运行限制 | 公共主线（核心） |
| tools_impl/ | 本地工具实现：计算器、文件读写、模拟搜索、Coding 工具集、容错演示工具 | 公共主线 |
| eval/ | 自动评测：25 条 case，直接 import core 验证 | 公共主线 |
| tests/ | 内核单元测试（pytest） | 公共主线 |
| profiles/ | 10 个角色 YAML 配置（仅配置，不含业务逻辑） | 演示层配置 |
| app/ | 上层演示：多智能体调度器、连续对话 CLI、Session 管理、Web 工作台、Trace 可视化 | 演示层 |
| mcp_ext/ | MCP 分支：Client、Server Demo、适配器、对照实验 | 选做 |
| traces_output/ | Trace JSON 运行产物，供可视化消费 | 运行产物（不入库） |

## 四、快速开始

环境准备（uv，Windows PowerShell）：

```powershell
cd "Evan Agent"
uv venv .venv
.venv\Scripts\activate
uv pip install -r requirements.txt
```

推荐通过统一入口启动（交互式菜单，含评测、测试、CLI 演示、连续对话、Web 工作台等 8 项）：

```powershell
.\start.ps1
```

或直接运行各模块：

```powershell
# 1. 自动评测（默认离线 Mock 模式；--mode qwen 切换真实模型）
python eval/run_eval.py

# 2. 内核单元测试
python -m pytest tests -q

# 3. 多角色协同演示（CLI）
python app/cli_demo.py "开发一个待办事项管理Web应用"

# 4. 单 Agent 连续对话（Claude Code 风格）
python app/chat_loop.py

# 5. Web 工作台（对话 + 会话管理 + Trace 面板）
streamlit run app/web/app.py

# 6. Trace 可视化回放
streamlit run app/visualize/streamlit_app.py

# 7. MCP：启动自研 Server（stdio 协议，独立进程）
python -m mcp_ext.mcp_server_demo

# 8. MCP：功能测试与本地/远程对照实验
python -m mcp_ext.mcp_eval.mcp_test
python -m mcp_ext.mcp_eval.mcp_compare
```

## 五、环境变量

| 变量 | 说明 | 默认 |
|---|---|---|
| AGENT_LLM_MODE | LLM 模式：mock（离线确定性）/ qwen（真实模型）/ auto（有 Key 用真实模型，否则 mock） | auto |
| LLM_API_KEY（或 DASHSCOPE_API_KEY / QWEN_API_KEY） | 阿里云百炼 DashScope API Key | 无 |
| ZHIPU_API_KEY | 智谱 AI API Key（provider=zhipu） | 无 |
| LOCAL_LLM_BASE_URL | 本地推理服务端点（provider=local） | 无 |
| QWEN_BASE_URL | OpenAI 兼容端点 | https://dashscope.aliyuncs.com/compatible-mode/v1 |
| QWEN_MODEL | 模型名 | qwen-plus |
| AGENT_TRACE_DIR | Trace 输出目录 | 项目根/traces_output |
| AGENT_WORKSPACE_DIR | file_read / file_write 工具的工作目录 | 项目根/workspace |

完整示例见 .env.example，复制为 .env 后填写，.env 不会被提交。

## 六、设计约束（自检项）

- core/ 内没有 MCP 代码，也没有多 Agent 调度逻辑（调度全部在 app/ 演示层）；
- core/ 完全独立，可脱离 app/ 直接 import 运行；
- eval/ 与 tests/ 只 import core，不依赖 app 与可视化层；
- MCP 代码全部位于 mcp_ext/，经适配器对接工具系统，不改动 core 源码；
- Trace 全链路携带角色名称，供可视化区分多智能体；
- 主线 25 条自动评测 case、56 条单元测试全部通过；
- 工具容错（重试 + 指数退避 + 降级）与产出验证（防空转 + 重派发）为主线实质性增强。

## 七、作者

Yifan Cai（luoqiu654） — https://github.com/luoqiu654

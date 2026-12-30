# 任务三：ReAct 智能体（LangGraph 工具调用）

一个能自己决定"要不要用工具、用哪个工具、用完再看结果"的最小智能体。

## 一、项目结构

```
react_agent/
├── .env.example        环境变量模板（复制成 .env 再填密钥）
├── .gitignore
├── requirements.txt
├── tools.py            三个工具：calculator / current_time / get_weather
├── agent_graph.py      ★主程序：手写 LangGraph 的 ReAct 循环
├── agent_prebuilt.py   对照组：官方 create_react_agent 的十行版本
└── README.md
```

## 二、运行步骤

```bash
# 1. 装依赖
python -m venv .venv
.venv\Scripts\activate            # Windows；macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2. 配置密钥（沿用任务一的 DeepSeek Key 即可）
copy .env.example .env            # macOS/Linux: cp .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY

# 3. 单次提问
python agent_graph.py "23*47+15 等于多少"

# 4. 交互模式
python agent_graph.py

# 5. 对照组
python agent_prebuilt.py "岳阳现在天气怎么样"
```

## 三、这个 Demo 到底做了什么

LangGraph 把智能体建模成一张**有状态的图**。本项目的图只有两个节点：

| 节点 | 作用 | 代码 |
|---|---|---|
| `agent` | 大模型思考，决定输出答案还是调用工具 | `agent_node()` |
| `tools` | 真正执行工具函数，把结果写回消息列表 | `ToolNode(ALL_TOOLS)` |

边（也就是控制流）：

```
START → agent ─┬─ 有 tool_calls → tools → agent（回到思考）
               └─ 没有 tool_calls → END
```

- `START → agent`：入口固定的普通边。
- `agent → tools / END`：`tools_condition` 条件边，判断依据是最后一条 `AIMessage` 里有没有 `tool_calls`。
- `tools → agent`：**这条回边就是 ReAct 的灵魂**，让模型能"观察"工具结果再重新思考，形成循环。
- `recursion_limit=15`：熔断机制，模型如果陷入反复调工具的死循环，会在第 15 步抛错停下。

状态用 `TypedDict` + `add_messages` reducer 定义：

```python
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
```

`add_messages` 意味着新消息是**追加**到列表末尾，而不是覆盖，这样模型每次思考都能看到完整的"问题—行动—观察"历史。

## 四、三个工具的设计

| 工具 | 输入 | 实现要点 |
|---|---|---|
| `calculator` | 算式字符串，如 `(12+8)*3/5` | 用 `ast` 解析表达式后逐节点求值，**不用 `eval`**，防止模型被诱导执行任意代码；同时限制了指数大小 |
| `current_time` | 城市名 | 用 `zoneinfo` 拿到该城市时区的真实时间，不是写死的 |
| `get_weather` | 城市名 | 调用免费接口 wttr.in；断网时回退到内置示例数据，并明确标注"离线示例数据" |

工具函数的 docstring 就是模型看到的工具说明。写清楚"能做什么、参数格式"，模型才不容易传错参数——这是工具调用里最容易翻车的地方。

## 五、建议的演示问题（报告截图用）

1. **纯对话（不调工具）**：`你好，介绍一下你自己` —— 验证没有 `tool_calls` 时直接 END。
2. **单工具**：`2的10次方是多少` —— 走一轮 agent → tools → agent。
3. **多工具并行**：`23*47+15 等于多少？顺便看下岳阳现在几点` —— 一次 `AIMessage` 里带两个 `tool_calls`，验证并发执行。
4. **多步串联**：`现在几点了？如果已经过了晚上6点，提醒我该休息了` —— 模型必须先查时间才能下判断。
5. **工具报错自愈**：`帮我算一下 (12+8*3` —— 括号不闭合，观察模型收到错误后是否会修正参数重试。
6. **能力边界**：`帮我查一下明天岳阳的股票行情` —— 没有对应工具，模型应说明做不到，而不是编造。

## 六、报告里可以直接用的观察结论

- **ReAct 的价值**：模型本身算不对长算式（`23*47+15` 常算错），接上计算器后结果 100% 准确。这说明"工具"补的是模型的确定性短板。
- **轨迹可解释**：每一步的 `[思考]/[行动]/[观察]` 都来自状态里的消息对象，不是事后编的日志。这是 LangGraph 相比手写 while 循环最实用的地方——过程天然可审计。
- **循环需要保险丝**：去掉 `recursion_limit` 后，某些参数错误的场景会反复重试同一工具。加限制是工程必需项。
- **工具描述即 Prompt**：把 `calculator` 的 docstring 从"计算表达式"改成模糊描述，模型传参错误率会明显上升，可以做成对比实验。

## 七、常见报错

| 报错 | 原因 | 处理 |
|---|---|---|
| `缺少 DEEPSEEK_API_KEY` | `.env` 没建或没填 | 复制 `.env.example` 为 `.env` |
| `401 Authentication Fails` | key 复制不完整/有空格 | 重新粘贴，注意首尾空白 |
| 模型一直不调工具，自己心算 | 系统提示约束不够 | 在 `SYSTEM_PROMPT` 里强调"算术必须调用 calculator" |
| `INVALID_TOOL_PARAMETERS` | 模型传的参数与 schema 不符 | 把 docstring 里的参数格式写得更具体 |
| `GraphRecursionError` | 超过 15 步 | 提高 `recursion_limit`，或检查工具是否总返回错误 |
| `ModuleNotFoundError: langgraph` | venv 没激活 | 先激活虚拟环境再装依赖 |

"""ReAct 智能体 Demo：用 LangGraph 手写"思考 → 行动 → 观察 → 再思考"循环。

运行方式：
    python agent_graph.py                      # 交互模式，一行一个问题
    python agent_graph.py "23*47+15 等于多少"    # 直接提问

整体结构：
    START → agent（大模型思考，决定是否调工具）
             ├─ 有 tool_calls → tools（执行工具）→ 回到 agent
             └─ 没有 tool_calls → END（输出最终答案）
"""

from __future__ import annotations

import json
import os
import sys
from typing import Annotated, Sequence, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from tools import ALL_TOOLS

SYSTEM_PROMPT = """你是一个会使用工具的助手，工作方式是 ReAct：先思考需要什么信息，
必要时调用工具，看到工具返回结果后再决定下一步，最后用中文给出简洁答案。

可以使用的工具：
- calculator：做数学计算。凡是需要精确算术，必须调用它，不要心算。
- current_time：查今天日期、当前时间、星期。
- get_weather：查某城市当前天气。

规则：
1. 需要工具时一次可以调用多个，但不要重复调用同一个工具查同样的参数。
2. 工具返回的结果就是事实，不要推翻它。
3. 如果工具报错，读懂错误再修正参数重试，最多重试一次。
4. 回答控制在 3 句话以内，直接给结果，不要复述工具的原始输出格式。"""


class AgentState(TypedDict):
    """图里流动的状态，只有一个字段：对话消息列表。

    add_messages 表示新消息"追加"而不是"覆盖"，这是 LangGraph 的 reducer 机制。
    """

    messages: Annotated[Sequence[BaseMessage], add_messages]


def build_agent():
    """组装 LangGraph 图，返回可执行对象。"""
    load_dotenv()

    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit(
            "缺少 DEEPSEEK_API_KEY。请复制 .env.example 为 .env 并填入你的密钥。"
        )

    llm = ChatOpenAI(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
        api_key=api_key,
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        temperature=0,
        timeout=60,
    )

    # 绑定工具：之后模型返回的就不再是纯文本，而可能带上 tool_calls
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    def agent_node(state: AgentState) -> dict:
        """思考节点：把全部历史消息交给大模型，由它决定下一步。"""
        response = llm_with_tools.invoke(
            [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        )
        return {"messages": [response]}

    # 工具节点：LangGraph 自带的 ToolNode 会自动读 AIMessage.tool_calls，
    # 找到对应函数执行，并把结果包装成 ToolMessage 写回状态。
    tool_node = ToolNode(ALL_TOOLS)

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "agent")

    # tools_condition 是官方提供的路由函数：
    # 如果最后一条 AIMessage 有 tool_calls，就走向 "tools"；否则走向 END。
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})

    # 关键的一条边：工具执行完必须回到 agent 再思考一次，这就是 ReAct 的循环
    graph.add_edge("tools", "agent")

    return graph.compile()


def print_step(message: BaseMessage) -> None:
    """把 LangGraph 内部的一步翻译成人能看懂的执行轨迹。"""
    if isinstance(message, AIMessage):
        tool_calls = getattr(message, "tool_calls", None) or []
        if message.content:
            print(f"  [思考] {message.content}")
        for call in tool_calls:
            args = json.dumps(call.get("args", {}), ensure_ascii=False)
            print(f"  [行动] 调用工具 {call.get('name')}，参数 {args}")
    elif isinstance(message, ToolMessage):
        content = str(message.content)
        if len(content) > 200:
            content = content[:200] + "……"
        print(f"  [观察] {content}")


def ask(app, question: str) -> None:
    """跑一轮问答，并打印完整执行轨迹。"""
    print(f"\n{'=' * 60}\n用户：{question}\n{'-' * 60}")

    inputs = {"messages": [HumanMessage(content=question)]}
    # recursion_limit 是"最多走多少步"的保险丝，防止模型在循环里停不下来
    result = app.invoke(inputs, config={"recursion_limit": 15})

    messages = result["messages"]
    # 从用户问题之后开始打印，跳过前面的 SystemMessage
    for msg in messages[1:]:
        print_step(msg)

    final = messages[-1]
    print(f"{'-' * 60}\n最终回答：{final.content}\n")

    tool_names = [
        call.get("name")
        for msg in messages
        if isinstance(msg, AIMessage)
        for call in (getattr(msg, "tool_calls", None) or [])
    ]
    if tool_names:
        print(f"本轮共调用工具 {len(tool_names)} 次：{'、'.join(tool_names)}")


def main() -> None:
    app = build_agent()
    print("ReAct 智能体已就绪，输入 exit 退出。")

    if len(sys.argv) > 1:
        ask(app, " ".join(sys.argv[1:]))
        return

    while True:
        try:
            question = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break
        if question.lower() in {"exit", "quit", "q"}:
            print("已退出。")
            break
        if not question:
            continue
        try:
            ask(app, question)
        except Exception as exc:
            print(f"运行出错：{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()

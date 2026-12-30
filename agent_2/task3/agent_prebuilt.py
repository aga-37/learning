"""对照组：用 LangGraph 官方预构建的 create_react_agent 实现同一个智能体。

作用只是让你对比"手写图"和"官方封装"的差别：
官方版本内部就是 agent_graph.py 里那套 节点 + 条件边 + 循环，
所以代码只有 10 行左右。作业里建议主交 agent_graph.py，因为能体现你理解原理。

运行：python agent_prebuilt.py "岳阳现在天气怎么样"
"""

from __future__ import annotations

import os
import sys

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from tools import ALL_TOOLS
from agent_graph import SYSTEM_PROMPT


def main() -> None:
    load_dotenv()
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("缺少 DEEPSEEK_API_KEY，请先配置 .env")

    llm = ChatOpenAI(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
        api_key=api_key,
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        temperature=0,
    )

    app = create_react_agent(llm, ALL_TOOLS, prompt=SYSTEM_PROMPT)
    question = " ".join(sys.argv[1:]) or "现在几点？顺便算一下 125*8 是多少"
    result = app.invoke({"messages": [("human", question)]},
                        config={"recursion_limit": 15})
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()

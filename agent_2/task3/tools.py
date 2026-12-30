"""三个供 ReAct 智能体调用的工具。

每个工具都用 @tool 装饰器定义，函数的 docstring 就是大模型看到的"工具说明书"，
所以 docstring 必须写清楚：这个工具能干什么、参数是什么格式。
"""

from __future__ import annotations

import ast
import operator
from datetime import datetime
from urllib.parse import quote
from urllib.request import urlopen
from zoneinfo import ZoneInfo

from langchain_core.tools import tool

# ---------------------------------------------------------------------------
# 工具 1：计算器
# ---------------------------------------------------------------------------

# 只允许这些运算，避免直接 eval 造成的代码执行漏洞
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("只支持数字常量")
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _BIN_OPS:
            raise ValueError(f"不支持的运算符：{op_type.__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        # 防止 9**9**9 这类超大指数把内存打爆
        if op_type is ast.Pow and (abs(right) > 100 or abs(left) > 10**6):
            raise ValueError("指数过大，拒绝计算")
        return _BIN_OPS[op_type](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("表达式里有不支持的内容，只能做四则运算、乘方和取余")


@tool
def calculator(expression: str) -> str:
    """计算一个数学表达式，支持 + - * / // % ** 和括号。

    参数 expression 必须是纯数学表达式字符串，例如 "(12+8)*3/5" 或 "2**10"。
    不要传入文字、变量名或等号，只传等号左边的算式。
    """
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _eval_node(tree.body)
    except Exception as exc:  # 把错误信息返回给模型，让它自己修正
        return f"计算失败：{exc}"

    # 整数结果去掉小数点，好看一些
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return f"{expression.strip()} = {result}"


# ---------------------------------------------------------------------------
# 工具 2：查当前时间
# ---------------------------------------------------------------------------


@tool
def current_time(city: str = "北京") -> str:
    """查询指定城市的当前日期、时间和星期。

    参数 city 填城市中文名，例如"北京""上海""岳阳"。
    用于回答"现在几点""今天几号""今天星期几"这类问题。
    """
    # 城市名 -> 时区；表里没有的城市默认按北京时间处理
    timezone_map = {
        "北京": "Asia/Shanghai",
        "上海": "Asia/Shanghai",
        "广州": "Asia/Shanghai",
        "深圳": "Asia/Shanghai",
        "岳阳": "Asia/Shanghai",
        "长沙": "Asia/Shanghai",
        "东京": "Asia/Tokyo",
        "伦敦": "Europe/London",
        "纽约": "America/New_York",
    }
    tz_name = timezone_map.get(city.strip(), "Asia/Shanghai")
    now = datetime.now(ZoneInfo(tz_name))

    weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    return (
        f"{city.strip()}当前时间：{now:%Y年%m月%d日 %H:%M:%S} "
        f"{weekdays[now.weekday()]}（时区 {tz_name}）"
    )


# ---------------------------------------------------------------------------
# 工具 3：查天气（真实接口 + 失败兜底）
# ---------------------------------------------------------------------------


@tool
def get_weather(city: str) -> str:
    """查询某个城市当前的天气状况，包括天气、气温、湿度和风速。

    参数 city 填城市中文名或英文名，例如"岳阳""Changsha"。
    用于回答"今天天气怎么样""要不要带伞"这类问题。
    """
    city = city.strip()
    if not city:
        return "查询失败：城市名不能为空"

    # wttr.in 是免费的天气接口，不需要 API Key
    url = f"https://wttr.in/{quote(city)}?format=%C+%t+%h+%w&lang=zh"
    try:
        with urlopen(url, timeout=6) as resp:
            text = resp.read().decode("utf-8").strip()
        if text and "Unknown" not in text and len(text) < 120:
            return f"{city}当前天气：{text}（数据来源 wttr.in）"
    except Exception:
        pass  # 断网、超时、被墙都走下面的兜底数据

    # 兜底：离线演示用的固定数据，避免网络不通时整个 Demo 跑不动
    mock = {
        "岳阳": "多云，气温 8℃，湿度 72%，东北风 2 级",
        "长沙": "小雨，气温 7℃，湿度 85%，北风 3 级",
        "北京": "晴，气温 -2℃，湿度 30%，西北风 4 级",
    }
    return (
        f"{city}当前天气：{mock.get(city, '晴间多云，气温 12℃，湿度 55%，微风')}"
        "（离线示例数据，未连接网络）"
    )


ALL_TOOLS = [calculator, current_time, get_weather]

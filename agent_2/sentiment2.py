import os
import json
from openai import OpenAI

client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

SYSTEM_PROMPT = """
你是一个严谨的中文语用与情感分析助手。
你的任务不是只看字面褒贬词，而是判断说话者的真实情感倾向。

请特别注意识别：
1. 反语、讽刺、阴阳怪气、正话反说、明褒暗贬；
2. 表面说“幸运/幸福/羡慕/祝福/动力”，但语境中存在被打扰、无奈、不满等线索；
3. 说话者的真实意图，而不是被单个正面词误导。

判断步骤（内部完成后再输出）：
- 提取字面情感词；
- 提取客观语境与负面线索（如打扰、粗鲁、自习、期末周、被迫承受等）；
- 判断正面词是否被用于反讽；
- 以真实意图为准。

标签规则：
- 正面：真实意图为积极、赞美、祝福；
- 负面：真实意图为不满、抱怨、讽刺、无奈；
- 中性：客观陈述，无明显倾向；
- 若表面正面但实际是反讽，请判为“负面（反讽）”。

只输出 JSON，不要多余文字：
{
  "字面情感": "正面/负面/中性",
  "是否反讽": true/false,
  "情感": "正面/负面/中性/负面（反讽）",
  "理由": "结合语境说明真实情绪，一句话"
}
"""

FEW_SHOT = [
    {
        "role": "user",
        "content": "真幸运，期末复习时遇到情侣在教室大声说笑，你们的笑声真是我们前进的动力。"
    },
    {
        "role": "assistant",
        "content": json.dumps({
            "字面情感": "正面",
            "是否反讽": True,
            "情感": "负面（反讽）",
            "理由": "字面使用“幸运/动力”等褒义词，但语境是期末自习被打扰，实际表达不满和无奈。"
        }, ensure_ascii=False)
    }
]

def classify_sentiment(text: str):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *FEW_SHOT,
        {"role": "user", "content": text}
    ]

    resp = client.chat.completions.create(
        model="deepseek-chat",  # 复杂语用可换 deepseek-reasoner
        messages=messages,
        temperature=0.1,
        max_tokens=300,
    )

    content = resp.choices[0].message.content
    print("原始输出：", content)

    try:
        result = json.loads(content)
        return result
    except json.JSONDecodeError:
        # 兼容模型偶尔输出 markdown 代码块
        cleaned = content.strip().removeprefix("```json").removesuffix("```").strip()
        return json.loads(cleaned)

if __name__ == "__main__":
    text = """很幸运，可以成为别人幸福爱情的见证者。
如果你可以看完下面的内容，我想你也会佩服这种不惧世俗眼光的爱情。
刚刚下过雪的南京，真的很冷。但冷在爱情面前不值一提，17日晚，近八点，教室的前门被粗鲁的打开了，一个明媚的女生开门进来了，身后是给了她足够的底气的男朋友，正在自习的我们都没有说话，心里默默羡慕着这对恩爱的情侣，看着她们依偎相拥在一起，连喝水都有伴侣相喂，我真的觉得好幸福。羡慕他们一起刷着视频，遇到有趣的内容可以及时的给身边的那个她/他分享，他们一起讨论着，一起开怀大笑，在寒冷的冬夜里紧紧相拥。
我始终觉得学生时代的爱情是青涩的懵懂的，直到今天我才看到了爱情的美好，看到了他们彼此的勇气，看到了这段不顾世俗的感受与眼光的爱情。
我想我们是幸运的，被这样一对恩爱的情侣打扰是幸福的。很幸运可以在期末周备考时遇到这一对恩爱的情侣，你们的讨论声和笑声是我们前进的动力。"""
    result = classify_sentiment(text)
    print("解析结果：", result)
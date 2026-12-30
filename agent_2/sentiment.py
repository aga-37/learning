import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),  # 从环境变量读 Key
    base_url="https://api.deepseek.com",
)

def classify_sentiment(text):
    # 系统提示词：规定模型怎么判断、按什么格式输出
    system_prompt = (
        "你是一个中文情感分析助手。判断用户句子的情感倾向，"
        "只能输出【正面】【负面】【中性】三者之一，并简要说明理由。"
        "输出格式固定为：\n"
        "情感：<正面/负面/中性>\n"
        "理由：<一句话理由>"
    )

    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
        temperature=0.3,      # 越低越稳定，分类任务建议 0~0.3
        max_tokens=200,
    )

    answer = resp.choices[0].message.content
    return answer


if __name__ == "__main__":
    test_texts = [
        "很幸运，可以成为别人幸福爱情的见证者,如果你可以看完下面的内容，我想你也会佩服这种不惧世俗眼光的爱情。刚刚下过雪的南京，真的很冷。但冷在爱情面前不值一提，17日晚，近八点，教室的前门被粗鲁的打开了，一个明媚的女生开门进来了，身后是给了她足够的底气的男朋友，正在自习的我们都没有说话，心里默默羡慕着这对恩爱的情侣，看着她们依偎相拥在一起，连喝水都有伴侣相喂，我真的觉得好幸福。羡慕他们一起刷着视频，遇到有趣的内容可以及时的给身边的那个她/他分享，他们一起讨论着，一起开怀大笑，在寒冷的冬夜里紧紧相拥。我始终觉得学生时代的爱情是青涩的懵懂的，直到今天我才看到了爱情的美好，看到了他们彼此的勇气，看到了这段不顾世俗的感受与眼光的爱情。我想我们是幸运的，被这样一对恩爱的情侣打扰是幸福的。很幸运可以在期末周备考时遇到这一对恩爱的情侣，你们的讨论声和笑声是我们前进的动力。",
    ]

    for t in test_texts:
        print("句子：", t)
        print(classify_sentiment(t))
        print("-" * 30)

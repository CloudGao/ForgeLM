"""Angle-specific generation and acceptance checks for independent conversations."""
import itertools
import json
import re
import unicodedata

from .parent_dialogue_quota import QUOTAS

ANGLES = {
    "knowledge": ("给初学者下定义", "在地图或图示上定位", "比较两个容易混淆的概念", "从现象解释机制", "区分整体和局部",
                  "用观察描述空间差异", "举出反例限定结论", "识别一个判断的前提", "比较两种观察尺度", "从局部推回整体",
                  "辨认分类的依据", "解释变化和不变的部分", "把两个事实串成因果或说明不能推因果", "为示意图选择合适标注",
                  "检验一个直觉", "修改不准确的标题", "选取有代表性的例子", "区分能推断和不能推断的事", "从两种表述中挑更准确的", "用一句话总结并补充限定"),
    "correction": ("纠正把相邻理解为相同", "纠正把部分说成全部", "追问一个词的具体含义", "纠正颠倒的关系",
                   "发现所举例子不能证明结论", "追问被遗漏的条件", "区分数量与类别", "请对方复述后一起修正"),
    "daily": ("旅行手册标注写乱了想重新排版", "读地理游记刚入迷就被催着关灯", "和朋友合做地理海报对配图有分歧", "做旅行手账想留住挑照片时的开心",
              "给家人挑明信片拿不定主意", "准备小组分享有些紧张", "和家人拼地形地图找不到下一块有点急", "周末逛地理摄影展想按自己的节奏停留"),
    "natural": ("从聊天中的好奇转向知识再回到约定", "从阅读中的知识转到选书", "从一次误会转到了解事实再和解", "从知识解释转到下一步生活安排"),
}
INSTRUCTION = """你是自然交流的中文小助手。一次生成40个互不依赖的对话。每个字段名规定本组独有的切入角度与可用子知识序号。
材料是事实依据。只用本组指定事实，用词忠于范围和数量。首句写明确、具体且不同的情境，每组换人物意图与问法。
knowledge围绕知识，correction包含真实追问澄清或纠错；daily始终围绕眼前的事情、感受和选择，知识只是帮用户做当下的事，结尾也回到生活；
natural顺着用户表达的兴趣自然换话题。避免连续几组使用相同开场、同义换词或复制整个问答。
首句从零开始提供完整背景，禁止用‘你刚才说’、‘所以’或‘刚才说到’开头。
opening是一问一答；随后每个grounded回合依次写用户、自拟回答前半、实际引用的事实片段、自拟回答后半，后三段会拼成一条完整的助手原话。
日常组第二轮字段不同：用户说出自己当下在做什么，并引用书、地图、明信片或自己草稿中的事实，助手只谈当下的选择、感受或实际帮助。首轮用户就要交代具体相关的物件或活动。不要借地理事实比喻人生，不把情绪转成课堂。
其他组事实片段作为独立语句，前面若有话必须先说完整并加标点。不要从地理术语引申材料没有的结论。每处事实要实际解释用户的问题，不提引用编号，不堆材料。
closing是本组后续的完整问答对；用依赖前文的问句把话聊下去。所有轮次独立成对，语言简洁。不要虚构经历或补造知识。
"""


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def shingles(text):
    return {text[i:i + 3] for i in range(len(text) - 2)}


def similarity(a, b):
    return len(a & b) / max(1, len(a | b))


def plan(children):
    if not children:
        raise ValueError("缺少子知识")
    result = {}
    grams = [shingles(normalized(c["statement"])) for c in children]
    for i, (kind, angle) in enumerate((k, a) for k, angles in ANGLES.items() for a in angles):
        main = (i * len(children) // sum(QUOTAS.values()) + i) % len(children)
        refs = [main]
        if kind in {"knowledge", "correction", "natural"} and i % 2 == 0 and len(children) > 1:
            other = max((j for j in range(len(children)) if j != main), key=lambda j: similarity(grams[main], grams[j]))
            if similarity(grams[main], grams[other]) >= 0.06:
                refs.append(other)
        key = f"{kind}_{angle}_" + "_".join(str(j + 1) for j in refs)
        slots = []
        for j in refs:
            statement = children[j]["statement"].strip().rstrip("。")
            clauses = [s for s in re.split("[；，：]", statement) if len(s) >= 8]
            slots.append((children[j]["id"], list(dict.fromkeys([statement, *clauses]))))
        result[key] = slots
    return result


def schema(slots):
    text = {"type": "string", "minLength": 1}
    pair = {"type": "array", "minItems": 2, "maxItems": 2, "items": text}
    properties = {}
    for key, sources in slots.items():
        fields = {"opening": pair}
        for n, (_, quotes) in enumerate(sources, 1):
            parts = {"user": text, "before": {"type": "string"}, "fact": {"type": "string", "enum": quotes},
                     "after": {"type": "string"}}
            if key.startswith("daily_"):
                parts = {"situation": text, "fact": {"type": "string", "enum": quotes},
                         "concern": text, "reply": text}
            fields[f"grounded{n}"] = {"type": "object", "properties": parts, "required": list(parts),
                                       "additionalProperties": False}
        fields["closing"] = {"type": "array", "minItems": 1, "maxItems": 9 - len(sources), "items": pair}
        properties[key] = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def audit(rows):
    openings, conversations, grams = [], [], []
    for row in rows:
        utterances = [normalized(m["content"]) for m in row["messages"]]
        openings.append(utterances[0])
        conversations.append(tuple(utterances))
        grams.append(shingles("".join(utterances)))
    near = [(a + 1, b + 1) for a, b in itertools.combinations(range(len(rows)), 2) if similarity(grams[a], grams[b]) >= 0.70]
    return {"duplicate_openings": len(rows) - len(set(openings)), "duplicate_dialogues": len(rows) - len(set(conversations)),
            "near_duplicate_pairs": near, "pair_count": len(rows) * (len(rows) - 1) // 2}


def parse(raw, item):
    groups = json.loads(raw)
    slots = item["angle_plan"]
    if set(groups) != set(slots) or len(groups) != 40:
        raise ValueError("40个角度未完整生成")
    rows = []
    for key, sources in slots.items():
        group = groups[key]
        turns = [group["opening"]]
        for n, (_, quotes) in enumerate(sources, 1):
            turn = group[f"grounded{n}"]
            if turn["fact"] not in quotes:
                raise ValueError("引用片段与对应子知识不一致")
            if key.startswith("daily_"):
                turns.append([turn["situation"] + "“" + turn["fact"] + "”" + turn["concern"], turn["reply"]])
            else:
                turns.append([turn["user"], turn["before"] + turn["fact"] + turn["after"]])
        turns.extend(group["closing"])
        if not 3 <= len(turns) <= 10 or any(len(pair) != 2 or not all(isinstance(s, str) and s.strip() for s in pair) for pair in turns):
            raise ValueError("对话轮次或消息不完整")
        rows.append({"parent_id": item["parent_id"], "subknowledge_ids": [s[0] for s in sources],
                     "messages": [{"role": role, "content": value} for pair in turns for role, value in zip(("user", "assistant"), pair)]})
    summary = audit(rows)
    if summary["duplicate_openings"] or summary["duplicate_dialogues"] or summary["near_duplicate_pairs"]:
        raise ValueError("对话重复校验失败: " + json.dumps(summary, ensure_ascii=False))
    return rows, summary

"""Free-form conversations with a separate, read-only fact attribution pass."""
import json

from .parent_dialogue_angles import ANGLES, audit

QUOTAS = {"knowledge": 20, "correction": 8, "everyday": 8}
KEYS = [f"{kind}_{angle}" for kind, angles in (
    ("knowledge", ANGLES["knowledge"]), ("correction", ANGLES["correction"]),
    ("everyday", ANGLES["daily"])) for angle in angles]

INSTRUCTION = """用自己的话一次创作36组独立中文对话。阅读下方母知识及全部子知识，材料只作事实依据。
每个键的文字是本组要探索的独特角度。20组知识、8组追问纠错、8组生活里的自然交流。每组3至10个完整来回，长短随话题变化。
每组自然用到1至5个能由材料支持的不同知识点。不要引用原句、背课文、抄定义或提资料编号。知识问题要围绕一个明确目的，不堆事实。
追问和纠错要接住本组前文。第一句是新的交谈，脱离其余组也能理解。不要写重复问题或仅换几个词。
生活组主要聊人在做的事、遇到的选择或感受。给双方说具体的话，不说教，不把生活比作地理，不硬转到知识课。
知识可以只是用户留意到的一个小细节，如拼图的两块原来连在一起。助手关注用户为什么开心、犹豫或生气，最后回到这件事。
日常生活组中，知识细节可只由用户在讲故事时提一次，助手别反复解释知识，后面多说身边的人、正在做的事、情绪和决定。比如收到家人寄的卡片，真正关心的是彼此，而非卡片上的知识。不要每组都让人发问或索要建议，允许分享、玩笑和停顿。避免客服腔、评判和替别人断言感受。
所有台词完整生成。每个字段是一组，每个来回是[用户原话,助手原话]。不写编号、来源、引文或分析。"""


def schema():
    pair = {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "string", "minLength": 1}}
    dialogue = {"type": "array", "minItems": 3, "maxItems": 10, "items": pair}
    return {"type": "object", "properties": dict.fromkeys(KEYS, dialogue),
            "required": KEYS, "additionalProperties": False}


def messages(raw, parent_id):
    values = json.loads(raw)
    if set(values) != set(KEYS):
        raise ValueError("缺少规定的36个角度")
    rows = []
    for key in KEYS:
        turns = values[key]
        if not isinstance(turns, list) or not 3 <= len(turns) <= 10 or any(
            not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(s, str) and s.strip() for s in pair)
            for pair in turns
        ):
            raise ValueError("无效对话轮次")
        rows.append({"parent_id": parent_id, "messages": [
            {"role": role, "content": line} for pair in turns for role, line in zip(("user", "assistant"), pair)]})
    summary = audit(rows)
    if summary["duplicate_openings"] or summary["duplicate_dialogues"] or summary["near_duplicate_pairs"]:
        raise ValueError(f"独立对话查重失败：{summary}")
    return rows, summary


async def attribute(rows, item, request):
    children = item["reference_children"]
    ids = {i: ch["id"] for i, ch in enumerate(children, 1)}
    sources = {i: ch["statement"] for i, ch in enumerate(children, 1)}
    verdict = {"type": "object", "properties": {
        "facts": {"type": "array", "items": {"type": "object", "properties": {
            "turn": {"type": "integer", "minimum": 1, "maximum": 10},
            "claim": {"type": "string", "minLength": 1},
            "source": {"enum": [0, *ids]}}, "required": ["turn", "claim", "source"], "additionalProperties": False}}},
        "required": ["facts"], "additionalProperties": False}
    prefix = ("你是独立的事实引用核对员。只读取对话成品，不能改写台词。从头到尾检查用户及助手实际断言或使用的地理事实，"
              "包括用户顺带提到的背景、纠错后的结论、后续补充。每个不同事实输出所处来回、简短具体的事实和最直接支持它的一个子知识序号。"
              "同一事实不必列多个近义来源，复合断言分别核对。禁止用仅主题相似的来源。普通生活经历、情绪、建议、问题本身及被纠正的误解不用标。"
              "材料没有支持的专业事实用0，无地理事实返回空数组，不得凑数。\n全部可用来源：" + json.dumps(sources, ensure_ascii=False))
    receipts = []
    for row in rows:
        index = len(receipts)
        for revision in range(3):
            turns = list(zip(row["messages"][::2], row["messages"][1::2]))
            numbered = {i: [u["content"], a["content"]] for i, (u, a) in enumerate(turns, 1)}
            verdict["properties"]["facts"]["items"]["properties"]["turn"] = {"enum": list(numbered)}
            prompt = prefix + "\n按以下真实轮号核对：" + json.dumps(numbered, ensure_ascii=False)
            _, (raw, _, truncated), _, _ = await request({"prompt": prompt, "qa_json_schema": verdict}, full_budget=True, validation_retry=1)
            if truncated:
                raise ValueError("引用核对输出不完整")
            facts = json.loads(raw)["facts"]
            for fact in facts:
                if fact["source"] != 0:
                    continue
                # A question or conversational remark is not an unsupported assertion.
                decision = {"enum": ["非事实发言", "无来源的事实断言", *[str(i) for i in ids]]}
                scrutiny = (prefix + "\n专项复核。若该条是用户问题中待判断而未被采纳的猜测、被纠正的误解、"
                            "生活情境或针对措辞的评论，选非事实发言。如果其实断言了来源已支持的知识，选最直接的序号；"
                            "仅在对话真正断言了材料不支持的专业知识时选无来源的事实断言。结合上下文判断。"
                            + "\n完整对话：" + json.dumps(numbered, ensure_ascii=False)
                            + "\n待核条目：" + json.dumps(fact, ensure_ascii=False))
                _, (choice, _, cut), _, _ = await request({"prompt": scrutiny, "qa_json_schema": decision},
                                                          full_budget=True, validation_retry=1)
                if cut:
                    raise ValueError("专项复核输出不完整")
                value = json.loads(choice)
                fact["source"] = None if value == "非事实发言" else 0 if value == "无来源的事实断言" else int(value)
            facts = [fact for fact in facts if fact["source"] is not None]
            refs = list(dict.fromkeys(f["source"] for f in facts))
            if 1 <= len(refs) <= 5 and all(i in ids for i in refs) and all(f["turn"] in numbered for f in facts):
                break
            if revision == 2:
                raise ValueError(f"第{index+1}组事实未通过来源核验: {facts}")
            # Revise unsupported speech only; the verifier sees the finished revision afresh.
            from .parent_dialogue_angles import normalized, shingles, similarity
            grounding = shingles(normalized("".join(m["content"] for m in row["messages"])))
            candidates = [i for i in refs if i in ids] + sorted(ids, key=lambda i: similarity(
                grounding, shingles(normalized(sources[i]))), reverse=True)
            selected = list(dict.fromkeys(candidates))[:5]
            repair = ("你是原对话编辑。保留人物、生活主线、独特开场和有依据的内容。删除或改正无依据事实，"
                      "如果现有聊天缺少知识，让人物在本来做的事情中自然提到一条相关事实。用自己的口语表达，"
                      "不要抄来源或为科普改换话题。限3到10个来回。角度：" + KEYS[index]
                      + "\n可用事实：" + json.dumps([sources[i] for i in selected], ensure_ascii=False)
                      + "\n原对话：" + json.dumps(numbered, ensure_ascii=False)
                      + "\n上一轮事实核对：" + json.dumps(facts, ensure_ascii=False))
            _, (fixed, _, cutoff), _, _ = await request({"prompt": repair, "qa_json_schema": schema()["properties"][KEYS[index]]}, full_budget=True)
            if cutoff:
                raise ValueError("单组修订不完整")
            row["messages"] = [{"role": role, "content": line} for pair in json.loads(fixed)
                               for role, line in zip(("user", "assistant"), pair)]
        row["subknowledge_ids"] = [ids[i] for i in refs]
        receipts.append(facts)
    return receipts

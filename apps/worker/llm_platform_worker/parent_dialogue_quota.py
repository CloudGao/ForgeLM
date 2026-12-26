"""Forty independent, source-linked dialogues from one parent-model request."""
import json

QUOTAS = {"knowledge": 20, "correction": 8, "daily": 8, "natural": 4}

INSTRUCTION = """阅读母知识和全部子知识，材料只作事实依据，一次生成40组独立中文对话。
knowledge恰好20组，主题涵盖不同的知识、比较、机制和边界；correction恰好8组，要有依赖前文的追问、澄清或纠错。
daily恰好8组，围绕旅行、作业、阅读、兴趣等生活经历或情绪，先回应感受，以一两句相关知识自然帮助对方，别上百科课。
natural恰好4组，随用户的兴趣在知识与日常之间自然转场。各组首问自带语境，不能承接其他组。
每组3至10个完整来回，长短有变化。每个来回用一对字符串依次写用户和助手原话。后续轮次接住前文，有新内容。
每组选择1至5条确实用到的子知识，sources填它们从1开始的序号。可以组合有真实联系的知识，不能只挂编号。
事实、数量与限定忠于材料，不虚构经历，信息不足要说明。不用客服腔，不逐条改写。语言简洁，多样化切入点。
只返回指定结构。"""


def schema(child_ids):
    upper = len(child_ids)
    turn = {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "string", "minLength": 1}}
    record = {"type": "object", "properties": {
        "sources": {"type": "array", "minItems": 1, "maxItems": min(5, upper),
                    "items": {"type": "integer", "enum": list(range(1, upper + 1))}},
        "turns": {"type": "array", "minItems": 3, "maxItems": 10, "items": turn}},
        "required": ["sources", "turns"], "additionalProperties": False}
    return {"type": "object", "properties": {
        k: {"type": "array", "minItems": n, "maxItems": n, "items": record} for k, n in QUOTAS.items()},
        "required": list(QUOTAS), "additionalProperties": False}


def parse(raw, item):
    groups = json.loads(raw)
    if set(groups) != set(QUOTAS):
        raise ValueError("缺少规定的对话类别")
    rows = []
    for kind, count in QUOTAS.items():
        records = groups[kind]
        if not isinstance(records, list) or len(records) != count:
            raise ValueError(f"{kind} 必须为 {count} 组")
        for record in records:
            turns, refs = record["turns"], record["sources"]
            if not isinstance(turns, list) or not 3 <= len(turns) <= 10:
                raise ValueError("每组需要3至10个来回")
            if not isinstance(refs, list) or not 1 <= len(refs) <= 5 or any(
                type(i) is not int or not 1 <= i <= len(item["child_ids"]) for i in refs
            ):
                raise ValueError("子知识序号或数量错误")
            messages = []
            for pair in turns:
                if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(s, str) and s.strip() for s in pair):
                    raise ValueError("每轮必须有完整的用户和助手发言")
                messages.extend({"role": role, "content": content} for role, content in zip(("user", "assistant"), pair))
            rows.append({"parent_id": item["parent_id"], "subknowledge_ids": [
                item["child_ids"][i - 1] for i in dict.fromkeys(refs)], "messages": messages})
    return rows

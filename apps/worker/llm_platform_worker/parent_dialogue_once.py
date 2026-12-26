"""One completion per parent, with fixed turn budgets and read-only receipts."""
import json
import re

from .parent_dialogue_review import KEYS as LEGACY_KEYS, QUOTAS
from .parent_dialogue_angles import audit

LENGTHS = (5, 6, 7, 5, 6, 5, 6, 7, 5, 6, 5, 7, 6, 5, 6, 5, 7, 6, 5, 6,
           6, 7, 8, 6, 7, 9, 8, 10, 5, 6, 5, 7, 5, 6, 5, 7)

KEYS = tuple(f"{kind}_{n:02d}" for kind, count in QUOTAS.items() for n in range(1, count + 1))
FULL_PLAN = dict(zip(KEYS, LENGTHS, strict=True))
HALF_PLAN = {KEYS[i-1]: LENGTHS[i-1] for i in (1, 2, 4, 6, 8, 11, 12, 13, 15, 20, 21, 22, 23, 28, 29, 30, 33, 36)}

LINE_PATTERN = r'^[^\s"\\]{1,160}$'
# XGrammar fails to compile a single {1,160} interval. Use 1..10 plus 0..15 tens.
_CHAR = r'[^\s"\\\[\]{}]'
DECODE_PATTERN = "^" + _CHAR + "{1,10}(" + _CHAR + "{10}){0,15}$"


DIALOGUE_ONLY = """一次创作{total}组互相独立的自然中文对话。每组turns中的每个数组依次放用户原话和助手回答。
{knowledge}组知识对话、{correction}组追问纠错、{everyday}组生活自然聊天。按指定轮数展开。根据本次材料自行构思不同的问题、目的和生活情境；组号只用来计数。首句交代具体背景，后面的追问接住前文。
每组围绕材料中1至5个相关子知识，用自己的话讨论。专门事实以材料为依据，保留数量范围；遇到证据不足就指出还缺什么。
生活聊天围绕眼前的人和事，让一个相关细节自然出现就好。后续聊顾虑、选择、行动和反馈，最后回应最初的生活需求。
先判断用户究竟问的是数量、方向、范围、身份还是原因。材料只说明方向，就不能用它解释数量；局部例子不能证明全域比例；比较世界排名得有比较对象。先纠正问题里明显的类别错误，再回答。保留“主体”“众多”“附近”等限定。
同一组围绕一个具体目的逐步深入。说“你刚说过”前确认同组已有这句话。对方没说过的场景细节用询问或条件句；生活组让对方实际作出一个选择。少用总结、称赞和轮番考试，直接说人会说的话。只写台词。"""


def prepare(children, schedule=None):
    schedule = FULL_PLAN if schedule is None else schedule
    line = {"$ref": "#/$defs/line"}
    pair = {"type": "array", "minItems": 2, "maxItems": 2, "items": line}
    properties = {}
    for key, n in schedule.items():
        fields = {"turns": {"type": "array", "minItems": n, "maxItems": n, "items": pair}}
        properties[key] = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False,
            "$defs": {"line": {"type": "string", "pattern": DECODE_PATTERN}}}


def inspect(raw, item):
    groups = json.loads(raw)
    schedule = HALF_PLAN if item.get("single_pass_group_count") == 18 else FULL_PLAN
    if set(groups) != set(schedule):
        schedule = {legacy: schedule[key] for legacy, key in zip(LEGACY_KEYS, KEYS, strict=True) if key in schedule}
    if set(groups) != set(schedule):
        raise ValueError("组别与冻结计划不匹配")
    return inspect_groups(groups, schedule, item)


def recover_groups(raw, item):
    """Keep only closed, validated groups from the current ordered schema."""
    schedule = HALF_PLAN if item.get("single_pass_group_count") == 18 else FULL_PLAN
    decoder = json.JSONDecoder()
    result = {}
    pos = raw.find("{") + 1
    for key, n in schedule.items():
        match = re.compile(r'\s*"' + key + r'"\s*:\s*').match(raw, pos)
        if not match:
            break
        try:
            group, pos = decoder.raw_decode(raw, match.end())
        except json.JSONDecodeError:
            break
        try:
            rows, summary = inspect_groups({key: group}, {key: n}, item)
            if not summary["last_parent_format_flags"]:
                result[key] = rows[0]
        except (ValueError, KeyError, TypeError, AttributeError):
            pass
        separator = re.compile(r'\s*,').match(raw, pos)
        if not separator:
            break
        pos = separator.end()
    return result


def inspect_groups(groups, schedule, item):
    rows, receipts, flags = [], [], {}
    for i, (key, n) in enumerate(schedule.items(), 1):
        group = groups[key]
        turns, facts = group["turns"], group.get("facts", [])
        if facts and "uses" in facts[0]:
            facts = [dict(use, source=entry["source"]) for entry in facts for use in entry["uses"]]
        refs = list(dict.fromkeys(f["source"] for f in facts))
        if (len(turns) != n or any(not 1 <= f["turn"] <= n for f in facts)
                or not all(1 <= ref <= len(item["child_ids"]) for ref in refs)):
            raise ValueError(f"第{i}组结构或来源有误")
        messages = [{"role": role, "content": value} for pair in turns for role, value in zip(("user", "assistant"), pair, strict=True)]
        if any(not re.fullmatch(LINE_PATTERN, value) or value in {"用户", "助手"}
               for pair in turns for value in pair):
            raise ValueError(f"第{i}组包含空白、过长台词或角色标签")
        if ("facts" in group and not 1 <= len(refs) <= 5) or any(re.search(r"(?:知识点|知识|子知识|来源编号)\s*[:：]", m["content"]) for m in messages):
            flags[str(i)] = "引用数量或台词中的标注"
        row = {"parent_id": item["parent_id"], "messages": messages}
        if "facts" in group:
            row["subknowledge_ids"] = [item["child_ids"][j-1] for j in refs]
        rows.append(row)
        receipts.append(facts)
    return rows, {"last_parent_fact_review": receipts, "last_parent_duplicate_audit": audit(rows),
                  "last_parent_format_flags": flags}

# -*- coding: utf-8 -*-
"""Text2Cypher 引擎：Schema 感知的 Prompt 构造、生成、只读校验、执行与证据返回。

被 backend/main.py 与 cli_chat.py 共用。
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import TuGraph, LLM  # noqa: E402

SYSTEM = "你是 TuGraph 图数据库的 Cypher 专家。只输出一条 Cypher 语句，不要解释，不要 Markdown 代码块。"

SCHEMA_TEXT = """图数据库 Schema（TuGraph / openCypher）：

顶点标签：
- Disease(id, name, description, degree)
- Symptom(id, name, description, degree)
- Drug(id, name, description, degree)
- Department(id, name, description, degree)
- Examination(id, name, description, degree)

边类型与方向（全部从 Disease 出发）：
- (Disease)-[:HAS_SYMPTOM]->(Symptom)          疾病的症状
- (Disease)-[:USES_DRUG]->(Drug)               疾病使用的药品
- (Disease)-[:RECOMMENDS_EXAM]->(Examination)   疾病建议的检查
- (Disease)-[:BELONGS_TO]->(Department)         疾病所属科室

边的属性：evidence(证据原文), qa_id(来源问答编号), confidence(置信度), support(支持数)

规则：
1. 疾病名用 name 精确匹配：MATCH (d:Disease {name:'糖尿病'})
2. 关系方向只能是 Disease -> 其他
3. 只允许只读查询（MATCH/WHERE/RETURN/WITH/ORDER BY/LIMIT/COUNT/AVG）
4. 禁止 CREATE/MERGE/SET/DELETE/REMOVE/DROP/CALL
5. 尽量同时返回证据：RETURN x.name AS name, r.evidence AS evidence
"""

PROMPT = """根据下面的图数据库 Schema，把用户的自然语言问题翻译成一条 Cypher 查询。

{schema}

只返回 Cypher 语句本身。

问题：{question}
"""

FORBIDDEN = re.compile(r"\b(CREATE|MERGE|SET|DELETE|REMOVE|DROP|CALL|LOAD|FOREACH)\b", re.I)


def sanitize(cypher):
    if not cypher:
        return ""
    s = cypher.strip()
    s = re.sub(r"^```(?:cypher)?", "", s).strip()
    s = re.sub(r"```$", "", s).strip()
    s = re.sub(r"^(Cypher|查询语句|语句)[:：]\s*", "", s, flags=re.I)
    if ";" in s:
        s = s.split(";")[0].strip()
    return s


def is_readonly(cypher):
    return bool(cypher) and not FORBIDDEN.search(cypher)


class Text2Cypher:
    def __init__(self, cli=None, llm=None):
        self.cli = cli or TuGraph()
        self.llm = llm or LLM()
        self._logged_in = False

    def _ensure(self):
        if not self._logged_in:
            self.cli.login()
            self._logged_in = True

    def generate(self, question, with_schema=True, retry=True):
        prompt = PROMPT.format(schema=SCHEMA_TEXT if with_schema else "(未提供)", question=question)
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt}]
        raw = self.llm.chat(msgs, temperature=0, max_tokens=400)
        cy = sanitize(raw)
        if not is_readonly(cy) and retry:
            msgs.append({"role": "assistant", "content": raw})
            msgs.append({"role": "user", "content": "只允许只读查询，请重新给出一条只读 Cypher。"})
            cy = sanitize(self.llm.chat(msgs, temperature=0, max_tokens=400))
        return cy

    def execute(self, cypher):
        self._ensure()
        if not is_readonly(cypher):
            return {"ok": False, "error": "拒绝执行：只读校验未通过"}
        r = self.cli.cypher(cypher)
        if "error" in r:
            return {"ok": False, "error": str(r["error"])[:400]}
        header = [h["name"] for h in r.get("header", [])]
        rows = [dict(zip(header, row)) for row in r.get("result", [])]
        return {"ok": True, "columns": header, "rows": rows, "count": len(rows)}

    def ask(self, question, with_schema=True):
        cy = self.generate(question, with_schema=with_schema)
        res = self.execute(cy)
        return {"question": question, "cypher": cy, "result": res}


def evidence_query(disease, rel="HAS_SYMPTOM"):
    """固定模板查询（PPT 演示用的 /api/disease/symptoms）。"""
    label = {"HAS_SYMPTOM": "Symptom", "USES_DRUG": "Drug",
             "RECOMMENDS_EXAM": "Examination", "BELONGS_TO": "Department"}[rel]
    return ("MATCH (d:Disease {name:'%s'})-[r:%s]->(x:%s) "
            "RETURN x.name AS name, r.evidence AS evidence, r.qa_id AS source, r.confidence AS confidence"
            % (disease, rel, label))

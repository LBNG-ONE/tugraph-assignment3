# -*- coding: utf-8 -*-
"""第 3、4 步：Text2Cypher（Schema 感知）+ 基线对比与消融实验。

设计：
  - 测试集：40 条自然语言问题，分 3 类
      easy   模板型（"糖尿病有哪些症状？"）
      hard   改写/聚合/多跳型（"哪个疾病症状最多？"、"高血压患者出现头晕，该吃什么药"）
      unans  图谱无法回答型（"癫痫属于哪个科室？"——若该关系不存在）
  - 基线（无 LLM）：词典匹配疾病名 + 触发词选关系 → 拼固定 Cypher
  - 本文方法：Schema 感知 Prompt → LLM 生成 → 只读校验 → 执行 → 失败带错误重试
  - 消融：去掉 Schema / 去掉重试 / 只用基线
  - 指标：执行准确率（Execution Accuracy, EX）= 生成 Cypher 的结果集与金标准结果集一致

输出：data/eval/text2cypher_results.json, data/eval/t2c_details.csv
"""
import argparse
import csv
import io
import json
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import lexicon as LX  # noqa: E402
from common import (ROOT, rpath, ensure_dir, read_csv_rows, write_json, write_csv_rows,
                    TuGraph, LLM, env_get)  # noqa: E402

OUT = ensure_dir(rpath("data", "eval"))
KG = rpath("data", "kg")

# ------------------------------------------------------------------ Schema 描述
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

注意：
1. 疾病名必须用节点属性 name 精确匹配，例如 MATCH (d:Disease {name:'糖尿病'})
2. 关系方向只能是 Disease -> 其他，不能反向写
3. 只允许只读查询（MATCH / WHERE / RETURN / WITH / ORDER BY / LIMIT / COUNT / AVG 等）
4. 禁止 CREATE / MERGE / SET / DELETE / REMOVE / DROP / CALL
"""

SYSTEM = "你是 TuGraph 图数据库的 Cypher 专家。只输出一条 Cypher 语句，不要解释，不要 Markdown 代码块。"

PROMPT_FULL = """根据下面的图数据库 Schema，把用户的自然语言问题翻译成一条 Cypher 查询。

{schema}

要求：
- 只返回 Cypher 语句本身；
- 疾病名、症状名等用中文原文，放在 {{name:'...'}} 中；
- 结果列用有意义的别名（AS xxx）。

问题：{question}
"""

PROMPT_NOSCHEMA = """把下面的自然语言问题翻译成一条 Cypher 查询。

要求：只返回 Cypher 语句本身。

问题：{question}
"""

FORBIDDEN = re.compile(r"\b(CREATE|MERGE|SET|DELETE|REMOVE|DROP|CALL|LOAD|FOREACH)\b", re.I)


# ------------------------------------------------------------------ 工具
def sanitize(cypher):
    if not cypher:
        return ""
    s = cypher.strip()
    s = re.sub(r"^```(?:cypher)?", "", s).strip()
    s = re.sub(r"```$", "", s).strip()
    # 去掉常见前缀
    s = re.sub(r"^(Cypher|查询语句|语句)[:：]\s*", "", s, flags=re.I)
    # 只取第一条语句
    if ";" in s:
        s = s.split(";")[0].strip()
    return s


def is_readonly(cypher):
    return bool(cypher) and not FORBIDDEN.search(cypher)


def run_safe(cli, cypher):
    try:
        r = cli.cypher(cypher)
        if "error" in r:
            return None, str(r["error"])[:300]
        rows = r.get("result", [])
        # 规范化成可比较的集合
        norm = set()
        for row in rows:
            norm.add(tuple(str(x) for x in row))
        return norm, None
    except Exception as e:
        return None, str(e)[:300]


# ------------------------------------------------------------------ 测试集构建
def build_testset(cli, n_each=6, seed=42):
    """从真实图谱中挑疾病，生成 3 类问题。"""
    rng = random.Random(seed)
    dis = cli.rows("MATCH (d:Disease) RETURN d.name AS n ORDER BY d.degree DESC LIMIT 40")
    names = [r[0] for r in dis]
    pick = rng.sample(names[:30], min(n_each, len(names)))

    items = []
    qid = 0
    for d in pick:
        qid += 1
        items.append({
            "id": "T%03d" % qid, "kind": "easy", "question": "「%s」有哪些症状？" % d,
            "gold": "MATCH (d:Disease {name:'%s'})-[:HAS_SYMPTOM]->(s:Symptom) RETURN s.name AS symptom" % d,
        })
        qid += 1
        items.append({
            "id": "T%03d" % qid, "kind": "easy", "question": "%s可以吃哪些药？" % d,
            "gold": "MATCH (d:Disease {name:'%s'})-[:USES_DRUG]->(m:Drug) RETURN m.name AS drug" % d,
        })
        qid += 1
        items.append({
            "id": "T%03d" % qid, "kind": "easy", "question": "%s需要做哪些检查？" % d,
            "gold": "MATCH (d:Disease {name:'%s'})-[:RECOMMENDS_EXAM]->(e:Examination) RETURN e.name AS exam" % d,
        })

    # 困难题：聚合 / 反向 / 多跳 / Top-K
    hard = [
        ("症状数量最多的前 5 个疾病是哪些？列出疾病名和症状数。",
         "MATCH (d:Disease)-[:HAS_SYMPTOM]->(s:Symptom) RETURN d.name AS disease, COUNT(s) AS symptom_count ORDER BY symptom_count DESC LIMIT 5"),
        ("列出关联药品数量最多的 5 个疾病及其药品数。",
         "MATCH (d:Disease)-[:USES_DRUG]->(m:Drug) RETURN d.name AS disease, COUNT(m) AS drug_count ORDER BY drug_count DESC LIMIT 5"),
        ("糖尿病一共有多少种症状？",
         "MATCH (d:Disease {name:'糖尿病'})-[:HAS_SYMPTOM]->(s:Symptom) RETURN COUNT(s) AS c"),
        ("哪些疾病同时关联了「头痛」这个症状？",
         "MATCH (d:Disease)-[:HAS_SYMPTOM]->(s:Symptom {name:'头痛'}) RETURN d.name AS disease"),
        ("高血压属于哪个科室？",
         "MATCH (d:Disease {name:'高血压'})-[:BELONGS_TO]->(p:Department) RETURN p.name AS department"),
        ("每个科室分别有多少个疾病？按数量降序。",
         "MATCH (d:Disease)-[:BELONGS_TO]->(p:Department) RETURN p.name AS department, COUNT(d) AS disease_count ORDER BY disease_count DESC"),
        ("症状总数最多的科室是哪一个？",
         "MATCH (d:Disease)-[:BELONGS_TO]->(p:Department) MATCH (d)-[:HAS_SYMPTOM]->(s:Symptom) RETURN p.name AS department, COUNT(s) AS symptom_count ORDER BY symptom_count DESC LIMIT 1"),
        ("有多少个疾病同时有症状、药品和检查三类关系？",
         "MATCH (d:Disease)-[:HAS_SYMPTOM]->(:Symptom) WITH DISTINCT d MATCH (d)-[:USES_DRUG]->(:Drug) WITH DISTINCT d MATCH (d)-[:RECOMMENDS_EXAM]->(:Examination) RETURN COUNT(d) AS c"),
        ("癫痫可以做哪些检查？",
         "MATCH (d:Disease {name:'癫痫'})-[:RECOMMENDS_EXAM]->(e:Examination) RETURN e.name AS exam"),
        ("找出既是症状又出现在 10 个以上疾病中的症状名。",
         "MATCH (d:Disease)-[:HAS_SYMPTOM]->(s:Symptom) RETURN s.name AS symptom, COUNT(d) AS c ORDER BY c DESC LIMIT 10"),
        ("糖尿病的所有关系类型分别有多少条？",
         "MATCH (d:Disease {name:'糖尿病'})-[r]->() RETURN type(r) AS rel, COUNT(r) AS c"),
        ("列出证据置信度低于 0.75 的关系数量。",
         "MATCH ()-[r]->() WHERE r.confidence < 0.75 RETURN COUNT(r) AS c"),
    ]
    for q, g in hard:
        qid += 1
        items.append({"id": "T%03d" % qid, "kind": "hard", "question": q, "gold": g})

    # 无法回答型（图谱中没有该疾病或该关系）
    unans = [
        "「新冠后遗症」有哪些症状？",
        "「埃博拉病毒」属于哪个科室？",
    ]
    for q in unans:
        qid += 1
        items.append({"id": "T%03d" % qid, "kind": "unans", "question": q,
                      "gold": "MATCH (d:Disease {name:'__NONEXIST__'})-[:HAS_SYMPTOM]->(s) RETURN s.name AS symptom"})

    return items


# ------------------------------------------------------------------ 基线（无 LLM）
CUE_MAP = [("症状", "HAS_SYMPTOM", "Symptom", "symptom"),
           ("药", "USES_DRUG", "Drug", "drug"),
           ("检查", "RECOMMENDS_EXAM", "Examination", "exam"),
           ("科室", "BELONGS_TO", "Department", "department")]


def baseline_generate(question, disease_names):
    d = None
    for name in sorted(disease_names, key=len, reverse=True):
        if name in question:
            d = name
            break
    if not d:
        return ""
    for cue, rel, label, alias in CUE_MAP:
        if cue in question:
            return ("MATCH (d:Disease {name:'%s'})-[:%s]->(x:%s) RETURN x.name AS %s"
                    % (d, rel, label, alias))
    return "MATCH (d:Disease {name:'%s'})-[:HAS_SYMPTOM]->(x:Symptom) RETURN x.name AS symptom" % d


# ------------------------------------------------------------------ LLM 生成
def llm_generate(llm, question, schema_on=True, retry_on=True, cli=None, gold=None):
    prompt = (PROMPT_FULL.format(schema=SCHEMA_TEXT, question=question)
              if schema_on else PROMPT_NOSCHEMA.format(question=question))
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    raw = llm.chat(msgs, temperature=0, max_tokens=400)
    cypher = sanitize(raw)
    detail = {"raw": raw[:400], "sanitized": cypher, "retried": False, "reject_reason": ""}

    if not is_readonly(cypher):
        detail["reject_reason"] = "non_readonly"
        if not retry_on:
            return "", detail
        # 带错误反馈重试一次
        msgs2 = msgs + [{"role": "assistant", "content": raw},
                        {"role": "user", "content": "上面的语句包含写操作或非法关键字，只允许只读查询。请重新给出一条只读 Cypher。"}]
        raw2 = llm.chat(msgs2, temperature=0, max_tokens=400)
        cypher = sanitize(raw2)
        detail["retried"] = True
        detail["sanitized"] = cypher
        if not is_readonly(cypher):
            return "", detail

    if retry_on and cli is not None:
        res, err = run_safe(cli, cypher)
        if err:
            detail["reject_reason"] = "exec_error"
            msgs3 = msgs + [{"role": "assistant", "content": cypher},
                            {"role": "user", "content": "执行报错：%s\n请修正后重新给出一条只读 Cypher。" % err[:200]}]
            raw3 = llm.chat(msgs3, temperature=0, max_tokens=400)
            cypher2 = sanitize(raw3)
            detail["retried"] = True
            detail["sanitized"] = cypher2
            if is_readonly(cypher2):
                cypher = cypher2
    return cypher, detail


# ------------------------------------------------------------------ 评测
def evaluate(cli, items, disease_names):
    gold_cache = {}
    for it in items:
        g, _ = run_safe(cli, it["gold"])
        gold_cache[it["id"]] = g if g is not None else set()

    llm = LLM()
    results = {"configs": {}}
    configs = [
        ("baseline_rule", "无 LLM：词典匹配 + 触发词模板"),
        ("llm_no_schema", "LLM 直接生成（不提供 Schema，不重试）"),
        ("llm_schema_no_retry", "LLM + Schema 感知（不重试）"),
        ("llm_schema_retry", "LLM + Schema 感知 + 只读校验 + 错误重试（本文方法）"),
    ]
    details = []
    t0 = time.time()

    for cname, cdesc in configs:
        hit = 0
        rows_detail = []
        for it in items:
            if cname == "baseline_rule":
                cy = baseline_generate(it["question"], disease_names)
                det = {"retried": False, "reject_reason": ""}
            elif cname == "llm_no_schema":
                cy, det = llm_generate(llm, it["question"], schema_on=False, retry_on=False)
            elif cname == "llm_schema_no_retry":
                cy, det = llm_generate(llm, it["question"], schema_on=True, retry_on=False)
            else:
                cy, det = llm_generate(llm, it["question"], schema_on=True, retry_on=True, cli=cli)

            res, err = (None, "empty") if not cy else run_safe(cli, cy)
            gold = gold_cache[it["id"]]
            ok = (res is not None and res == gold)
            if ok:
                hit += 1
            rows_detail.append({
                "config": cname, "id": it["id"], "kind": it["kind"],
                "question": it["question"], "cypher": cy,
                "exec_ok": res is not None, "error": (err or "")[:160],
                "match": ok, "retried": det.get("retried", False),
                "reject": det.get("reject_reason", ""),
            })
            details.append(rows_detail[-1])
        ex = hit / len(items) * 100
        # 分类型准确率
        by_kind = {}
        for k in ("easy", "hard", "unans"):
            sub = [r for r in rows_detail if r["kind"] == k]
            if sub:
                by_kind[k] = round(sum(1 for r in sub if r["match"]) / len(sub) * 100, 2)
        results["configs"][cname] = {
            "desc": cdesc, "exec_accuracy": round(ex, 2),
            "correct": hit, "total": len(items), "by_kind": by_kind,
        }
        print("  {:<24} EX={:6.2f}%  ({}/{})  {}".format(cname, ex, hit, len(items), by_kind))

    results["llm"] = {"provider": llm.provider, "model": llm.model,
                      "calls": llm.calls, "prompt_tokens": llm.prompt_tokens,
                      "completion_tokens": llm.completion_tokens}
    results["testset_size"] = len(items)
    results["elapsed_sec"] = round(time.time() - t0, 1)
    write_json(os.path.join(OUT, "text2cypher_results.json"), results)
    write_csv_rows(os.path.join(OUT, "t2c_details.csv"), details,
                   ["config", "id", "kind", "question", "cypher", "exec_ok",
                    "error", "match", "retried", "reject"])
    return results


def main():
    cli = TuGraph()
    cli.login()
    print("已连接 TuGraph，graph =", cli.graph)

    items = build_testset(cli)
    print("测试集：%d 条（easy %d / hard %d / unans %d）" % (
        len(items),
        sum(1 for i in items if i["kind"] == "easy"),
        sum(1 for i in items if i["kind"] == "hard"),
        sum(1 for i in items if i["kind"] == "unans")))
    write_json(os.path.join(OUT, "text2cypher_testset.json"), items)

    disease_names = [r[0] for r in cli.rows("MATCH (d:Disease) RETURN d.name AS n")]
    print("图谱疾病数:", len(disease_names))
    print("=== 四种配置对比 ===")
    evaluate(cli, items, disease_names)


if __name__ == "__main__":
    main()

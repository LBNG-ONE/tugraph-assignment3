# -*- coding: utf-8 -*-
"""第 2 步之 5：知识融合、图谱构建与质量评分。

融合与清洗规则：
  1. 同义归一（lexicon.SYNONYMS + 别名表）
  2. 泛化词过滤：感染/炎症/肿瘤/综合征 等过于笼统的词不作为图谱节点
     （它们是有效的实体提及，但不适合作为知识图谱的疾病节点）
  3. BELONGS_TO 去噪：同一疾病按科室支持度排序，只保留 top-K 科室
  4. 关系去重 + 证据合并（保留首个 qa_id 与原文证据）

质量评分（对齐课程 PPT 的多维度思路）：
  Q = 0.15*S + 0.15*C + 0.20*N + 0.25*R + 0.15*T + 0.10*V
  S 结构完整  C 证据覆盖  N 规范一致  R 关系有效  T 溯源可追  V 覆盖度

输出：
  data/kg/nodes.csv     (label, id, name, description)
  data/kg/edges.csv     (head_label, head_id, relation, tail_label, tail_id,
                         evidence, qa_id, confidence, support)
  data/kg/kg_quality.json
"""
import csv
import io
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lexicon as LX  # noqa: E402
from common import rpath, ensure_dir, read_csv_rows, write_csv_rows, write_json  # noqa: E402

KG = rpath("data", "kg")
OUT = ensure_dir(KG)

# 过于笼统、不适合作为疾病节点的词
GENERIC = {
    "感染", "炎症", "肿瘤", "癌症", "恶性肿瘤", "良性肿瘤", "综合征", "结节", "息肉",
    "结石", "囊肿", "肿块", "疼痛", "溃疡", "出血", "发热", "不适",
}

# 别名归一（图谱层面）
ALIAS = {
    "乙型肝炎": "乙肝",
    "慢性乙型肝炎": "乙肝",
    "甲亢": "甲状腺功能亢进",
    "甲减": "甲状腺功能减退",
    "心梗": "心肌梗死",
    "心衰": "心力衰竭",
    "脑梗死": "脑梗",
    "高脂血症": "高血脂",
    "测量血压": "血压测定",
    "测血压": "血压测定",
    "量血压": "血压测定",
    "B超": "超声",
    "彩超": "超声",
    "核磁共振": "磁共振",
    "MRI": "磁共振",
    "头颅MR": "头颅磁共振",
    "优甲乐": "左甲状腺素",
    "发烧": "发热",
    "低烧": "发热",
    "高烧": "发热",
}

PREFIX = {"Disease": "D", "Symptom": "S", "Drug": "M", "Department": "DP", "Examination": "E"}

DESC_BY_TYPE = {
    "Disease": "疾病实体，由医疗问答语料抽取并规范化",
    "Symptom": "症状实体，由医疗问答语料抽取并规范化",
    "Drug": "药品/中药材实体，由医疗问答语料抽取并规范化",
    "Department": "科室实体，由语料科室标签规范化得到",
    "Examination": "检查/检验项目实体，由医疗问答语料抽取并规范化",
}


def norm(name):
    return ALIAS.get(name, LX.canonical(name))


def main():
    rel_rows = read_csv_rows(os.path.join(KG, "relations_rule.csv"))
    ent_rows = read_csv_rows(os.path.join(KG, "entities_longest.csv"))
    print("读取：关系 {:,} 条，实体提及 {:,} 条".format(len(rel_rows), len(ent_rows)))

    # ---------- 1. 关系规范化 + 泛化词过滤 ----------
    kept, dropped_generic = [], 0
    for r in rel_rows:
        h = norm(r["head"])
        t = norm(r["tail"])
        if h in GENERIC:
            dropped_generic += 1
            continue
        if not h or not t:
            continue
        kept.append({
            "head": h, "head_type": r["head_type"],
            "relation": r["relation"],
            "tail": t, "tail_type": r["tail_type"],
            "qa_id": r["qa_id"], "evidence": r["evidence"],
            "confidence": float(r["confidence"]),
        })
    print("  过滤泛化词后关系: {:,}（丢弃 {:,}）".format(len(kept), dropped_generic))

    # ---------- 2. BELONGS_TO 去噪：每疾病保留 top-K 科室 ----------
    dept_support = defaultdict(Counter)
    for r in kept:
        if r["relation"] == "BELONGS_TO":
            dept_support[r["head"]][r["tail"]] += 1
    TOPK_DEPT = 3
    allowed_dept = {h: set(c.most_common(TOPK_DEPT)) for h, c in dept_support.items()}
    # 用 Counter 的 key 集合判定
    allowed_names = {h: {k for k, _ in v} for h, v in allowed_dept.items()}

    merged = {}
    dropped_dept = 0
    for r in kept:
        if r["relation"] == "BELONGS_TO" and r["tail"] not in allowed_names.get(r["head"], set()):
            dropped_dept += 1
            continue
        key = (r["head"], r["relation"], r["tail"])
        if key in merged:
            m = merged[key]
            m["support"] += 1
            m["confidence"] = max(m["confidence"], r["confidence"])
            qids = set(m["qa_id"].split("|"))
            qids.add(r["qa_id"])
            m["qa_id"] = "|".join(sorted(qids)[:5])
        else:
            merged[key] = dict(r, support=1)
    edges = sorted(merged.values(), key=lambda x: (x["head"], x["relation"], x["tail"]))
    print("  BELONGS_TO 去噪丢弃: {:,}".format(dropped_dept))
    print("  去重后关系: {:,}".format(len(edges)))

    # ---------- 3. 节点集合 ----------
    nodes = {}
    for e in edges:
        for side, typ in (("head", e["head_type"]), ("tail", e["tail_type"])):
            name = e[side]
            label = "Department" if typ == "Department" else typ
            key = (label, name)
            if key not in nodes:
                nodes[key] = {
                    "label": label,
                    "id": "%s_%s" % (PREFIX[label], name),
                    "name": name,
                    "description": DESC_BY_TYPE.get(label, ""),
                    "degree": 0,
                }
            nodes[key]["degree"] += 1
    node_list = sorted(nodes.values(), key=lambda x: (x["label"], x["name"]))
    print("  节点总数: {:,}".format(len(node_list)))
    by_label = Counter(n["label"] for n in node_list)
    print("  节点分布:", dict(by_label))

    write_csv_rows(os.path.join(OUT, "nodes.csv"), node_list,
                   ["label", "id", "name", "description", "degree"])
    write_csv_rows(os.path.join(OUT, "edges.csv"), edges,
                   ["head", "head_type", "relation", "tail", "tail_type",
                    "qa_id", "evidence", "confidence", "support"])

    # ---------- 4. 质量评分 ----------
    rel_cnt = Counter(e["relation"] for e in edges)
    n_edges = len(edges)
    with_evidence = sum(1 for e in edges if e["evidence"].strip())
    with_qid = sum(1 for e in edges if e["qa_id"].strip())
    # 结构完整：每个关系两端节点都存在于节点表
    ids = {(n["label"], n["name"]) for n in node_list}
    structural = sum(1 for e in edges
                     if (e["head_type"], e["head"]) in ids and (e["tail_type"], e["tail"]) in ids)
    # 规范一致：head 名称已规范化（不含未归一别名）
    raw_alias = {k for k in ALIAS}
    normalized = sum(1 for e in edges if e["head"] not in raw_alias)
    avg_conf = sum(e["confidence"] for e in edges) / max(1, n_edges)
    # 覆盖度：至少有一条关系的疾病占语料中出现过的疾病的比例
    corpus_diseases = {norm(r["canonical"]) for r in ent_rows if r["etype"] == "Disease"} - GENERIC
    graph_diseases = {e["head"] for e in edges}
    coverage = len(graph_diseases & corpus_diseases) / max(1, len(corpus_diseases))

    S = structural / max(1, n_edges)
    C = with_evidence / max(1, n_edges)
    N = normalized / max(1, n_edges)
    R = avg_conf
    T = with_qid / max(1, n_edges)
    V = coverage
    Q = 0.15 * S + 0.15 * C + 0.20 * N + 0.25 * R + 0.15 * T + 0.10 * V

    quality = {
        "edges": n_edges,
        "nodes": len(node_list),
        "nodes_by_label": dict(by_label),
        "relations_by_type": dict(rel_cnt),
        "dims": {
            "S_structural": round(S, 4),
            "C_evidence": round(C, 4),
            "N_normalized": round(N, 4),
            "R_relation_valid": round(R, 4),
            "T_traceable": round(T, 4),
            "V_coverage": round(V, 4),
        },
        "weights": {"S": 0.15, "C": 0.15, "N": 0.20, "R": 0.25, "T": 0.15, "V": 0.10},
        "Q_score": round(Q, 4),
        "corpus_diseases": len(corpus_diseases),
        "graph_diseases": len(graph_diseases),
    }
    write_json(os.path.join(OUT, "kg_quality.json"), quality)

    print("=== 图谱质量评分 ===")
    for k, v in quality["dims"].items():
        print("  {:<20} {:.4f}".format(k, v))
    print("  {:<20} {:.4f}".format("Q_score", Q))
    print("  关系类型:", dict(rel_cnt))


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""第 2 步之 2：基于规则的实体识别（NER）与关系抽取（RE）。

两种 NER 策略，用于复现课程 PPT 的对照实验：
  - raw     : 原始词典逐词扫描（短词优先、不做重叠消解）—— 基线
  - longest : 最长匹配优先 + 重叠区间消解 —— 改进版

RE 采用"句式模式 + 距离窗口"，并保留原文句子作为证据（evidence）。
输出：
  data/kg/entities_{variant}.csv
  data/kg/relations_rule.csv
  data/kg/extract_stats.json
"""
import csv
import io
import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lexicon as LX  # noqa: E402
from common import ROOT, rpath, ensure_dir, read_csv_rows, write_csv_rows, write_json  # noqa: E402

CLEAN = rpath("data", "clean", "qa_clean.csv")
OUT = ensure_dir(rpath("data", "kg"))

SENT_SPLIT = re.compile(r"[。！？；!?;\n]+")

# 关系触发词（句式规则）
CUE = {
    "HAS_SYMPTOM": ["出现", "伴有", "症状", "表现", "会有", "导致", "引起", "感觉", "觉得", "疼痛", "不适"],
    "USES_DRUG": ["服用", "吃", "口服", "用药", "药物", "药", "治疗", "打针", "输液", "中成药"],
    "RECOMMENDS_EXAM": ["建议", "检查", "化验", "查一下", "做个", "做一下", "需要做", "确诊", "复查", "监测"],
}


# ---------------------------------------------------------------- NER
def ner_spans(text, variant="longest"):
    """返回 [(start, end, etype, name)]，已按位置排序。"""
    lex = LX.LEXICON if variant == "longest" else LX.LEXICON_SHORT_FIRST
    spans = []
    order = LX.LEXICON.keys()
    for etype in order:
        words = lex[etype]
        occupied = set()
        for w in words:
            start = 0
            while True:
                i = text.find(w, start)
                if i < 0:
                    break
                j = i + len(w)
                if variant == "longest":
                    # 重叠消解：优先保留更长的
                    if any(k in occupied for k in range(i, j)):
                        start = i + 1
                        continue
                    for k in range(i, j):
                        occupied.add(k)
                spans.append((i, j, etype, w))
                start = i + 1
    # 去重 + 排序
    spans = sorted(set(spans), key=lambda x: (x[0], -(x[1] - x[0])))
    return spans


# ---------------------------------------------------------------- RE
def split_sentences(text):
    parts = []
    pos = 0
    for m in SENT_SPLIT.finditer(text):
        seg = text[pos:m.start()]
        if seg.strip():
            parts.append((pos, seg))
        pos = m.end()
    if text[pos:].strip():
        parts.append((pos, text[pos:]))
    return parts


def extract_relations(qa_id, ask, answer, dept_norm, spans):
    """基于句式规则抽关系，返回 relation dict 列表。"""
    rels = []
    text = ask + "。" + answer
    ents = [(s, e, t, n) for (s, e, t, n) in spans]
    diseases = [x for x in ents if x[2] == "Disease"]
    others = [x for x in ents if x[2] != "Disease"]

    # 1) BELONGS_TO：语料自带的科室标签（结构事实，置信度高）
    for d in diseases:
        rels.append({
            "qa_id": qa_id, "head_type": "Disease", "head": LX.canonical(d[3]),
            "relation": "BELONGS_TO", "tail_type": "Department", "tail": dept_norm,
            "evidence": "科室标签：%s" % dept_norm, "confidence": 0.95, "rule": "dept_label",
        })

    # 2) 同一句内：疾病 + 触发词 + 其他实体
    sents = split_sentences(text)
    for base, sent in sents:
        sent_ents = [(s - base, e - base, t, n) for (s, e, t, n) in ents if s >= base and e <= base + len(sent)]
        ds = [x for x in sent_ents if x[2] == "Disease"]
        os_ = [x for x in sent_ents if x[2] != "Disease"]
        if not ds or not os_:
            continue
        for d in ds:
            for o in os_:
                dist = abs(o[0] - d[1]) if o[0] > d[1] else abs(d[0] - o[1])
                if dist > 60:
                    continue
                rel = None
                if o[2] == "Symptom":
                    rel = "HAS_SYMPTOM"
                elif o[2] == "Drug":
                    rel = "USES_DRUG"
                elif o[2] == "Examination":
                    rel = "RECOMMENDS_EXAM"
                if not rel:
                    continue
                gap = sent[min(d[0], o[0]):max(d[1], o[1])]
                if not any(c in gap for c in CUE[rel]):
                    continue
                conf = 0.85 if dist <= 20 else 0.7
                rels.append({
                    "qa_id": qa_id, "head_type": "Disease", "head": LX.canonical(d[3]),
                    "relation": rel, "tail_type": o[2], "tail": LX.canonical(o[3]),
                    "evidence": sent.strip()[:180], "confidence": conf, "rule": "sentence_cue",
                })
    return rels


def dedupe_relations(rels):
    best = {}
    for r in rels:
        key = (r["head"], r["relation"], r["tail"])
        if key not in best or r["confidence"] > best[key]["confidence"]:
            best[key] = r
    return sorted(best.values(), key=lambda x: (x["head"], x["relation"], x["tail"]))


def main():
    rows = read_csv_rows(CLEAN)
    print("读入清洗后问答: {:,} 条".format(len(rows)))

    all_spans = {"raw": [], "longest": []}
    all_rels = []
    type_counter = {"raw": Counter(), "longest": Counter()}
    rel_counter = Counter()

    for r in rows:
        qa_id = r["qa_id"]
        dept_norm = LX.normalize_department(r["department"])
        text = (r["ask"] or "") + "。" + (r["answer"] or "")
        for variant in ("raw", "longest"):
            spans = ner_spans(text, variant)
            for (s, e, t, n) in spans:
                all_spans[variant].append({
                    "qa_id": qa_id, "etype": t, "name": n, "canonical": LX.canonical(n),
                    "start": s, "end": e,
                })
                type_counter[variant][t] += 1
        spans = ner_spans(text, "longest")
        rels = extract_relations(qa_id, r["ask"] or "", r["answer"] or "", dept_norm, spans)
        for x in rels:
            rel_counter[x["relation"]] += 1
        all_rels.extend(rels)

    all_rels = dedupe_relations(all_rels)

    for variant in ("raw", "longest"):
        write_csv_rows(os.path.join(OUT, "entities_%s.csv" % variant), all_spans[variant],
                       ["qa_id", "etype", "name", "canonical", "start", "end"])
    write_csv_rows(os.path.join(OUT, "relations_rule.csv"), all_rels,
                   ["qa_id", "head_type", "head", "relation", "tail_type", "tail",
                    "evidence", "confidence", "rule"])

    stats = {
        "qa_total": len(rows),
        "entities_raw": len(all_spans["raw"]),
        "entities_longest": len(all_spans["longest"]),
        "entity_types_raw": dict(type_counter["raw"]),
        "entity_types_longest": dict(type_counter["longest"]),
        "relations_total": len(all_rels),
        "relation_types": dict(rel_counter),
        "unique_heads": len({r["head"] for r in all_rels}),
        "unique_tails": len({(r["tail_type"], r["tail"]) for r in all_rels}),
    }
    write_json(os.path.join(OUT, "extract_stats.json"), stats)

    print("=== 抽取完成 ===")
    print("  实体(raw)    : {:,}".format(stats["entities_raw"]))
    print("  实体(longest): {:,}".format(stats["entities_longest"]))
    print("    ", stats["entity_types_longest"])
    print("  关系(去重后) : {:,}".format(stats["relations_total"]))
    print("    ", stats["relation_types"])
    print("  涉及疾病     : {:,}".format(stats["unique_heads"]))
    print("  涉及尾实体   : {:,}".format(stats["unique_tails"]))


if __name__ == "__main__":
    main()

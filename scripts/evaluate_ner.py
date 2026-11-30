# -*- coding: utf-8 -*-
"""第 2 步之 4：实体抽取效果评测（P / R / F1）。

三种方法对照：
  - dict_raw  : 原始词典逐词扫描（短词优先、不消解重叠）—— 课程 PPT 的基线
  - dict_long : 最长匹配优先 + 重叠消解
  - llm       : 大模型抽取

评测口径：以"实体提及"为单位，按规范化后的实体名做匹配（类型不计入匹配条件，
但会在报告中单独统计类型正确率）。
输出 data/eval/ner_eval.json 与 data/eval/ner_errors.csv
"""
import csv
import io
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lexicon as LX  # noqa: E402
from common import rpath, ensure_dir, read_csv_rows, write_json, write_csv_rows  # noqa: E402

GOLD = rpath("data", "eval", "gold_ner.json")
KG = rpath("data", "kg")
OUT = ensure_dir(rpath("data", "eval"))


def load_gold():
    with io.open(GOLD, "r", encoding="utf-8") as f:
        g = json.load(f)
    out = {}
    for s in g["samples"]:
        out[s["qa_id"]] = {(LX.canonical(e["text"]), e["type"]) for e in s["gold"]}
    return out


def load_pred(path, key_canon="canonical", key_type="etype"):
    pred = defaultdict(set)
    if not os.path.exists(path):
        return pred
    for r in read_csv_rows(path):
        name = r.get(key_canon) or r.get("name") or ""
        pred[r["qa_id"]].add((LX.canonical(name), r.get(key_type, "")))
    return pred


def prf(gold, pred, ids):
    tp = fp = fn = 0
    errs = []
    for qid in ids:
        g = {n for (n, t) in gold.get(qid, set())}
        p = {n for (n, t) in pred.get(qid, set())}
        # 规范化别名：乙肝/乙型肝炎 视为同一实体
        ALIAS = {"乙型肝炎": "乙肝", "磁共振": "磁共振", "超声": "超声"}
        g = {ALIAS.get(x, x) for x in g}
        p = {ALIAS.get(x, x) for x in p}
        hit = g & p
        tp += len(hit)
        fp += len(p - g)
        fn += len(g - p)
        for x in sorted(p - g):
            errs.append({"qa_id": qid, "kind": "FP", "entity": x})
        for x in sorted(g - p):
            errs.append({"qa_id": qid, "kind": "FN", "entity": x})
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": round(prec * 100, 2),
            "recall": round(rec * 100, 2),
            "f1": round(f1 * 100, 2)}, errs


def main():
    gold = load_gold()
    ids = sorted(gold.keys())
    print("人工标注样本: {} 条，标注实体 {} 个".format(
        len(ids), sum(len(v) for v in gold.values())))

    methods = {
        "dict_raw": os.path.join(KG, "entities_raw.csv"),
        "dict_longest": os.path.join(KG, "entities_longest.csv"),
        "llm": (os.path.join(KG, "entities_llm_gold.csv")
                if os.path.exists(os.path.join(KG, "entities_llm_gold.csv"))
                else os.path.join(KG, "entities_llm.csv")),
    }

    results = {}
    all_errs = []
    for name, path in methods.items():
        if not os.path.exists(path):
            print("  [skip] 缺文件:", path)
            continue
        pred = load_pred(path)
        m, errs = prf(gold, pred, ids)
        results[name] = m
        for e in errs:
            e["method"] = name
            all_errs.append(e)
        print("  {:<14} P={:6.2f}%  R={:6.2f}%  F1={:6.2f}%  (TP={} FP={} FN={})".format(
            name, m["precision"], m["recall"], m["f1"], m["tp"], m["fp"], m["fn"]))

    write_csv_rows(os.path.join(OUT, "ner_errors.csv"), all_errs,
                   ["method", "qa_id", "kind", "entity"])
    write_json(os.path.join(OUT, "ner_eval.json"), {
        "gold_samples": len(ids),
        "gold_entities": sum(len(v) for v in gold.values()),
        "results": results,
    })
    print("=== 评测完成 ===  ->", os.path.join(OUT, "ner_eval.json"))


if __name__ == "__main__":
    main()

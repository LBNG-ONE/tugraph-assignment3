# -*- coding: utf-8 -*-
"""第 2 步之 3：大模型实体抽取（LLM-based NER）。

对抽样的 N 条问答调用大模型，要求输出 JSON 数组：
  [{"text":"高血压","type":"Disease"}, ...]
类型限定为 Disease / Symptom / Drug / Examination。

输出 data/kg/entities_llm.csv 与 data/kg/llm_usage.json
"""
import argparse
import csv
import io
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lexicon as LX  # noqa: E402
from common import ROOT, rpath, ensure_dir, read_csv_rows, write_csv_rows, write_json, LLM  # noqa: E402

CLEAN = rpath("data", "clean", "qa_clean.csv")
OUT = ensure_dir(rpath("data", "kg"))

TYPES = ["Disease", "Symptom", "Drug", "Examination"]

SYSTEM = (
    "你是医学实体抽取助手。严格按用户给定的实体类别抽取，"
    "只输出 JSON 数组，不要任何解释、不要 Markdown 代码块。"
)

PROMPT = """请从下面的医疗问答文本中抽取医学实体。

实体类别（只能四选一）：
- Disease：疾病、病症名称（如 高血压、糖尿病、癫痫）
- Symptom：症状、体征（如 头晕、多饮、乏力）
- Drug：药品、中药材、治疗手段中的药物（如 二甲双胍、党参）
- Examination：检查、化验、检验项目（如 空腹血糖、头颅MR、血常规）

要求：
1. 仅抽取原文**明确出现**的实体，不得根据医学常识补充；
2. 实体文本必须能在原文中逐字找到；
3. 同一实体重复出现只输出一次；
4. 输出 JSON 数组，元素形如 {{"text":"高血压","type":"Disease"}}；
5. 没有实体则输出 []。

文本：
{text}
"""

lock = threading.Lock()


def parse_json_array(s):
    if not s:
        return []
    s = s.strip()
    s = re.sub(r"^```(?:json)?", "", s).strip()
    s = re.sub(r"```$", "", s).strip()
    try:
        v = json.loads(s)
        return v if isinstance(v, list) else []
    except Exception:
        m = re.search(r"\[.*\]", s, re.S)
        if m:
            try:
                v = json.loads(m.group(0))
                return v if isinstance(v, list) else []
            except Exception:
                return []
    return []


def run_one(llm, row, types_restrict=True):
    text = (row["ask"] or "") + "\n" + (row["answer"] or "")
    text = text[:1500]
    prompt = PROMPT.format(text=text)
    try:
        raw = llm.chat([{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": prompt}],
                       temperature=0, max_tokens=800)
        items = parse_json_array(raw)
    except Exception as e:
        return {"qa_id": row["qa_id"], "error": str(e)[:200], "entities": []}

    out = []
    seen = set()
    for it in items:
        if not isinstance(it, dict):
            continue
        t = str(it.get("type", "")).strip()
        w = str(it.get("text", "")).strip()
        if not w or t not in TYPES:
            continue
        if w not in text:           # 幻觉过滤：必须原文可见
            continue
        key = (t, w)
        if key in seen:
            continue
        seen.add(key)
        out.append({"qa_id": row["qa_id"], "etype": t, "name": w,
                    "canonical": LX.canonical(w)})
    return {"qa_id": row["qa_id"], "entities": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gold", action="store_true", help="只抽取人工标注集里的 qa_id")
    args = ap.parse_args()

    from common import env_get
    rows = read_csv_rows(CLEAN)
    if args.gold:
        import io as _io
        gpath = rpath("data", "eval", "gold_ner.json")
        with _io.open(gpath, "r", encoding="utf-8") as f:
            gold_ids = [s["qa_id"] for s in json.load(f)["samples"]]
        rows = [r for r in rows if r["qa_id"] in set(gold_ids)]
        out_name = "entities_llm_gold.csv"
        print("LLM NER（gold 子集）样本数: {:,}".format(len(rows)))
    else:
        limit = args.limit or int(env_get("LLM_EVAL_SIZE", "1000"))
        rows = rows[:limit]
        out_name = "entities_llm.csv"
        print("LLM NER 样本数: {:,}  并发: {}".format(len(rows), args.workers))

    llm = LLM()
    print("LLM:", llm.describe())

    results = []
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, llm, r): r for r in rows}
        for f in as_completed(futs):
            results.append(f.result())
            done += 1
            if done % 100 == 0:
                el = time.time() - t0
                print("  进度 {:,}/{:,}  已用 {:.0f}s  ETA {:.0f}s".format(
                    done, len(rows), el, el / done * (len(rows) - done)))

    ents = []
    errs = 0
    for r in results:
        if r.get("error"):
            errs += 1
        for e in r["entities"]:
            ents.append(e)

    ent_path = os.path.join(OUT, out_name)
    write_csv_rows(ent_path, ents, ["qa_id", "etype", "name", "canonical"])

    usage = {
        "sample_size": len(rows),
        "errors": errs,
        "entities": len(ents),
        "llm_calls": llm.calls,
        "prompt_tokens": llm.prompt_tokens,
        "completion_tokens": llm.completion_tokens,
        "elapsed_sec": round(time.time() - t0, 1),
        "model": llm.model,
        "provider": llm.provider,
    }
    write_json(os.path.join(OUT, "llm_usage.json"), usage)

    from collections import Counter
    c = Counter(e["etype"] for e in ents)
    print("=== LLM 抽取完成 ===")
    print("  实体总数 : {:,}".format(len(ents)))
    print("  类型分布 :", dict(c))
    print("  失败条数 : {:,}".format(errs))
    print("  token    : prompt={:,} completion={:,}".format(llm.prompt_tokens, llm.completion_tokens))
    print("  耗时     : {:.0f}s".format(time.time() - t0))


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""第 2 步之 1：医疗问答数据预处理（清洗 + 分层抽样）。

原始文件为 GBK 编码 CSV，表头 department,title,ask,answer。
输出 data/clean/qa_clean.csv（UTF-8），供后续实体/关系抽取使用。
"""
import csv
import hashlib
import io
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, rpath, ensure_dir, env_get, write_json  # noqa: E402

RAW_DIR = rpath("..", "作业3数据集", "raw")
OUT_DIR = ensure_dir(rpath("data", "clean"))

FILES = [
    ("内科", "内科5000-33000.csv"),
    ("儿科", "儿科5-14000.csv"),
    ("肿瘤科", "肿瘤科5-10000.csv"),
    ("内科样例", "样例_内科5000-6000.csv"),
]

# 明显无效/低质样本的过滤规则
DROP_PATTERNS = [
    re.compile(r"^(无|没有|暂无|不知道|不清楚)$"),
    re.compile(r"[?？]{3,}"),
]
MIN_ASK = 6
MIN_ANS = 10


def clean_text(s):
    if s is None:
        return ""
    s = s.replace("\u3000", " ").replace("\xa0", " ")
    s = re.sub(r"[\t\r\n]+", " ", s)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()


def is_bad(q, a):
    if len(q) < MIN_ASK or len(a) < MIN_ANS:
        return True
    for p in DROP_PATTERNS:
        if p.search(q) or p.search(a):
            return True
    # 广告/联系方式
    if re.search(r"(微信|加我|QQ|电话|http|www\.)", a):
        return True
    return False


def main():
    target = int(env_get("GRAPH_SAMPLE_SIZE", "20000"))
    seed = int(env_get("RANDOM_SEED", "42"))
    rng = random.Random(seed)

    per_dept = {}
    seen = set()
    stats = {"raw_rows": 0, "dropped_bad": 0, "dropped_dup": 0, "kept": {}}

    for dept_name, fname in FILES:
        path = os.path.join(RAW_DIR, fname)
        if not os.path.exists(path):
            print("  [skip] 文件不存在:", fname)
            continue
        rows = []
        with io.open(path, "r", encoding="gb18030", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                stats["raw_rows"] += 1
                dept = clean_text(row.get("department")) or dept_name
                title = clean_text(row.get("title"))
                ask = clean_text(row.get("ask"))
                ans = clean_text(row.get("answer"))
                if is_bad(ask, ans):
                    stats["dropped_bad"] += 1
                    continue
                h = hashlib.md5((title + "||" + ask).encode("utf-8")).hexdigest()
                if h in seen:
                    stats["dropped_dup"] += 1
                    continue
                seen.add(h)
                rows.append({"dept": dept, "title": title, "ask": ask, "answer": ans})
        per_dept[dept_name] = rows
        print("  {:<8} 读入有效 {:,} 行".format(dept_name, len(rows)))

    # 分层抽样：按各部门有效量等比例分配
    total_valid = sum(len(v) for v in per_dept.values())
    print("  合计有效: {:,} 行，目标抽样 {:,} 行".format(total_valid, target))
    sampled = []
    for dept_name, rows in per_dept.items():
        quota = int(round(target * len(rows) / max(1, total_valid)))
        quota = min(quota, len(rows))
        pick = rng.sample(rows, quota) if quota < len(rows) else rows
        # 部门内去重（不同科室文件可能有重复问答）
        for r in pick:
            sampled.append(r)
        stats["kept"][dept_name] = len(pick)

    # 全局再按 title+ask 去重并按 ask 长度排序，保证可复现
    uniq = {}
    for r in sampled:
        k = hashlib.md5((r["title"] + "||" + r["ask"]).encode("utf-8")).hexdigest()
        if k not in uniq:
            uniq[k] = r
    final = sorted(uniq.values(), key=lambda x: (x["dept"], x["title"], x["ask"]))
    final = final[:target]

    out = os.path.join(OUT_DIR, "qa_clean.csv")
    with io.open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qa_id", "department", "title", "ask", "answer"])
        for i, r in enumerate(final, start=1):
            w.writerow(["Q%04d" % i, r["dept"], r["title"], r["ask"], r["answer"]])

    dept_count = {}
    for r in final:
        dept_count[r["dept"]] = dept_count.get(r["dept"], 0) + 1
    stats["final_rows"] = len(final)
    stats["final_by_dept"] = dept_count
    write_json(os.path.join(OUT_DIR, "prep_stats.json"), stats)

    print("=== 预处理完成 ===")
    print("  原始行数      : {:,}".format(stats["raw_rows"]))
    print("  过滤低质      : {:,}".format(stats["dropped_bad"]))
    print("  去重丢弃      : {:,}".format(stats["dropped_dup"]))
    print("  最终样本      : {:,}".format(stats["final_rows"]))
    print("  部门分布      :", dept_count)
    print("  输出          :", out, "{:.1f} MB".format(os.path.getsize(out) / 1024 / 1024))


if __name__ == "__main__":
    main()

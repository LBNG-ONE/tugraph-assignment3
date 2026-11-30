# -*- coding: utf-8 -*-
"""第 2 步之 6：在 TuGraph 中建 Schema 并导入医疗知识图谱。

步骤：
  1. 登录 REST，必要时创建空子图 medical_kg
  2. 建 5 类顶点标签 + 4 类边标签
  3. 批量写入节点与边（带证据、置信度）
  4. 用标准 Cypher 验证

用法：
  python import_kg.py [--graph medical_kg] [--recreate]
"""
import argparse
import json
import os
import sys
import time
import urllib.request
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import rpath, read_csv_rows, write_json, TuGraph, cy_escape, env_get  # noqa: E402

KG = rpath("data", "kg")

VERTEX_LABELS = {
    "Disease": ["name", "description", "degree"],
    "Symptom": ["name", "description", "degree"],
    "Drug": ["name", "description", "degree"],
    "Department": ["name", "description", "degree"],
    "Examination": ["name", "description", "degree"],
}

EDGE_LABELS = {
    "HAS_SYMPTOM": [["Disease", "Symptom"]],
    "USES_DRUG": [["Disease", "Drug"]],
    "RECOMMENDS_EXAM": [["Disease", "Examination"]],
    "BELONGS_TO": [["Disease", "Department"]],
}


def create_graph(cli, name):
    """尝试用 REST 建空子图；已存在则视为成功。"""
    payload = {"name": name, "config": {"max_size_GB": 1024}}
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(cli.url + "/graph", data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", "Bearer " + cli.jwt)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return True, r.read().decode("utf-8")[:200]
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", "ignore")[:200]
        if "exist" in msg.lower() or e.code == 400:
            return True, "exists?"
        return False, msg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default=None)
    ap.add_argument("--recreate", action="store_true")
    args = ap.parse_args()

    cli = TuGraph(graph=args.graph)
    cli.login()
    print("已登录 %s  graph=%s" % (cli.url, cli.graph))

    ok, msg = create_graph(cli, cli.graph)
    print("创建子图:", "OK" if ok else "FAIL", msg[:120])
    time.sleep(1)

    # ---------- Schema ----------
    print("=== 建 Schema ===")
    for label, fields in VERTEX_LABELS.items():
        spec = ["'id'", "'STRING'", "false"]
        for f in fields:
            typ = "'INT32'" if f == "degree" else "'STRING'"
            spec += ["'%s'" % f, typ, "true"]
        stmt = "CALL db.createVertexLabel('%s','id',%s)" % (label, ",".join(spec))
        r = cli.cypher(stmt, graph=cli.graph)
        print("  vertex %-12s %s" % (label, str(r.get("error", "OK"))[:100]))

    for label, cons in EDGE_LABELS.items():
        # 约束必须是"内含双引号的单引号字符串"： '[["Disease","Symptom"]]'
        cons_str = "'" + json.dumps(cons) + "'"
        stmt = ("CALL db.createEdgeLabel('%s',%s,'evidence','STRING',true,"
                "'qa_id','STRING',true,'confidence','DOUBLE',true,'support','INT32',true)") % (label, cons_str)
        r = cli.cypher(stmt, graph=cli.graph)
        print("  edge   %-16s %s" % (label, str(r.get("error", "OK"))[:100]))

    # ---------- 节点 ----------
    if args.recreate:
        print("=== 清空既有数据 ===")
        print("  ", str(cli.cypher("MATCH (n) DETACH DELETE n")["elapsed"]))
    nodes = read_csv_rows(os.path.join(KG, "nodes.csv"))
    print("=== 导入节点 %d 个 ===" % len(nodes))
    by_label = {}
    for n in nodes:
        by_label.setdefault(n["label"], []).append(n)

    for label, items in by_label.items():
        B = 50
        done = 0
        for i in range(0, len(items), B):
            chunk = items[i:i + B]
            parts = []
            for k, n in enumerate(chunk):
                # 关键：每条 pattern 必须用唯一的变量名，否则 Cypher 会当成同一个节点
                parts.append("(v%s_%d:%s{id:'%s',name:'%s',description:'%s',degree:%d})" % (
                    label, i + k, label,
                    cy_escape(n["id"]), cy_escape(n["name"]),
                    cy_escape(n["description"]), int(n["degree"] or 0)))
            stmt = "CREATE " + ",".join(parts)
            r = cli.cypher(stmt)
            if "error" in r:
                print("  [ERR] %s batch %d: %s" % (label, i, str(r["error"])[:160]))
            else:
                done += len(chunk)
        print("  %-12s %d/%d" % (label, done, len(items)))

    # ---------- 边 ----------
    edges = read_csv_rows(os.path.join(KG, "edges.csv"))
    print("=== 导入关系 %d 条 ===" % len(edges))
    ok_cnt = err_cnt = 0
    for idx, e in enumerate(edges):
        stmt = ("MATCH (a:%s{name:'%s'}),(b:%s{name:'%s'}) "
                "CREATE (a)-[:%s{evidence:'%s',qa_id:'%s',confidence:%s,support:%d}]->(b)") % (
            e["head_type"], cy_escape(e["head"]),
            e["tail_type"], cy_escape(e["tail"]),
            e["relation"], cy_escape(e["evidence"])[:300], cy_escape(e["qa_id"]),
            float(e["confidence"]), int(e["support"] or 1))
        r = cli.cypher(stmt)
        if "error" in r:
            err_cnt += 1
            if err_cnt <= 3:
                print("  [ERR] %s: %s" % (stmt[:120], str(r["error"])[:160]))
        else:
            ok_cnt += 1
        if (idx + 1) % 500 == 0:
            print("  进度 %d/%d" % (idx + 1, len(edges)))
    print("  关系写入成功 %d，失败 %d" % (ok_cnt, err_cnt))

    # ---------- 验证 ----------
    print("=== 标准 Cypher 验证 ===")
    checks = {
        "节点总数": "MATCH (n) RETURN COUNT(n) AS c",
        "关系总数": "MATCH ()-[r]->() RETURN COUNT(r) AS c",
        "疾病数": "MATCH (d:Disease) RETURN COUNT(d) AS c",
        "症状数": "MATCH (s:Symptom) RETURN COUNT(s) AS c",
        "药品数": "MATCH (m:Drug) RETURN COUNT(m) AS c",
        "检查数": "MATCH (e:Examination) RETURN COUNT(e) AS c",
        "科室数": "MATCH (p:Department) RETURN COUNT(p) AS c",
        "糖尿病症状数": "MATCH (d:Disease{name:'糖尿病'})-[r:HAS_SYMPTOM]->(s) RETURN COUNT(s) AS c",
    }
    summary = {}
    for k, q in checks.items():
        try:
            rows = cli.rows(q)
            v = rows[0][0] if rows else None
            summary[k] = v
            print("  %-14s %s" % (k, v))
        except Exception as ex:
            print("  %-14s ERR %s" % (k, str(ex)[:120]))

    write_json(os.path.join(KG, "import_summary.json"), summary)


if __name__ == "__main__":
    main()

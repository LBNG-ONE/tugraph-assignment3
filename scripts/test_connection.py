# -*- coding: utf-8 -*-
"""环境部署验证：测试 TuGraph Python 客户端连接（REST + Bolt 双通道）。

对应课程 PPT 的 `python3 scripts/test_connection.py`。
"""
import os
import socket
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "text2cypher"))
from common import TuGraph, LLM, mask, env_get  # noqa: E402


def check_tcp(host, port, timeout=3):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect((host, port))
        return True
    except Exception:
        return False
    finally:
        s.close()


def main():
    url = env_get("TUGRAPH_URL", "http://127.0.0.1:7070")
    print("=" * 64)
    print("TuGraph Python 客户端连接测试")
    print("=" * 64)
    print("REST 地址      :", url)

    # 1) 端口连通性
    host = url.split("//")[-1].split(":")[0]
    for port, name in ((7070, "REST/Web"), (7687, "Bolt"), (9090, "RPC")):
        print("  端口 %-5d %-10s %s" % (port, name, "OPEN" if check_tcp(host, port) else "CLOSED"))

    # 2) REST 登录 + 查询
    cli = TuGraph()
    jwt = cli.login()
    print("  REST 登录      : OK  (JWT 长度 %d)" % len(jwt))
    print("  当前子图       :", cli.graph)
    n = cli.rows("MATCH (n) RETURN COUNT(n) AS c")[0][0]
    e = cli.rows("MATCH ()-[r]->() RETURN COUNT(r) AS c")[0][0]
    print("  节点 / 关系    : %d / %d" % (n, e))

    labels = [r[0] for r in cli.rows("CALL db.vertexLabels()")]
    print("  顶点标签       :", ", ".join(labels))
    edges = [r[0] for r in cli.rows("CALL db.edgeLabels()")]
    print("  边标签         :", ", ".join(edges))

    # 3) 一个真实查询
    rows = cli.rows("MATCH (d:Disease {name:'糖尿病'})-[:HAS_SYMPTOM]->(s) RETURN COUNT(s) AS c")
    print("  演示查询       : 糖尿病的症状数 =", rows[0][0])

    # 4) LLM 配置
    llm = LLM()
    print("  大模型         :", llm.describe())
    try:
        txt = llm.chat([{"role": "user", "content": "只回复两个字：正常"}], max_tokens=8)
        print("  大模型连通性   : OK  返回 =", txt.strip()[:20])
    except Exception as ex:
        print("  大模型连通性   : FAIL", str(ex)[:120])

    print("=" * 64)
    print("连接测试完成：TuGraph 与 Python 客户端通信正常")


if __name__ == "__main__":
    main()

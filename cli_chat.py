# -*- coding: utf-8 -*-
"""医疗知识图谱问答系统 · 命令行交互（PPT 第 26 页的交互形态）。

用法：
  python cli_chat.py
  > 癫痫可以做哪些检查？
  > exit
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "text2cypher"))

from common import LLM, TuGraph, mask  # noqa: E402
from engine import Text2Cypher  # noqa: E402


def fmt(v):
    if v is None:
        return ""
    s = str(v)
    return s[:90] + "..." if len(s) > 90 else s


def main():
    cli = TuGraph()
    cli.login()
    llm = LLM()
    t2c = Text2Cypher(cli, llm)

    print("=" * 60)
    print("医学知识图谱问答系统")
    print("  图库 : %s / %s" % (cli.url, cli.graph))
    print("  模型 : %s (%s)  key=%s" % (llm.provider, llm.model, mask(llm.key)))
    print("  输入问题后回车；输入 exit 退出")
    print("=" * 60)

    while True:
        try:
            q = input("\n问题> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("问答结束。")
            break
        if q.lower() in ("exit", "quit", "q"):
            print("问答结束。")
            break
        if not q:
            continue

        out = t2c.ask(q)
        print("生成 Cypher：", out["cypher"])
        res = out["result"]
        if not res["ok"]:
            print("当前图谱无法回答：", res["error"][:160])
            continue
        print("查询到 %d 条记录：" % res["count"])
        for i, row in enumerate(res["rows"][:10], 1):
            parts = ["%s=%s" % (k, fmt(v)) for k, v in row.items()]
            print("  %d. %s" % (i, " | ".join(parts)))
        if res["count"] > 10:
            print("  ... 其余 %d 条已省略" % (res["count"] - 10))


if __name__ == "__main__":
    main()

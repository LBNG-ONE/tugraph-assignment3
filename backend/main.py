# -*- coding: utf-8 -*-
"""医疗知识图谱问答系统 · FastAPI 后端。

启动：
  cd backend
  python -m uvicorn main:app --host 127.0.0.1 --port 8000
Swagger：
  http://127.0.0.1:8000/docs

接口：
  GET  /health                     健康检查
  GET  /api/schema                 返回图谱 Schema 摘要
  POST /api/disease/symptoms       固定 Cypher：查询某疾病的症状（PPT 演示接口）
  POST /api/disease/exams          固定 Cypher：查询某疾病的检查
  POST /api/ask                    Text2Cypher：自然语言 → Cypher → 执行 → 返回证据
  POST /api/cypher                 直接执行只读 Cypher（带安全校验）
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "text2cypher"))

from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from common import TuGraph, LLM, mask, env_get  # noqa: E402
from engine import Text2Cypher, evidence_query, is_readonly, SCHEMA_TEXT  # noqa: E402

app = FastAPI(
    title="医疗知识图谱问答系统",
    description="TuGraph + Text2Cypher（DeepSeek）· 实验三",
    version="1.0.0",
)

_cli = None
_t2c = None


def get_engine():
    global _cli, _t2c
    if _t2c is None:
        _cli = TuGraph()
        _cli.login()
        _t2c = Text2Cypher(_cli, LLM())
    return _t2c


class DiseaseReq(BaseModel):
    name: str


class AskReq(BaseModel):
    question: str
    with_schema: bool = True


class CypherReq(BaseModel):
    cypher: str


@app.get("/health")
def health():
    e = get_engine()
    try:
        n = e.cli.rows("MATCH (n) RETURN COUNT(n) AS c")[0][0]
        rel = e.cli.rows("MATCH ()-[r]->() RETURN COUNT(r) AS c")[0][0]
    except Exception as ex:
        raise HTTPException(status_code=503, detail="TuGraph 不可用: %s" % str(ex)[:200])
    return {
        "status": "ok",
        "graph": e.cli.graph,
        "nodes": n,
        "edges": rel,
        "llm": {"provider": e.llm.provider, "model": e.llm.model, "key": mask(e.llm.key)},
    }


@app.get("/api/schema")
def schema():
    return {"schema": SCHEMA_TEXT}


@app.post("/api/disease/symptoms")
def disease_symptoms(req: DiseaseReq):
    e = get_engine()
    cy = evidence_query(req.name, "HAS_SYMPTOM")
    res = e.execute(cy)
    if not res["ok"]:
        raise HTTPException(status_code=400, detail=res["error"])
    return {"disease": req.name, "relation": "HAS_SYMPTOM", "cypher": cy,
            "count": res["count"], "data": res["rows"]}


@app.post("/api/disease/exams")
def disease_exams(req: DiseaseReq):
    e = get_engine()
    cy = evidence_query(req.name, "RECOMMENDS_EXAM")
    res = e.execute(cy)
    if not res["ok"]:
        raise HTTPException(status_code=400, detail=res["error"])
    return {"disease": req.name, "relation": "RECOMMENDS_EXAM", "cypher": cy,
            "count": res["count"], "data": res["rows"]}


@app.post("/api/ask")
def ask(req: AskReq):
    e = get_engine()
    out = e.ask(req.question, with_schema=req.with_schema)
    if not out["result"]["ok"]:
        return {"question": req.question, "cypher": out["cypher"], "ok": False,
                "error": out["result"]["error"], "data": []}
    return {"question": req.question, "cypher": out["cypher"], "ok": True,
            "count": out["result"]["count"], "data": out["result"]["rows"]}


@app.post("/api/cypher")
def run_cypher(req: CypherReq):
    if not is_readonly(req.cypher):
        raise HTTPException(status_code=400, detail="只允许只读查询")
    e = get_engine()
    res = e.execute(req.cypher)
    if not res["ok"]:
        raise HTTPException(status_code=400, detail=res["error"])
    return {"cypher": req.cypher, "count": res["count"], "data": res["rows"]}

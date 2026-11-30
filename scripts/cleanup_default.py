# -*- coding: utf-8 -*-
"""清理误建在 default 子图里的医疗标签（这些标签应在 medical_kg 中）。"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TuGraph  # noqa: E402

LABELS = ["Disease", "Symptom", "Drug", "Department", "Examination"]
EDGES = ["HAS_SYMPTOM", "USES_DRUG", "RECOMMENDS_EXAM", "BELONGS_TO"]

cli = TuGraph(graph="default")
cli.login()
for e in EDGES:
    r = cli.cypher("CALL db.deleteLabel('edge','%s')" % e, graph="default")
    print("edge  %-16s %s" % (e, str(r.get("error", "OK"))[:80]))
for l in LABELS:
    r = cli.cypher("CALL db.deleteLabel('vertex','%s')" % l, graph="default")
    print("vertex %-12s %s" % (l, str(r.get("error", "OK"))[:80]))
print("--- default 剩余标签 ---")
print(cli.cypher("CALL db.vertexLabels()", graph="default"))

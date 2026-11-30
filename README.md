# 实验三 · 医疗知识图谱对话系统

> 专业综合实践 · 作业 3
> TuGraph 4.5.2 + DeepSeek `deepseek-chat`
> 数据集：中文医疗对话数据集（40.5 万行 → 清洗抽样 2 万条）
> 图谱：**372 节点 / 2,410 关系**，质量评分 **Q = 0.9510**
> Text2Cypher 执行准确率：**93.75%**

---

## 一、任务与完成情况

| # | 任务 | 分值 | 完成情况 | 报告 |
|---|---|---|---|---|
| 1 | 环境部署（TuGraph + 登录界面 + Python 客户端连接） | 3 | ✅ 3 端口连通、REST 登录、标签/查询验证、LLM 连通 | [2. 环境部署](docs/实验三报告.md#二环境部署) |
| 2 | 图谱构建（CSV 清洗、抽取融合、导入验证、质量评估） | 3 | ✅ 5 类节点 4 类关系，Q=0.9510 | [3. 图谱构建](docs/实验三报告.md#三图谱构建) |
| 3 | 基础 Text2Cypher（API 配置、Prompt、NL→Cypher、交互问答） | 3 | ✅ Schema 感知 Prompt + 只读校验 + FastAPI + CLI | [4. Text2Cypher](docs/实验三报告.md#四基础-text2cypher) |
| 4 | 功能测试与对比（Schema 感知、测试集、基线、消融） | 3 | ✅ 32 条测试集，4 种配置，EX 37.50%→93.75% | [5. 测试与对比](docs/实验三报告.md#五功能测试与对比) |
| 5 | GitHub 提交报告 | 3 | ✅ 本仓库 + 13 张截图 | — |

📄 **完整报告：[`docs/实验三报告.md`](docs/实验三报告.md)**

---

## 二、核心结论

| 指标 | 结果 |
|---|---|
| 图谱规模 | 372 节点（Disease 130 / Symptom 96 / Drug 73 / Examination 57 / Department 16） |
| 图谱关系 | 2,410 条（HAS_SYMPTOM 1,278 / RECOMMENDS_EXAM 387 / USES_DRUG 374 / BELONGS_TO 371） |
| 图谱质量 Q | **0.9510**（结构/证据/规范/溯源/覆盖均 1.0，关系有效性 0.80） |
| NER 三方对比 F1 | 词典 raw 46.30% → 最长匹配 47.62% → **LLM 62.56%** |
| NER 召回（LLM） | **88.41%**（词典仅 36.23%） |
| **Text2Cypher EX** | 基线 62.50% → 无 Schema 37.50% → Schema 90.62% → **Schema+重试 93.75%** |
| **Schema 感知增益** | **+56.25 个百分点**（最关键组件） |

> 最有价值的发现：**不给 Schema 的大模型（37.50%）甚至打不过一条 20 行的规则基线（62.50%）**。Schema 感知是 Text2Cypher 的生命线。

---

## 三、仓库结构

```
作业3医疗问答系统/
├── README.md
├── .env.example                  配置模板（真实 .env 已被 .gitignore 忽略）
├── docs/实验三报告.md             完整实验报告（13 张截图）
├── scripts/
│   ├── common.py                 .env 加载 / TuGraph REST 客户端 / LLM 客户端
│   ├── prep_data.py              医疗 CSV 清洗 + 分层抽样
│   ├── lexicon.py                医学词典 + 同义归一 + 科室规范化
│   ├── extract_rule.py           规则 NER(raw/longest) + 句式 RE
│   ├── extract_llm.py            大模型 NER（并发 + 幻觉过滤 + --gold）
│   ├── evaluate_ner.py           P/R/F1 三方对比
│   ├── build_kg.py               知识融合 + 泛化词过滤 + 质量评分
│   ├── import_kg.py              建 Schema + 批量导入 TuGraph
│   └── test_connection.py        环境连通性自检
├── text2cypher/
│   ├── engine.py                 Schema 感知 Prompt / 生成 / 只读校验 / 执行
│   └── run_experiment.py         测试集 + 基线 + 消融实验
├── backend/main.py               FastAPI（6 个接口 + Swagger）
├── cli_chat.py                   命令行交互问答
├── data/eval/                    人工标注集与全部评测结果
└── screenshots/                  13 张运行截图
```

---

## 四、快速开始

```bash
cp .env.example .env            # 填入 DEEPSEEK_API_KEY
pip install --target ../_tools/pylibs2 fastapi uvicorn

python scripts/test_connection.py     # 环境自检
python scripts/prep_data.py           # 数据清洗
python scripts/extract_rule.py        # 规则抽取
python scripts/extract_llm.py --limit 1000   # LLM 抽取
python scripts/build_kg.py            # 融合 + 质量评分
python scripts/import_kg.py --graph medical_kg --recreate
python text2cypher/run_experiment.py  # 基线 + 消融
cd backend && python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

---

## 五、安全说明

- **密钥只存在于本机 `.env`**，`.env` 在 `.gitignore` 中，不会提交；
- 报告、README、截图中的 Key 一律脱敏为 `sk-****...0a01`；
- 推送前会扫描全部文件确认无 `sk-` 明文。

---

## 六、环境

| 项 | 值 |
|---|---|
| 图数据库 | TuGraph 4.5.2（WSL1 + Ubuntu 20.04，官方 deb 原生安装） |
| 子图 | `medical_kg`（与实验一 `lab1_movie`、实验二 `lab2_gowalla` 独立） |
| 大模型 | DeepSeek `deepseek-chat`（OpenAI 兼容接口） |
| 后端 | FastAPI 0.165 + uvicorn 0.55 |
| Python | 3.12 |

---

## 七、参考资料

1. 中文医疗对话数据集（阿里云天池）
2. TuGraph Python 客户端：<https://github.com/TuGraph-family/tugraph-db/blob/master/docs/zh-CN/source/7.client-tools/1.python-client.md>
3. TuGraph RESTful API：<https://github.com/TuGraph-family/tugraph-db/blob/master/docs/zh-CN/source/7.client-tools/9.restful-api-legacy.md>
4. DeepSeek API 文档：<https://api-docs.deepseek.com/>
5. FastAPI 官方文档：<https://fastapi.tiangolo.com/>

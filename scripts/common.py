# -*- coding: utf-8 -*-
"""公共模块：.env 加载、TuGraph REST 客户端、OpenAI 兼容 LLM 客户端。

设计要点：
  - Key 只从 .env 读取，代码里不出现任何明文
  - TuGraph 走 REST（/login 拿 JWT，再 POST /cypher）
  - LLM 走 OpenAI 兼容 chat/completions，带指数退避重试
"""
import io
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------- env
def load_env(path=None):
    path = path or os.path.join(ROOT, ".env")
    env = {}
    if os.path.exists(path):
        with io.open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env


ENV = load_env()


def env_get(key, default=""):
    return os.environ.get(key) or ENV.get(key, default)


def mask(key):
    if not key:
        return "(not set)"
    return key[:3] + "*" * max(0, len(key) - 7) + key[-4:]


def rpath(*parts):
    return os.path.join(ROOT, *parts)


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p


# ---------------------------------------------------------------- TuGraph
class TuGraph:
    """极简 REST 客户端。"""

    def __init__(self, url=None, user=None, password=None, graph=None):
        self.url = (url or env_get("TUGRAPH_URL", "http://127.0.0.1:7070")).rstrip("/")
        self.user = user or env_get("TUGRAPH_USER", "admin")
        self.password = password or env_get("TUGRAPH_PASSWORD", "")
        if not self.password:
            raise RuntimeError(
                "未配置图数据库密码：请在 .env 中设置 TUGRAPH_PASSWORD（.env 已被 .gitignore 忽略），"
                "或通过环境变量 TUGRAPH_PASSWORD 传入")
        self.graph = graph or env_get("TUGRAPH_GRAPH", "medical_kg")
        self.jwt = None

    def login(self):
        body = json.dumps({"user": self.user, "password": self.password}).encode("utf-8")
        req = urllib.request.Request(self.url + "/login", data=body, method="POST")
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read().decode("utf-8"))
        self.jwt = data.get("jwt") or (data.get("data") or {}).get("jwt")
        if not self.jwt:
            raise RuntimeError("login failed: %s" % str(data)[:200])
        return self.jwt

    def cypher(self, script, graph=None, timeout=180):
        if not self.jwt:
            self.login()
        payload = {"graph": graph or self.graph, "script": script}
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.url + "/cypher", data=body, method="POST")
        req.add_header("Content-Type", "application/json; charset=utf-8")
        req.add_header("Authorization", "Bearer " + self.jwt)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "ignore")
            return {"error": msg, "http": e.code}

    def rows(self, script, graph=None):
        r = self.cypher(script, graph=graph)
        if "error" in r:
            raise RuntimeError("cypher error: %s\nSQL: %s" % (r["error"][:400], script[:400]))
        return r.get("result", [])

    def subgraphs(self):
        return self.rows("CALL db.subgraphNames()") if self.graph else []

    def create_graph(self, name, max_gb=1024):
        """建空白子图（TuGraph REST: POST /graph）。"""
        if not self.jwt:
            self.login()
        payload = {"name": name, "config": {"max_size_GB": max_gb}}
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.url + "/graph", data=body, method="POST")
        req.add_header("Content-Type", "application/json")
        req.add_header("Authorization", "Bearer " + self.jwt)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return {"error": e.read().decode("utf-8", "ignore"), "http": e.code}


# ---------------------------------------------------------------- LLM
class LLM:
    """OpenAI 兼容接口封装（默认 DeepSeek）。"""

    def __init__(self, provider=None, model=None):
        self.provider = (provider or env_get("LLM_PROVIDER", "deepseek")).lower()
        if self.provider == "dashscope":
            self.key = env_get("DASHSCOPE_API_KEY")
            self.base = env_get("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
            self.model = model or env_get("LLM_MODEL", "qwen-plus")
        else:
            self.key = env_get("DEEPSEEK_API_KEY") or env_get("DASHSCOPE_API_KEY")
            self.base = env_get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
            self.model = model or env_get("DEEPSEEK_MODEL", "deepseek-chat")
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def describe(self):
        return "provider=%s model=%s key=%s" % (self.provider, self.model, mask(self.key))

    def chat(self, messages, temperature=0.0, max_tokens=1024, retries=4, timeout=120):
        if not self.key:
            raise RuntimeError("no API key configured")
        url = self.base.rstrip("/") + "/chat/completions"
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }, ensure_ascii=False).encode("utf-8")
        last = None
        for attempt in range(retries):
            req = urllib.request.Request(url, data=body, method="POST")
            req.add_header("Content-Type", "application/json")
            req.add_header("Authorization", "Bearer " + self.key)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    data = json.loads(r.read().decode("utf-8"))
                self.calls += 1
                u = data.get("usage") or {}
                self.prompt_tokens += u.get("prompt_tokens", 0)
                self.completion_tokens += u.get("completion_tokens", 0)
                return data["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as e:
                last = "HTTP %s: %s" % (e.code, e.read().decode("utf-8", "ignore")[:200])
                if e.code in (429, 500, 502, 503, 504):
                    time.sleep(2 ** attempt + random.random())
                    continue
                raise RuntimeError(last)
            except Exception as e:
                last = str(e)[:200]
                time.sleep(1.5 ** attempt + random.random())
        raise RuntimeError("llm retries exhausted: %s" % last)


# ---------------------------------------------------------------- utils
def read_json(path, default=None):
    if not os.path.exists(path):
        return default
    with io.open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    ensure_dir(os.path.dirname(path))
    with io.open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_csv_rows(path, encoding="utf-8"):
    import csv
    with io.open(path, "r", encoding=encoding, newline="") as f:
        return list(csv.DictReader(f))


def write_csv_rows(path, rows, fieldnames):
    import csv
    ensure_dir(os.path.dirname(path))
    with io.open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def cy_escape(s):
    """Cypher 字符串字面量转义。"""
    if s is None:
        return ""
    return str(s).replace("\\", "\\\\").replace("'", "''").replace("\n", " ").replace("\r", " ")

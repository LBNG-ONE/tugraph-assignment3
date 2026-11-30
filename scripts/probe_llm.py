# -*- coding: utf-8 -*-
"""探测 .env 里的 Key 属于哪个 provider，并验证最小可调用性。

只打印脱敏后的 Key（保留末 4 位），不会输出明文。
输出全部 ASCII，避免 Windows GBK 控制台编码问题。
"""
import io
import json
import os
import sys
import urllib.error
import urllib.request

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load_env(path):
    env = {}
    with io.open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return env


def mask(k):
    if not k:
        return "(not set)"
    return k[:3] + "*" * max(0, len(k) - 7) + k[-4:]


def try_chat(label, base_url, api_key, model):
    if not api_key:
        print("  {:<24} skip (no key)".format(label))
        return None
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
        "max_tokens": 16,
        "temperature": 0,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", "Bearer " + api_key)
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            data = json.loads(r.read().decode("utf-8"))
        txt = data["choices"][0]["message"]["content"].strip()
        usage = data.get("usage", {}) or {}
        print("  {:<24} OK    reply='{}'  tokens={}".format(label, txt[:40], usage.get("total_tokens")))
        return {"provider": label, "base_url": base_url, "model": model,
                "ok": True, "reply": txt[:80]}
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", "ignore")[:260].replace("\n", " ")
        print("  {:<24} FAIL  HTTP {}  {}".format(label, e.code, msg))
        return {"provider": label, "model": model, "ok": False, "http": e.code, "msg": msg}
    except Exception as e:
        print("  {:<24} FAIL  {}".format(label, str(e)[:180]))
        return {"provider": label, "model": model, "ok": False, "msg": str(e)[:200]}


def main():
    env = load_env(os.path.join(BASE, ".env"))
    ds_key = env.get("DASHSCOPE_API_KEY", "")
    dp_key = env.get("DEEPSEEK_API_KEY", "")
    print("DASHSCOPE_API_KEY =", mask(ds_key))
    print("DEEPSEEK_API_KEY  =", mask(dp_key))
    print("=== availability test ===")

    results = []
    if dp_key:
        for m in ("deepseek-chat", "deepseek-reasoner"):
            r = try_chat("deepseek/" + m, env.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"), dp_key, m)
            if r:
                results.append(r)
            if r and r.get("ok"):
                break
    if ds_key:
        for m in ("qwen-plus", "qwen-turbo"):
            r = try_chat("dashscope/" + m, env.get("DASHSCOPE_BASE_URL", ""), ds_key, m)
            if r:
                results.append(r)
            if r and r.get("ok"):
                break

    ok = [r for r in results if r.get("ok")]
    print("=== summary ===")
    if not ok:
        print("NO WORKING PROVIDER")
        out = os.path.join(BASE, "data", "llm_probe.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with io.open(out, "w", encoding="utf-8") as f:
            json.dump({"results": results}, f, ensure_ascii=False, indent=2)
        sys.exit(1)

    best = ok[0]
    print("WORKING provider={} model={}".format(best["provider"], best["model"]))
    out = os.path.join(BASE, "data", "llm_probe.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with io.open(out, "w", encoding="utf-8") as f:
        json.dump({"masked_key": mask(dp_key or ds_key), "working": best, "all": results},
                  f, ensure_ascii=False, indent=2)
    print("saved ->", out)


if __name__ == "__main__":
    main()

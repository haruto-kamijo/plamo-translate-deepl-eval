#!/usr/bin/env python3
"""GGUF を llama-server（GPU なし）で動かし、1 文の時間と MLX 版との訳の違いを測る。CPU だけの環境を想定した計測。

  llama-server -m plamo-3-translate-2b-Q4_K_M.gguf --port 8150 -ngl 0 --device none -t 4 -np 1 -c 4096
  uv run python cpu_bench.py 2b 8150 t4

- プロンプトは MLX 版と同じチャットテンプレートで PFML3 を組み、先頭の BOS を外して /completion に渡す（llama.cpp が BOS を足す）
- 調理工程は ctx。追加の物品名・場所名は用語集があれば gloss。調理工程は難しい例 18 文と v1 の正しい文 32 文
- M5 の CPU は一般的なサーバーの CPU より速いので、出る時間は楽観的な見積もり
"""
from __future__ import annotations

import json
import statistics
import sys
import time
import urllib.request

from translate import DATA, RESULTS, SETS, glossary_for, read_rows


def rows() -> list[dict]:
    all_ = read_rows(DATA, SETS)
    names = [r for r in all_ if r["tgt_lang"] == "en"]
    cook = [r for r in all_ if r["set"] == "hard-cook"] + [r for r in all_ if r["set"] == "cook-v1" and not r.get("errors")][:32]
    return names + cook


def main():
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    size, port, label = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    tok = AutoTokenizer.from_pretrained(snapshot_download(f"pfnet/plamo-3-translate-{size}-MLX-4bit", local_files_only=True),
                                        trust_remote_code=True)
    sample = rows()
    glossary = glossary_for("gloss") if any(r["tgt_lang"] == "en" for r in sample) else []
    mlx = {
        cond: {r["id"]: r["out"] for r in read_rows(RESULTS, (f"plamo-{size}-{cond}.jsonl",))}
        for cond in ("ctx", "gloss")
    }
    out = []
    for i, r in enumerate(sample):
        cond = "gloss" if glossary and r["tgt_lang"] == "en" else "ctx"
        kw = {"source_lang": r["src_lang"], "target_lang": r["tgt_lang"], "context": r.get("context")}
        if cond == "gloss":
            kw["glossary"] = [g for g in glossary if g["source"] in r["src"]] or None
        prompt = tok.apply_chat_template([{"role": "user", "content": r["src"]}], add_generation_prompt=True, tokenize=False, **kw)
        prompt = prompt.removeprefix(tok.bos_token)
        body = json.dumps({"prompt": prompt, "n_predict": 512, "temperature": 0, "cache_prompt": False,
                           "stop": ["<|plamo:tag|>", "<|plamo:bos|>"]}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=body, headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=300) as response:
            res = json.load(response)
        ms = round((time.perf_counter() - t0) * 1000)
        text = res["content"].strip()
        reference = mlx[cond].get(r["id"])
        out.append({"id": r["id"], "cond": cond, "out": text, "ms": ms,
                    "same_as_mlx": text == reference.strip() if reference is not None else None,
                    "prompt_tokens": res["timings"]["prompt_n"], "gen_tokens": res["timings"]["predicted_n"]})
        print(f"[{i + 1}] {ms:>6} ms  {r['src'][:30]!r} → {text[:50]!r}", file=sys.stderr)
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"cpu-{size}-{label}.jsonl"
    path.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out), encoding="utf-8")
    for kind in ["en", "ja"]:
        xs = [o for o, r in zip(out, sample) if r["tgt_lang"] == kind]
        if not xs:
            continue
        compared = [o["same_as_mlx"] for o in xs if o["same_as_mlx"] is not None]
        agreement = f"{sum(compared)}/{len(compared)}" if compared else "未比較"
        ms = sorted(o["ms"] for o in xs)
        print(f"{size} {label} {'物品・場所名' if kind == 'en' else '調理工程'}：{len(xs)} 件・中央値 {statistics.median(ms):.0f} ms"
              f"・90% 点 {ms[int(len(ms) * 0.9)]} ms・最大 {ms[-1]} ms・MLX と同じ訳 {agreement}")


if __name__ == "__main__":
    main()

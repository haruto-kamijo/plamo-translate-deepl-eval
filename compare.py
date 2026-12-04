#!/usr/bin/env python3
"""results/*.jsonl を原文ごとに並べ、機械で出せる指標をまとめる。

  uv run python compare.py                 # 指標の表（物品名・場所名の参考訳との一致、1 件あたりの時間）
  uv run python compare.py show hard-cook  # その set の訳を原文ごとに並べて見る（set は items / cook-v1 / hard-cook など）
  uv run python compare.py dump > results/side_by_side.md   # 判定用に全件を並べた Markdown

任意で追加した物品名・場所名の参考訳との一致は、大文字小文字・空白・x と * の違いを無視した完全一致。
"""
from __future__ import annotations

import re
import statistics
import sys

from translate import DATA, RESULTS, SETS, read_rows
SYSTEMS = (["deepl-base", "deepl-ctx", "deepl-gloss"] + [f"plamo-{s}-{c}" for s in ["0.8b", "2b", "8b"] for c in ["base", "ctx", "gloss"]]
           + [f"{s}-ctx-fixed" for s in ["deepl", "plamo-0.8b", "plamo-2b", "plamo-8b"]])  # -fixed は誤字を正解の語で直した文（data/fixed.jsonl）


def load_rows() -> dict[str, dict]:
    return {r["id"]: r for r in read_rows(DATA, (*SETS, "fixed.jsonl"))}


def load_results() -> dict[str, dict[str, dict]]:
    out = {}
    for s in SYSTEMS:
        p = RESULTS / f"{s}.jsonl"
        if p.exists():
            out[s] = {r["id"]: r for r in read_rows(RESULTS, (p.name,))}
    return out


def norm(s: str) -> str:
    s = s.lower().replace("*", "x").replace("×", "x")
    return re.sub(r"[\s\-]+", " ", re.sub(r"\s*([()x])\s*", r"\1", s)).strip(" .")


def group(r: dict) -> str:
    return r["set"] if r["set"].startswith(("hard", "cook")) else r["set"] + "s"


def summary(rows, res):
    groups = sorted({group(r) for r in rows.values()})
    print("| 方式 | " + " | ".join(groups) + " | 物品・場所の参考訳と一致 | 1 件の時間（中央値） |")
    print("|---|" + "---|" * (len(groups) + 2))
    latencies = [r["ms"] for r in read_rows(RESULTS, ("deepl-latency.jsonl",))]
    deepl_median = statistics.median(latencies) if latencies else None
    for s, out in res.items():
        counts = [str(sum(1 for i in out if i in rows and group(rows[i]) == g)) for g in groups]
        ref = [i for i in out if i in rows and rows[i]["set"] in ("item", "place") and rows[i].get("ref")]
        hit = sum(norm(out[i]["out"]) == norm(rows[i]["ref"]) for i in ref)
        ms = [o["ms"] for o in out.values() if o.get("ms") is not None]
        t = statistics.median(ms) if ms else deepl_median if s.startswith("deepl-") else None
        timing = f"{t:.0f} ms" if t is not None else "-"
        print(f"| {s} | " + " | ".join(counts) + f" | {hit}/{len(ref)} | {timing} |")


def show(rows, res, set_: str, md: bool = False):
    for i, r in rows.items():
        if set_ not in (r["set"], "all"):
            continue
        head = f"### {i}（{r.get('context', '')}）" if md else f"== {i} [{r.get('context', '')}]"
        print(head)
        print(f"- 原文：{r['src']!r}")
        if r.get("ref"):
            print(f"- 参考：{r['ref']}")
        if r.get("errors"):
            print("- 誤字：" + ", ".join(f"{e['word']}→{e['correct']}" for e in r["errors"]))
        if r.get("note"):
            print(f"- メモ：{r['note']}")
        for s, out in res.items():
            if i in out:
                print(f"- {s}：{out[i]['out']!r}")
        print()


def main():
    rows, res = load_rows(), load_results()
    if len(sys.argv) > 1 and sys.argv[1] == "show":
        show(rows, res, sys.argv[2])
    elif len(sys.argv) > 1 and sys.argv[1] == "dump":
        show(rows, res, "all", md=True)
    else:
        summary(rows, res)


if __name__ == "__main__":
    main()

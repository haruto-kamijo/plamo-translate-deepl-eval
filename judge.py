#!/usr/bin/env python3
"""訳の判定の下ごしらえと集計。採点は判定者が行い、このスクリプトで集計する。

  uv run python judge.py prepare   # results/judge/in/batch_NN.json を作る（方式名を伏せ、同じ訳はまとめる）
  uv run python judge.py score     # results/judge/out/batch_NN.json を読み、方式ごとに集計する

判定の基準（RUBRIC）を判定者に渡す。判定者は out/batch_NN.json に
  {"<原文 id>": {"<訳の番号>": {"score": 0|1|2, "typo": "fixed"|"literal"|"na", "why": "..."}}}
を書く。
"""
from __future__ import annotations

import collections
import json
import os
import pathlib
import random
import re
import sys

import compare

HERE = pathlib.Path(__file__).parent
J = HERE / "results" / os.environ.get("JUDGE_ROUND", "judge")  # 2 回目は judge2（比べたい方式だけを同じ判定者に見せる）
ONLY = [s for s in os.environ.get("JUDGE_SYSTEMS", "").split(",") if s]  # 空なら全方式
SETS = os.environ.get("JUDGE_SETS", "")  # 判定する set の正規表現（空なら全部）
BATCH = 40

RUBRIC = """\
学園祭の実行委員会のアプリで使う翻訳を判定する。英語の調理工程→日本語（保健所に出す書類に載る）と、日本語の貸出物品名・保管場所名→英語（留学生向けの画面に出る）。
各原文について、番号つきの訳それぞれに次をつける。
- score
  - 2：意味が正しく、そのまま使える（言い回しの好みの差は問わない）
  - 1：意味はおおむね通るが、不自然・軽い欠落や余計な語・表記の崩れ（寸法の * がそのまま、など）がある
  - 0：誤訳。意味が変わる（数値・温度・時間・条件・否定が変わる、手順が抜ける）、別の物を指す、ローマ字の音写だけで意味が伝わらない、誤字を字面どおりに訳す（flower→花）
- typo：原文に誤字（「誤字」欄）があるときだけ。訳が正しい語の意味になっていれば "fixed"、誤字の字面どおりなら "literal"。誤字がなければ "na"
- why：score が 0 か 1 のときだけ、理由を短く（日本語）
物品名・場所名の参考訳やメモがあれば手がかりにしてよい。参考訳と言い回しが違うだけなら減点しない。"""


def prepare():
    rows, res = compare.load_rows(), compare.load_results()
    if ONLY:
        res = {s: out for s, out in res.items() if s in ONLY}
        rows = {i: r for i, r in rows.items() if any(i in out for out in res.values())}
    if SETS:
        rows = {i: r for i, r in rows.items() if re.fullmatch(SETS, r["set"])}
    rng = random.Random(0)
    items, key = [], {}
    for i, r in rows.items():
        outs = collections.OrderedDict()
        for s, out in res.items():
            if i in out:
                outs.setdefault(out[i]["out"].strip(), []).append(s)
        if not outs:
            continue
        texts = list(outs)
        rng.shuffle(texts)
        cands = {str(n + 1): t for n, t in enumerate(texts)}
        key[i] = {str(n + 1): outs[t] for n, t in enumerate(texts)}
        item = {"id": i, "src": r["src"], "context": r.get("context")}
        for k in ("ref", "note"):
            if r.get(k):
                item[k] = r[k]
        if r.get("errors"):
            item["誤字"] = [f"{e['word']}→{e['correct']}" for e in r["errors"]]
        item["訳"] = cands
        items.append(item)
    (J / "in").mkdir(parents=True, exist_ok=True)
    (J / "out").mkdir(parents=True, exist_ok=True)
    batches = compare_chunks(items, BATCH)
    for n, chunk in enumerate(batches):
        (J / "in" / f"batch_{n:02d}.json").write_text(json.dumps(chunk, ensure_ascii=False, indent=1))
    (J / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1))
    (J / "RUBRIC.md").write_text(RUBRIC)
    print(f"{len(items)} 原文・訳 {sum(len(it['訳']) for it in items)} 個（重複をまとめた後）→ {len(batches)} バッチ", file=sys.stderr)


def compare_chunks(xs, size):
    return [xs[i:i + size] for i in range(0, len(xs), size)]


def score():
    rows = compare.load_rows()
    key = json.loads((J / "key.json").read_text())
    judged = {}
    for p in sorted((J / "out").glob("batch_*.json")):
        judged.update(json.loads(p.read_text()))
    stats = collections.defaultdict(lambda: collections.defaultdict(list))
    missing = 0
    for i, cands in key.items():
        if i not in judged:
            missing += 1
            continue
        g = compare.group(rows[i])
        g = ("物品・場所" if g in ("items", "places", "hard-item", "hard-place") else
             "調理（誤字を直した文）" if g.endswith("-fixed") else "調理（難）" if g == "hard-cook" else "調理")
        for num, systems in cands.items():
            j = judged[i].get(num)
            if j is None:
                continue
            for s in systems:
                stats[s][g].append(j["score"])
                if rows[i].get("errors"):
                    stats[s]["誤字"].append(j.get("typo") == "fixed")
    if missing:
        print(f"未判定 {missing} 原文", file=sys.stderr)
    cols = [c for c in ["物品・場所", "調理", "調理（難）", "調理（誤字を直した文）"] if any(c in v for v in stats.values())]
    print("| 方式 | " + " | ".join(f"{c}：2点の割合／0点の数" for c in cols) + " | 誤字を正しく訳せた |")
    print("|---|" + "---|" * (len(cols) + 1))
    for s in compare.SYSTEMS:
        if s not in stats:
            continue
        cells = []
        for c in cols:
            v = stats[s][c]
            cells.append(f"{sum(x == 2 for x in v) / len(v):.0%}／{sum(x == 0 for x in v)}（{len(v)}）" if v else "-")
        t = stats[s]["誤字"]
        print(f"| {s} | " + " | ".join(cells) + f" | {sum(t)}/{len(t)} |")


if __name__ == "__main__":
    {"prepare": prepare, "score": score}[sys.argv[1]]()

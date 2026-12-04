#!/usr/bin/env python3
"""評価データを訳して results/ に書く。DeepL は --run があるときだけ送る。"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import pathlib
import sys
import tempfile
import time
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).parent
DATA, RESULTS = HERE / "data", HERE / "results"
SETS = ("items.jsonl", "cooking.jsonl", "hard.jsonl")
CACHE = HERE / "cache"
DEEPL_URL = "https://api-free.deepl.com/v2/"
DEEPL_LANG = {"ja": "JA", "en": "EN-US"}
CONDITIONS = ("base", "ctx", "gloss")


def read_rows(directory: pathlib.Path, names: tuple[str, ...]) -> list[dict]:
    rows = []
    for name in names:
        path = directory / name
        if path.is_file():
            rows.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return rows


def glossary_for(cond: str) -> list[dict]:
    if cond != "gloss":
        return []
    path = DATA / "glossary.json"
    glossary = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
    if not glossary:
        print("用語集が空か見つからないため、gloss は ctx と同じ条件で訳します。", file=sys.stderr)
    return glossary


def write(name: str, rows: list[dict]) -> None:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"→ {path.relative_to(HERE)}（{len(rows)} 件）", file=sys.stderr)


# ---------------------------------------------------------------- PLaMo 3 Translate（mlx-lm）

def plamo(size: str, cond: str, rows: list[dict], glossary: list[dict]) -> list[dict]:
    from huggingface_hub import snapshot_download
    from mlx_lm import generate, load as mlx_load
    from mlx_lm.sample_utils import make_sampler

    path = snapshot_download(f"pfnet/plamo-3-translate-{size}-MLX-4bit", local_files_only=True)
    model, tok = mlx_load(path, trust_remote_code=True, tokenizer_config={"trust_remote_code": True})
    sampler = make_sampler(temp=0)
    out = []
    for i, r in enumerate(rows):
        kw = {"source_lang": r["src_lang"], "target_lang": r["tgt_lang"]}
        if cond in ("ctx", "gloss"):
            kw["context"] = r.get("context")
        if glossary:
            kw["glossary"] = [g for g in glossary if g["source"] in r["src"]] or None
        prompt = tok.apply_chat_template([{"role": "user", "content": r["src"]}],
                                         add_generation_prompt=True, tokenize=False, **kw)
        t0 = time.perf_counter()
        text = generate(model, tok, prompt=prompt, max_tokens=512, sampler=sampler)
        ms = round((time.perf_counter() - t0) * 1000)
        out.append({"id": r["id"], "out": text, "ms": ms})
        print(f"[{i + 1}/{len(rows)}] {ms:>5} ms  {r['src'][:40]!r} → {text[:60]!r}", file=sys.stderr)
    return out


# ---------------------------------------------------------------- DeepL API Free

def deepl_request(endpoint: str, body: dict) -> dict:
    data = json.dumps(body, ensure_ascii=False, sort_keys=True).encode("utf-8")
    url = DEEPL_URL + endpoint
    digest = hashlib.sha256(url.encode("utf-8") + b"\n" + data).hexdigest()
    path = CACHE / f"{digest}.json"
    CACHE.mkdir(exist_ok=True)
    with (CACHE / ".deepl.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        key = os.environ.get("DEEPL_AUTH_KEY", "").strip()
        if not key:
            sys.exit("DeepL に送るには環境変数 DEEPL_AUTH_KEY を設定してください。")
        req = urllib.request.Request(url, data=data, method="POST", headers={
            "Authorization": f"DeepL-Auth-Key {key}",
            "Content-Type": "application/json",
        })
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=60) as response:
                answer = json.load(response)
        except urllib.error.HTTPError as error:
            sys.exit(f"DeepL {endpoint} の呼び出しに失敗しました（HTTP {error.code}）。")
        except urllib.error.URLError as error:
            sys.exit(f"DeepL {endpoint} に接続できませんでした（{error.reason}）。")
        answer["_latency_ms"] = round((time.perf_counter() - start) * 1000)
        with tempfile.NamedTemporaryFile(dir=CACHE, mode="w", encoding="utf-8", delete=False) as f:
            temp = pathlib.Path(f.name)
            try:
                json.dump(answer, f, ensure_ascii=False)
                f.close()
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
        return answer


def latency_sample(rows: list[dict], n: int = 20) -> list[dict]:
    english = [r for r in rows if r["tgt_lang"] == "en"]
    japanese = [r for r in rows if r["tgt_lang"] == "ja"]
    en_count = min(len(english), max(n // 2, n - len(japanese)))
    return english[:en_count] + japanese[:n - en_count]


def deepl_batches(cond: str, rows: list[dict], use_glossary: bool) -> list[tuple[dict, list[dict]]]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        context = row.get("context") if cond in ("ctx", "gloss") else None
        apply_glossary = use_glossary and (row["src_lang"], row["tgt_lang"]) == ("ja", "en")
        groups.setdefault((row["tgt_lang"], context or None, apply_glossary), []).append(row)
    batches = []
    for (target, context, apply_glossary), group in groups.items():
        for start in range(0, len(group), 50):
            chunk = group[start:start + 50]
            body = {"text": [row["src"] for row in chunk], "target_lang": DEEPL_LANG[target]}
            if context:
                body["context"] = context
            if apply_glossary:
                body["source_lang"] = "JA"
            batches.append((body, chunk))
    return batches


def deepl(cond: str, rows: list[dict], glossary: list[dict], run: bool) -> list[dict] | None:
    if cond == "latency":
        rows = latency_sample(rows)
        batches = [
            ({"text": [row["src"]], "target_lang": DEEPL_LANG[row["tgt_lang"]]}, [row])
            for row in rows
        ]
    else:
        batches = deepl_batches(cond, rows, bool(glossary))
    count = sum(len(row["src"]) for row in rows)
    print(f"DeepL：{len(rows)} 文・{count:,} 文字", file=sys.stderr)
    if not run:
        return None

    glossary_id = None
    if any("source_lang" in body for body, _ in batches):
        entries = "\n".join(f"{entry['source']}\t{entry['target']}" for entry in glossary)
        answer = deepl_request("glossaries", {
            "name": "plamo-translate",
            "source_lang": "ja",
            "target_lang": "en",
            "entries": entries,
            "entries_format": "tsv",
        })
        glossary_id = answer["glossary_id"]
    out = {}
    for body, chunk in batches:
        if "source_lang" in body:
            body["glossary_id"] = glossary_id
        answer = deepl_request("translate", body)
        latency = answer["_latency_ms"]
        for row, translation in zip(chunk, answer["translations"], strict=True):
            result = {"id": row["id"], "out": translation["text"], "ms": latency if cond == "latency" else None}
            if cond != "latency":
                result.update(detected=translation.get("detected_source_language"), batch_ms=latency)
            out[row["id"]] = result
    return [out[row["id"]] for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="engine", required=True)
    plamo_parser = commands.add_parser("plamo")
    plamo_parser.add_argument("size", choices=("0.8b", "2b", "8b"))
    plamo_parser.add_argument("condition", choices=CONDITIONS)
    deepl_parser = commands.add_parser("deepl")
    deepl_parser.add_argument("condition", choices=(*CONDITIONS, "latency"))
    deepl_parser.add_argument("--run", action="store_true")
    for command in (plamo_parser, deepl_parser):
        command.add_argument("--limit", type=int)
        command.add_argument("--fixed", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit には正の整数を指定してください。")
    names = ("fixed.jsonl",) if args.fixed else SETS
    rows = read_rows(DATA, names)[:args.limit]
    glossary = glossary_for(args.condition)
    if args.engine == "plamo":
        out = plamo(args.size, args.condition, rows, glossary)
        name = f"plamo-{args.size}-{args.condition}"
    else:
        out = deepl(args.condition, rows, glossary, args.run)
        name = f"deepl-{args.condition}"
    if out is not None:
        if args.limit is not None:
            name += f"-head{args.limit}"
        if args.fixed:
            name += "-fixed"
        write(name, out)


if __name__ == "__main__":
    main()

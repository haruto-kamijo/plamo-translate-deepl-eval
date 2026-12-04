#!/usr/bin/env python3
"""同梱した評価データの件数を表示する。データの作り直しは不要。"""
from collections import Counter

from translate import DATA, SETS, read_rows


def main() -> None:
    for name in (*SETS, "fixed.jsonl"):
        if not (DATA / name).is_file():
            continue
        rows = read_rows(DATA, (name,))
        counts = Counter(row["set"] for row in rows)
        print(f"{name}（{len(rows)} 文）")
        for group, count in sorted(counts.items()):
            print(f"  {group} {count} 文")


if __name__ == "__main__":
    main()

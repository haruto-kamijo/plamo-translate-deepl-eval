# 【検証】PLaMo 3 Translate と DeepL の翻訳の比較

> [!NOTE]
> このリポジトリは、検証（PoC）で使ったコードとデータです。翻訳のツールやライブラリとして使うためのものではなく、記事の結果を再現・確認するために公開しています。今後の更新や保守は予定していません。

検証の結果と考察は Qiita の記事にまとめています：[Qiita の記事](https://qiita.com/haruto-kamijo/items/a1b31c05d833d64b8438)

## 検証の概要

- 大学祭の実行委員会のアプリを想定し、英語の調理工程を日本語へ、貸出物品名・保管場所名を英語へ訳す品質と時間を比べました。
- PLaMo 3 Translate は 0.8B・2B・8B の MLX 4bit 版を Apple M5 で動かし、DeepL は API Free を使いました。料理名などの文脈や用語集を渡す条件も試しました。
- 調理工程では文脈つきの DeepL が優勢でした。誤字のある 123 文で、Claude の採点が 0 点だった訳は DeepL が 4 件、PLaMo 8B が 17 件でした。
- 正解の語で誤字を直した 123 文では、文脈つきの DeepL・PLaMo 2B・8B はいずれも 0 点が 1 件でした。物品名・場所名では文脈と用語集を使った DeepL の 0 点が最も少なくなりました。
- Apple M5 で CPU だけを使った調理工程 50 文の計測では、GGUF の 2B・4 スレッドで 1 文の中央値が 3.1 秒でした。DeepL の 1 文ずつの計測では中央値が 1,357 ms でした。

数値は元の比較実験の記録です。物品名・場所名のデータと、実験で得た訳・採点結果はこの写しに含めていません。

## 同梱データ

| ファイル | 内容・出典 |
|---|---|
| `data/cooking.jsonl` | `cook-v1` は Claude に作らせた 200 文。正しい文と誤字入りの文の対を含みます。`cook-v2` は Wikibooks Cookbook 由来の 50 文で、各行の `source` に出典があります。 |
| `data/hard.jsonl` | 手で書いた難しい調理工程 `hard-cook` 18 文。 |
| `data/fixed.jsonl` | 誤字のある 123 文を正解の語で直した比較用データ。`orig` に修正前の文があり、Wikibooks 由来の行には `source` があります。 |

調理工程データは作り直し不要です。`python3 build_data.py` で同梱データの内訳を確認できます。

## 実行方法

Python 3.11 以上を使います。MLX での推論は Apple Silicon の Mac が前提です。
PLaMo を試すときは `uv sync` で依存関係を入れ、使うサイズのモデルを Hugging Face から取得します。

```sh
uv sync
# 2B の例。0.8B・8B を試す場合はリポジトリ名の 2b を 0.8b・8b に置き換える
uv run hf download pfnet/plamo-3-translate-2b-MLX-4bit
uv run python translate.py plamo 2b ctx
```

モデル ID は `pfnet/plamo-3-translate-{0.8b,2b,8b}-MLX-4bit` です。翻訳時は取得済みモデルをローカルキャッシュから読みます。
`base` は文脈なし、`ctx` は料理名などの文脈つき、`gloss` は文脈と用語集つきです。用語集が空か見つからないときはその旨を表示し、`ctx` と同じ条件で訳します。
`--limit 5` で先頭の 5 文を試せます。`--fixed` は誤字を直した 123 文を対象にします。翻訳結果は `results/` に書きます。

DeepL だけを試す場合は Python の標準ライブラリで実行できます。

```sh
python3 translate.py deepl ctx
# API Free のキーを環境変数 DEEPL_AUTH_KEY に設定してから実行
python3 translate.py deepl ctx --run
python3 translate.py deepl latency --run
```

`--run` を付けると DeepL に送信します。既定では対象の文数・文字数を表示して終了します。
通常は同じ訳先・文脈の文を最大 50 件ずつ送ります。`latency` は最大 20 文を 1 文ずつ送る計測です。
リクエストの種類と JSON の内容が同じ場合は `cache/` の応答を再利用します。計測結果を再利用した場合は、最初に送ったときの応答時間が表示されます。

```sh
python3 compare.py
python3 compare.py show hard-cook
python3 judge.py prepare
# results/judge/RUBRIC.md に沿って、採点を results/judge/out/batch_NN.json に記入
python3 judge.py score
```

`compare.py` と `judge.py` は全件実行した既定の方式名のファイルを読みます。
`judge.py` の採点 JSON の形式はスクリプト先頭にあります。方式・データを絞るには `JUDGE_SYSTEMS`・`JUDGE_SETS` を使えます。

### CPU だけで計測する

PLaMo 3 Translate に対応した `llama-server` と、同じモデルサイズの GGUF（例 Q4_K_M）を用意します。プロンプトの組み立てに同サイズの MLX 版のトークナイザーを使うので、MLX 版も先に取得してください。MLX の翻訳結果があれば、同じ原文の訳との一致も数えます。

```sh
llama-server -m plamo-3-translate-2b-Q4_K_M.gguf --port 8150 -ngl 0 --device none -t 4 -np 1 -c 4096
# 別のターミナルで実行
uv run python cpu_bench.py 2b 8150 t4
```

### 自分の物品名・場所名を試す

`data/items.jsonl` に 1 行 1 JSON オブジェクトで書きます。`id` は全データで一意にし、`set` は物品名なら `item`、場所名なら `place` とします。`src`・`src_lang`・`tgt_lang` は必須で、`context`・`ref`（参考訳）・`note`（採点メモ）は任意です。ファイルがなければ読み飛ばします。

```jsonl
{"id":"item001","set":"item","src":"折りたたみ椅子","src_lang":"ja","tgt_lang":"en","context":"学園祭の貸出物品","ref":"Folding chair"}
```

`data/glossary.json` には `source`（原語）と `target`（訳語）の組を配列で書きます。

```json
[{"source":"折りたたみ椅子","target":"folding chair"}]
```

PLaMo の `gloss` は原文に現れる語をプロンプトに追加します。DeepL の `gloss --run` は日→英の対象文があるときに API で用語集を作り、その方向の翻訳で使います。

## ライセンス

コードは MIT License です。[LICENSE](LICENSE)

`data/cooking.jsonl` の `cook-v2` の行は CC BY-SA 4.0 です。`data/fixed.jsonl` の `cook-v2-fixed` の行も同じライセンスです。元のレシピの出典は各行の `source` にあり、一部の文は誤字の付与や修正を加えています。[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

モデルは同梱していません。入手・利用・再配布の前に、配布元で PLaMo Community License の条件を確認してください。[2B モデルカード](https://huggingface.co/pfnet/plamo-3-translate-2b-MLX-4bit)

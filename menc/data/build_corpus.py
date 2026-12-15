# -*- coding: utf-8 -*-
r"""
Сборка текстового корпуса из parquet-файлов Википедии.

Вход: папка с parquet (wikimedia/wikipedia с HuggingFace, колонка text).
Выход: один текстовый файл, ОДИН АБЗАЦ НА СТРОКУ. Абзац Википедии — ~500
символов, это как раз ~128 токенов для MLM; статья целиком (10 тыс.
символов) в контекст не влезает. Короткие строки (заголовки, пункты
списков) выбрасываются.

Файлы читаются батчами (iter_batches): один parquet распаковывается в
~2.5 ГБ текста, все разом в память не влезут.

Запуск:
    python -m menc.data.build_corpus data\raw\wikipedia\20231101.ru data\processed\corpus\wiki_ru.txt
    python -m menc.data.build_corpus data\raw\wikipedia\20231101.en data\processed\corpus\wiki_en.txt

Википедия: CC-BY-SA 4.0.
"""

import argparse
import glob
import os
import time

import pyarrow.parquet as pq

MIN_CHARS = 40   # короче — заголовок раздела или пункт списка, не текст


def paragraphs(article: str):
    """Абзацы статьи длиннее MIN_CHARS, без лишних пробелов."""
    for line in article.split("\n"):
        line = " ".join(line.split())
        if len(line) >= MIN_CHARS:
            yield line


def main() -> None:
    parser = argparse.ArgumentParser(description="parquet Википедии -> текст, абзац на строку")
    parser.add_argument("src_dir", help="папка с *.parquet")
    parser.add_argument("out", help="выходной .txt")
    parser.add_argument("--max-files", type=int, default=None, help="взять только первые N файлов")
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.src_dir, "*.parquet")))[: args.max_files]
    if not files:
        raise SystemExit(f"нет parquet в {args.src_dir}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    started = time.time()
    articles = lines = chars = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for i, path in enumerate(files, 1):
            reader = pq.ParquetFile(path)
            for batch in reader.iter_batches(batch_size=2000, columns=["text"]):
                for article in batch.column("text").to_pylist():
                    articles += 1
                    for line in paragraphs(article):
                        out.write(line + "\n")
                        lines += 1
                        chars += len(line)
            print(f"  [{i}/{len(files)}] {os.path.basename(path)}: статей {articles:,}, "
                  f"строк {lines:,}, {chars / 1e9:.2f} млрд символов, {time.time() - started:.0f} с",
                  flush=True)

    size = os.path.getsize(args.out) / 2**30
    print(f"\nготово: статей {articles:,}, строк {lines:,}, {chars / 1e9:.2f} млрд символов, "
          f"{size:.1f} ГБ на диске, {(time.time() - started) / 60:.1f} мин\n-> {args.out}")


if __name__ == "__main__":
    main()

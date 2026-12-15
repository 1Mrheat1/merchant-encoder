# -*- coding: utf-8 -*-
r"""
Корпус для MLM: текст -> плоский поток номеров токенов (uint16) на диске.

Токенизировать 10 ГБ на лету на каждой эпохе расточительно — делаем один
раз. Абзацы разделяются [SEP]; обучающий пример — любое окно из L токенов
подряд (в цикле MLM). uint16 хватает: словарь 32 000 < 65 536, 2 байта на
токен, ~1.6 млрд токенов -> ~3.2 ГБ, читается через memmap.

Выход в --out: tokens.bin (uint16, подряд), meta.json (число токенов,
источники). Токенизация — батчами по 10 тыс. строк, tokenizers работает
многопоточно.

Запуск (из корня, из venv; ~15–25 мин):
    python -m menc.mlm_prepare --out data\processed\mlm data\processed\corpus\wiki_ru.txt data\processed\corpus\wiki_en.txt
"""

import argparse
import json
import os
import time

import numpy as np
from tokenizers import Tokenizer

TOKENIZER = os.path.join("runs", "tokenizer", "bpe32k.json")
BATCH_LINES = 10_000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help="текстовые файлы, абзац на строку")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-lines", type=int, default=None, help="взять только первые N строк каждого файла (проба)")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    tok = Tokenizer.from_file(TOKENIZER)
    sep = tok.token_to_id("[SEP]")
    assert tok.get_vocab_size() < 65536, "словарь не влезает в uint16"

    started = time.time()
    total = 0
    per_file = {}
    out_path = os.path.join(args.out, "tokens.bin")
    with open(out_path, "wb") as out:
        for path in args.files:
            file_tokens = lines = 0
            batch = []

            def flush():
                nonlocal file_tokens
                encoded = tok.encode_batch(batch)
                ids = []
                for e in encoded:
                    ids.extend(e.ids)
                    ids.append(sep)
                np.asarray(ids, dtype=np.uint16).tofile(out)
                file_tokens += len(ids)
                batch.clear()

            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    batch.append(line)
                    lines += 1
                    if len(batch) >= BATCH_LINES:
                        flush()
                        if lines % 1_000_000 == 0:
                            print(f"  {os.path.basename(path)}: {lines:,} строк, {file_tokens / 1e6:.0f} млн токенов, "
                                  f"{time.time() - started:.0f} с", flush=True)
                    if args.max_lines and lines >= args.max_lines:
                        break
                if batch:
                    flush()
            per_file[os.path.basename(path)] = {"lines": lines, "tokens": file_tokens}
            total += file_tokens
            print(f"{os.path.basename(path)}: {lines:,} строк -> {file_tokens / 1e6:.0f} млн токенов "
                  f"({file_tokens / max(lines, 1):.0f} на абзац)", flush=True)

    meta = {"tokens": total, "dtype": "uint16", "sep_id": sep, "files": per_file}
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"\nвсего {total / 1e9:.2f} млрд токенов, {os.path.getsize(out_path) / 2**30:.1f} ГБ, "
          f"{(time.time() - started) / 60:.1f} мин -> {out_path}")


if __name__ == "__main__":
    main()

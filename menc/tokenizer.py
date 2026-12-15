# -*- coding: utf-8 -*-
r"""
Токенизатор: обучение словаря подслов (BPE) и загрузка готового.

Словарь учится на смеси: выборка из Википедии (ru + немного en) и ВСЕ
банковские варианты OSM — чтобы транслит (apteka, moskva, pyaterochka)
попал в словарь целыми токенами, из одной Википедии их бы не было.

Цепочка обработки строки:
  normalizer   NFKC, нижний регистр, ё -> е
  pre-tokenizer пробелы и пунктуация отдельно, цифры по одной
  model        BPE, vocab_size токенов
Спецтокены: [PAD]=0 (совпадает с EncoderConfig.pad_id), [UNK], [CLS], [SEP], [MASK].

Запуск:
    python -m menc.tokenizer train --out runs\tokenizer\bpe24k.json --vocab 24000
    python -m menc.tokenizer show runs\tokenizer\bpe24k.json
"""

import argparse
import os
import random
import time

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
CORPUS_DIR = os.path.join("data", "processed", "corpus")
OSM_VARIANTS = os.path.join("data", "processed", "osm_variants.csv")

# Слова для проверки словаря глазами: как они режутся.
PROBE = ["пятерочка", "pyaterochka", "apteka 36.6 moscow rus", "ooo romashka", "стоматология улыбка",
         "магазин обуви", "вейп шоп", "yandex go*trip", "strahovanie", "strakhovanie",
         "magnit 4521", "wildberries", "kofeynya", "shaurma"]


def build_tokenizer(vocab_size: int) -> tuple[Tokenizer, trainers.BpeTrainer]:
    """Пустой токенизатор с настроенной цепочкой + тренер для него."""
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.normalizer = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.Lowercase(),
        normalizers.Replace("ё", "е"),
    ])
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Whitespace(),          # слова и знаки препинания — отдельно
        pre_tokenizers.Digits(individual_digits=True),   # каждая цифра — свой токен
    ])
    tok.decoder = decoders.BPEDecoder()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,   # получают номера 0..4 в этом порядке
        show_progress=True,
    )
    return tok, trainer


def sample_lines(path: str, max_bytes: int, rng: random.Random):
    """
    Случайная выборка строк из большого файла примерно на max_bytes.
    Файл читается целиком один раз, берётся каждая строка с вероятностью
    max_bytes / размер файла — без загрузки файла в память.
    """
    size = os.path.getsize(path)
    keep = min(1.0, max_bytes / size)
    with open(path, encoding="utf-8") as f:
        for line in f:
            if rng.random() < keep:
                yield line.rstrip("\n")


def osm_lines(path: str):
    """Колонка text из osm_variants.csv — без строк датасета измерителя (правило проекта)."""
    import csv
    from menc.cv import dataset_texts
    forbidden = dataset_texts()
    skipped = 0
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["text"] in forbidden:
                skipped += 1
                continue
            yield row["text"]
    print(f"строк датасета исключено из обучения словаря: {skipped:,}")


def training_text(rng: random.Random, ru_mb: int, en_mb: int):
    """Смесь: выборка Википедии + все банковские варианты."""
    yield from sample_lines(os.path.join(CORPUS_DIR, "wiki_ru.txt"), ru_mb * 2**20, rng)
    yield from sample_lines(os.path.join(CORPUS_DIR, "wiki_en.txt"), en_mb * 2**20, rng)
    yield from osm_lines(OSM_VARIANTS)


def show(tok: Tokenizer) -> None:
    print(f"словарь: {tok.get_vocab_size():,} токенов; "
          f"{', '.join(f'{t}={tok.token_to_id(t)}' for t in SPECIAL_TOKENS)}")
    for text in PROBE:
        enc = tok.encode(text)
        print(f"  {text:<26} -> {' | '.join(enc.tokens)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_train = sub.add_parser("train", help="обучить словарь")
    p_train.add_argument("--out", required=True, help="куда сохранить tokenizer.json")
    p_train.add_argument("--vocab", type=int, default=24000)
    p_train.add_argument("--ru-mb", type=int, default=400, help="сколько МБ wiki_ru взять")
    p_train.add_argument("--en-mb", type=int, default=100)
    p_train.add_argument("--seed", type=int, default=42)
    p_show = sub.add_parser("show", help="показать, как режутся контрольные слова")
    p_show.add_argument("path")
    args = parser.parse_args()

    if args.cmd == "show":
        show(Tokenizer.from_file(args.path))
        return

    rng = random.Random(args.seed)
    tok, trainer = build_tokenizer(args.vocab)
    started = time.time()
    tok.train_from_iterator(training_text(rng, args.ru_mb, args.en_mb), trainer)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tok.save(args.out)
    print(f"\nобучено за {(time.time() - started) / 60:.1f} мин -> {args.out}")
    show(tok)


if __name__ == "__main__":
    main()

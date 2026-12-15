# -*- coding: utf-8 -*-
r"""
Шаблоны банковских строк: из названия с карты — варианты, какими оно
приходит в уведомлении.

Что видно в датасете (1191 латинская строка): префиксы формы собственности
(ooo 181, ip 21, ao), хвосты города (moscow 220, moskva 104, rus 99, spb 35),
номера точек (magnit 4521, apteka 77 — 5% строк), домены (.ru — 65),
изредка * и . вместо пробела; 12% строк — кириллицей (Т-Банк).

    variants("ООО «Ромашка»", rng, n=6)
    -> ['romashka', 'ooo romashka moscow rus', 'ромашка', 'romashka 4512', ...]

Запуск — размножить пары OSM:
    python -m menc.data.bank_templates data\processed\osm_pairs_russia.csv data\processed\osm_variants.csv --per-name 6
"""

import argparse
import csv
import random
import re
import time
from collections import Counter

from menc.data.translit import random_transliterate, transliterate

# Формы собственности: в OSM-названии их вырезаем, в вариант добавляем случайно.
_LEGAL_FORMS = r"(ооо|ип|ао|зао|оао|пао|гуп|муп|гбу|мбу|ooo|ip|ao|zao|oao|pao|gup|mup)"
_LEGAL_RE = re.compile(rf"\b{_LEGAL_FORMS}\b\.?", re.IGNORECASE)
_QUOTES_RE = re.compile(r"[«»\"'“”„]")
_JUNK_RE = re.compile(r"[^\w\s\-.&*]", re.UNICODE)     # всё, кроме букв, цифр, пробела, - . & *

# Веса — по частотам в датасете: ooo 181, ip 21, ao ~5, gup 1 на 1191 строку.
PREFIXES = ["", "ooo", "ip", "ao", "gup"]
PREFIX_WEIGHTS = [70, 18, 8, 3, 1]
# Хвост города есть примерно у 40% строк.
SUFFIXES = ["", "moscow", "moskva", "moscow rus", "spb", "rus", "g moskva",
            "sankt-peterburg", "kazan", "ekaterinburg", "novosibirsk"]
SUFFIX_WEIGHTS = [60, 10, 8, 8, 4, 4, 2, 1, 1, 1, 1]


def clean_name(name: str) -> str:
    """
    Название с карты -> «ядро» без формы собственности, кавычек и мусора.
    'ООО «Ромашка»' -> 'ромашка'; 'Магазин "Продукты" №5' -> 'магазин продукты 5'
    """
    text = _QUOTES_RE.sub(" ", name.lower())
    text = _LEGAL_RE.sub(" ", text)
    text = text.replace("№", " ").replace("ё", "е")
    text = _JUNK_RE.sub(" ", text)
    return " ".join(text.split())


def variants(name: str, rng: random.Random, n: int = 6) -> list[str]:
    """
    n разных строк «как в SMS» из одного названия. Первая — всегда чистая
    транслитерация системой bank (детерминированная), остальные случайные.
    """
    core = clean_name(name)
    if not core:
        return []
    out = [transliterate(core, "bank")]

    attempts = 0
    while len(out) < n and attempts < n * 5:
        attempts += 1
        # 1) кириллица как есть (Т-Банк пишет по-русски и без города) — 15%
        if rng.random() < 0.15:
            text = core if rng.random() < 0.8 else f"{core} {rng.randint(1, 999)}"
            if text not in out:
                out.append(text)
            continue

        # 2) транслит случайной системой + префикс формы собственности
        base = random_transliterate(core, rng)
        parts = [rng.choices(PREFIXES, PREFIX_WEIGHTS)[0], base]

        # 3) номер точки
        if rng.random() < 0.10:
            parts.append(str(rng.randint(1, 9999)))

        # 4) хвост города
        parts.append(rng.choices(SUFFIXES, SUFFIX_WEIGHTS)[0])

        text = " ".join(p for p in parts if p)

        # 5) домен — только для короткого латинского названия без пробелов
        if rng.random() < 0.05 and " " not in base and base.isascii():
            text = base + ".ru"

        # 6) изредка разделители, как yandex go*trip
        if rng.random() < 0.05 and " " in text:
            text = text.replace(" ", rng.choice(["*", "."]), 1)

        # 7) обрезка длинных строк — банки режут поле мерчанта
        if rng.random() < 0.05 and len(text) > 22:
            text = text[:22].rstrip()

        if text not in out:
            out.append(text)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="размножить пары name,category банковскими шаблонами")
    parser.add_argument("src", help="CSV name,category (из osm_classes)")
    parser.add_argument("out", help="CSV text,category,source")
    parser.add_argument("--per-name", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    started = time.time()
    names = written = 0
    per_class = Counter()
    with open(args.src, encoding="utf-8", newline="") as src, \
         open(args.out, "w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["text", "category", "source"])
        for row in csv.DictReader(src):
            names += 1
            for text in variants(row["name"], rng, args.per_name):
                writer.writerow([text, row["category"], row["name"]])
                written += 1
                per_class[row["category"]] += 1
    print(f"названий: {names:,} -> строк: {written:,} ({written / max(names, 1):.1f} на название), "
          f"{time.time() - started:.0f} с\n-> {args.out}")


if __name__ == "__main__":
    main()

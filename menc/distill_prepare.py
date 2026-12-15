# -*- coding: utf-8 -*-
r"""
Подготовка дистилляции: корпус строк + векторы учителя (e5), посчитанные один раз.

Корпус: все банковские строки OSM (osm_variants.csv) + короткие фрагменты
Википедии (первое предложение абзаца, 20–200 символов) — минус строки
датасета оценки (иначе ученик видел бы проверочные строки).

Выход в каталоге --out:
    texts.txt     строка на строку, порядок фиксирован
    teacher.npy   float16 [N, 768] — вектор учителя для строки с тем же номером
    meta.json     размеры и источники

Учитель заморожен, его ответы — константы; считать их каждую эпоху
(e5 в 7 раз тяжелее ученика) расточительно. float16: для косинусной
потери хватает, файл вдвое меньше.

Запуск (из корня, из venv, ~15 мин на GPU; с заголовками ~25 мин):
    python -m menc.distill_prepare --out data\processed\distill
    python -m menc.distill_prepare --out data\processed\distill_v2 --titles data\raw\wikipedia\20231101.ru data\raw\wikipedia\20231101.en
"""

import argparse
import csv
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch

from menc.cv import dataset_texts
from menc.encoders import load_encoder
from menc.train_utils import Progress

CORPUS_DIR = os.path.join("data", "processed", "corpus")
OSM_VARIANTS = os.path.join("data", "processed", "osm_variants.csv")


def wiki_fragments(path: str, count: int, rng: random.Random, min_chars=20, max_chars=200):
    """
    count коротких фрагментов из файла «абзац на строку»: первое предложение
    абзаца. Абзацы берутся случайно по всему файлу (вероятностная выборка
    с запасом ×1.5 — часть отсеется по длине).
    """
    size = os.path.getsize(path)
    approx_lines = size / 360          # средняя строка ~360 байт (замер на wiki_ru)
    keep = min(1.0, 1.5 * count / approx_lines)
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if rng.random() >= keep:
                continue
            sentence = line.split(". ")[0].strip()
            if min_chars <= len(sentence) <= max_chars:
                out.append(sentence.lower())
                if len(out) >= count:
                    break
    return out


def wiki_titles(parquet_dir: str, min_chars=3, max_chars=60) -> list[str]:
    """
    Заголовки всех статей — имена брендов, компаний, мест, людей: netflix,
    кинопоиск, wildberries, мосбилет. Ровно то знание мира, которого нет
    на карте OSM. Убираем уточнения в скобках: «Карo (сеть кинотеатров)» -> «карo».
    """
    import glob
    import pyarrow.parquet as pq
    out = []
    for path in sorted(glob.glob(os.path.join(parquet_dir, "*.parquet"))):
        for title in pq.read_table(path, columns=["title"]).column("title").to_pylist():
            title = title.split(" (")[0].strip().lower()
            if min_chars <= len(title) <= max_chars:
                out.append(title)
    return out


def build_texts(ru: int, en: int, seed: int, titles_dirs: list[str]) -> tuple[list[str], dict]:
    rng = random.Random(seed)
    forbidden = dataset_texts()

    with open(OSM_VARIANTS, encoding="utf-8", newline="") as f:
        osm = [row["text"] for row in csv.DictReader(f)]
    wiki_ru = wiki_fragments(os.path.join(CORPUS_DIR, "wiki_ru.txt"), ru, rng)
    wiki_en = wiki_fragments(os.path.join(CORPUS_DIR, "wiki_en.txt"), en, rng)
    titles = [t for d in titles_dirs for t in wiki_titles(d)]

    texts, seen, dropped = [], set(), 0
    for text in osm + wiki_ru + wiki_en + titles:
        if text in forbidden:
            dropped += 1
            continue
        if text in seen:
            continue
        seen.add(text)
        texts.append(text)
    rng.shuffle(texts)     # перемешать источники: батчи не должны быть «только OSM» или «только wiki»
    meta = {"osm": len(osm), "wiki_ru": len(wiki_ru), "wiki_en": len(wiki_en), "titles": len(titles),
            "dropped_dataset": dropped, "total": len(texts)}
    return texts, meta


@torch.no_grad()
def teacher_vectors(texts: list[str], out_path: str, batch: int = 512) -> None:
    device = torch.device("cuda")
    teacher = load_encoder("e5:contrastive").to(device).eval()
    dim = teacher.embed_dim
    # Пишем сразу в файл на диске: 3 млн × 768 × 2 байта = 4.6 ГБ, в память не нужно.
    vectors = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=(len(texts), dim))
    steps = (len(texts) + batch - 1) // batch
    progress = Progress(steps, every=200)
    for i in range(steps):
        chunk = texts[i * batch:(i + 1) * batch]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = teacher.encode(chunk)
        vectors[i * batch:i * batch + len(chunk)] = v.float().cpu().numpy().astype(np.float16)
        progress.update(i + 1, loss=0.0)
    vectors.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--wiki-ru", type=int, default=1_000_000)
    parser.add_argument("--wiki-en", type=int, default=300_000)
    parser.add_argument("--titles", nargs="*", default=[], metavar="PARQUET_DIR",
                        help="папки parquet Википедии, чьи заголовки статей добавить в корпус")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    started = time.time()
    texts, meta = build_texts(args.wiki_ru, args.wiki_en, args.seed, args.titles)
    print(f"корпус: {meta}  ({time.time() - started:.0f} с)")
    with open(os.path.join(args.out, "texts.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(texts) + "\n")

    teacher_vectors(texts, os.path.join(args.out, "teacher.npy"))
    meta["dim"] = 768
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"готово за {(time.time() - started) / 60:.1f} мин -> {args.out}")


if __name__ == "__main__":
    main()

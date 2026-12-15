# -*- coding: utf-8 -*-
r"""
Отображение типов OSM на 18 классов трат и сборка пар «название → класс».

Таблица — osm_classes.csv рядом с этим файлом (key,value,category).
Строка со значением '*' означает «любое значение этого ключа»
(healthcare,*,Медицинские услуги). Что в таблице не найдено — отбрасывается.

Запуск (из корня проекта, из venv):
    python -m menc.data.osm_classes data\processed\osm_cfo.csv data\processed\osm_pairs_cfo.csv
"""

import argparse
import csv
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE_PATH = os.path.join(HERE, "osm_classes.csv")


class ClassTable:
    """
    Таблица тегов -> класс, загруженная в два словаря:
      exact: (key, value) -> category      обычные строки
      any:   key -> category               строки с value='*'
    Точное совпадение имеет приоритет над '*'.
    """

    def __init__(self, path: str = TABLE_PATH):
        self.exact: dict[tuple[str, str], str] = {}
        self.any: dict[str, str] = {}
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                key, value, category = row["key"], row["value"], row["category"]
                if value == "*":
                    self.any[key] = category
                else:
                    self.exact[(key, value)] = category
        self.categories = sorted(set(self.exact.values()) | set(self.any.values()))

    def category_of(self, key: str, value: str) -> str | None:
        return self.exact.get((key, value)) or self.any.get(key)


def normalize_name(name: str) -> str:
    """Нижний регистр, ё -> е, лишние пробелы. Для дедупликации пар."""
    return " ".join(name.lower().replace("ё", "е").split())


def main() -> None:
    parser = argparse.ArgumentParser(description="name,key,value -> name,category по таблице классов")
    parser.add_argument("src", help="CSV из osm_extract (name,key,value)")
    parser.add_argument("out", help="куда писать пары name,category")
    args = parser.parse_args()

    table = ClassTable()
    seen: set[tuple[str, str]] = set()   # (нормализованное имя, класс) — чтобы не писать дубли
    per_class = Counter()
    total = covered = 0

    with open(args.src, encoding="utf-8", newline="") as src, \
         open(args.out, "w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["name", "category"])
        for row in csv.DictReader(src):
            total += 1
            category = table.category_of(row["key"], row["value"])
            if category is None:
                continue
            covered += 1
            name = normalize_name(row["name"])
            if not name or (name, category) in seen:
                continue
            seen.add((name, category))
            writer.writerow([name, category])
            per_class[category] += 1

    print(f"строк: {total:,}; покрыто таблицей: {covered:,} ({covered / total:.0%}); "
          f"уникальных пар записано: {len(seen):,}; классов: {len(per_class)}")
    print(f"-> {args.out}\n")
    for category, count in per_class.most_common():
        print(f"  {count:>7,}  {category}")
    missing = set(table.categories) - set(per_class)
    if missing:
        print(f"\nклассы без единой пары: {', '.join(sorted(missing))}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
r"""
Извлечение пар «название → тип объекта» из выгрузки OpenStreetMap (.osm.pbf).

Выход — CSV с колонками name, key, value: «Десяточка, shop, supermarket».
Классы (18 категорий трат) сюда НЕ подставляются: отображение тегов на
классы — отдельная таблица, и при её правке 4 ГБ перечитывать незачем.

Запуск (из корня проекта, из venv):
    python -m menc.data.osm_extract data\raw\central-fed-district-latest.osm.pbf data\processed\osm_cfo.csv

Данные: © участники OpenStreetMap, лицензия ODbL.
"""

import argparse
import csv
import os
import time
from collections import Counter

import osmium

# Ключи OSM, которые описывают тип объекта. Порядок важен: у объекта может
# быть несколько (магазин при заправке: amenity=fuel + shop=convenience),
# берём первый найденный.
TYPE_KEYS = ("shop", "amenity", "office", "leisure", "healthcare", "tourism")


def iter_named_objects(pbf_path: str):
    """
    Проходит файл потоком и отдаёт объекты, у которых есть тег name.

    Фильтр по name работает на стороне C++: из ~100 млн объектов в Python
    поднимается только ~1%, остальные отбрасываются до вызова нашего кода.
    Геометрия не собирается (locations выключены) — нужны только теги.
    """
    processor = osmium.FileProcessor(pbf_path).with_filter(osmium.filter.KeyFilter("name"))
    for obj in processor:
        yield obj


def object_type(tags) -> tuple[str, str] | None:
    """
    (ключ, значение) типа объекта по TYPE_KEYS или None, если типа нет.

    Значение 'yes' отбрасывается: shop=yes значит «какой-то магазин»,
    в класс это не отобразить.
    """
    for key in TYPE_KEYS:
        value = tags.get(key)
        if value and value != "yes":
            return key, value
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="пары name -> тип из .osm.pbf в CSV")
    parser.add_argument("pbf", help="выгрузка OSM, файл .osm.pbf")
    parser.add_argument("out", help="куда писать CSV")
    parser.add_argument("--top", type=int, default=30, help="сколько частых типов показать в сводке")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    started = time.time()
    seen = 0            # объектов с name
    written = 0         # из них с типом — записано строк
    types = Counter()   # частота каждого key=value, для составления таблицы классов

    with open(args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "key", "value"])
        for obj in iter_named_objects(args.pbf):
            seen += 1
            typed = object_type(obj.tags)
            if typed is None:
                continue
            key, value = typed
            writer.writerow([obj.tags["name"], key, value])
            written += 1
            types[f"{key}={value}"] += 1

    print(f"объектов с name: {seen:,}; с типом (записано): {written:,}; "
          f"разных типов: {len(types):,}; {time.time() - started:.0f} с")
    print(f"-> {args.out}\n")
    print(f"топ-{args.top} типов:")
    for label, count in types.most_common(args.top):
        print(f"  {count:>8,}  {label}")


if __name__ == "__main__":
    main()

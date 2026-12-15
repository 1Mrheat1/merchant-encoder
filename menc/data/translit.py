# -*- coding: utf-8 -*-
"""
Транслитерация кириллицы — так, как это делают банки, а не ГОСТ.

По 1191 латинской строке dataset_full.xlsx: х -> h (strahovanie), ц -> c
(centr), ы -> y, но в окончаниях -iy/-ih (semeyniy, nalichnih), ь/ъ
выбрасываются, ё -> e. При этом встречаются и ts, и kh, и j для ж —
единой системы нет. Поэтому таблиц несколько, и генератор выбирает
случайную: модель должна считать strahovanie и strakhovanie одним словом.

    transliterate("Пятёрочка", "bank")   -> "pyaterochka"
    transliterate("Страхование", "gost") -> "strakhovanie"
"""

import random

# Общая основа — буквы, которые во всех системах пишутся одинаково.
_BASE = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "з": "z", "и": "i", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o",
    "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "ч": "ch",
    "ш": "sh", "э": "e", "ь": "", "ъ": "",
}

# Системы отличаются только спорными буквами.
SYSTEMS = {
    # как в датасете чаще всего
    "bank":   {**_BASE, "ж": "zh", "х": "h",  "ц": "c",  "щ": "sh",   "й": "y", "ы": "y", "ю": "yu", "я": "ya"},
    # загранпаспорт / ICAO
    "gost":   {**_BASE, "ж": "zh", "х": "kh", "ц": "ts", "щ": "shch", "й": "i", "ы": "y", "ю": "iu", "я": "ia"},
    # «народный» вариант: j для ж, sch для щ
    "simple": {**_BASE, "ж": "j",  "х": "h",  "ц": "ts", "щ": "sch",  "й": "j", "ы": "i", "ю": "yu", "я": "ya"},
}

# Окончания, которые банки пишут по-своему: -ый/-ий -> -iy, -ых/-их -> -ih,
# -ая -> -aya уже получается из таблицы. Применяются до побуквенной замены.
_ENDINGS = [("ый", "iy"), ("ий", "iy"), ("ых", "ih"), ("их", "ih")]


def transliterate(text: str, system: str = "bank") -> str:
    """Кириллица -> латиница по выбранной системе; остальные символы как есть."""
    table = SYSTEMS[system]
    words = []
    for word in text.lower().split():
        for cyr, lat in _ENDINGS:
            if word.endswith(cyr):
                word = word[: -len(cyr)] + lat
                break
        words.append("".join(table.get(ch, ch) for ch in word))
    return " ".join(words)


def random_transliterate(text: str, rng: random.Random) -> str:
    """Случайная система с весами: bank чаще, потому что так пишут чаще."""
    system = rng.choices(["bank", "gost", "simple"], weights=[6, 2, 2])[0]
    return transliterate(text, system)

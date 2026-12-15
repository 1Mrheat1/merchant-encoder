# -*- coding: utf-8 -*-
r"""Глазами: что генератор делает из настоящих OSM-названий. Запуск: venv\Scripts\python.exe -m tests.check_templates"""
import random
from menc.data.bank_templates import clean_name, variants

rng = random.Random(0)
for name in ['ООО «Ромашка»', 'Пятёрочка', 'Магазин "Продукты" №5', 'Стоматология Улыбка',
             'Cofix', 'Красное&Белое', 'ИП Иванова Т.В.', 'Детский сад Солнышко', 'Кафе']:
    print(f"{name!r:<28} ядро: {clean_name(name)!r}")
    for v in variants(name, rng, 6):
        print(f"      {v}")

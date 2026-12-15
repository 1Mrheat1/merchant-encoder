# -*- coding: utf-8 -*-
r"""
Калибровка уверенности: насколько честно «0.9» модели значит «права в 90%».

Вход — дамп предсказаний кросс-валидации (menc.cv --dump-predictions) с
колонками p_<класс>: каждая строка предсказана моделью, которая её не видела,
поэтому это правильные данные для калибровки.

Что считается:
  1. Диаграмма надёжности: корзины по уверенности, в каждой — средняя
     уверенность и фактическая доля верных. ECE — взвешенное расхождение.
  2. Temperature scaling: p = softmax(log p / T). Один параметр T подбирается
     минимизацией перекрёстной энтропии. Класс не меняется (argmax тот же),
     меняется только честность уверенности. T > 1 — модель была самоуверенна.
     Честная оценка: T подбирается на 4 фолдах, проверяется на 5-м (по кругу);
     итоговый T — на всех строках.
  3. Таблица порог -> точность среди строк с conf >= порог -> покрытие (доля
     таких строк): по ней выбираются пороги ревью и псевдоразметки.

Запуск (из корня, из venv):
    python -m menc.calibrate runs\cv\clean_predictions.csv
    python -m menc.calibrate runs\cv\clean_predictions.csv --compare runs\cv\e5_predictions.csv --save runs\contr_clean\export\calibration.json
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]


def load(path: str):
    df = pd.read_csv(path)
    classes = [c[2:] for c in df.columns if c.startswith("p_")]
    if not classes:
        raise SystemExit(f"в {path} нет колонок p_<класс> — дамп сделан старым cv.py, перезапустите измеритель")
    log_p = np.log(np.clip(df[[f"p_{c}" for c in classes]].to_numpy(), 1e-12, 1.0))
    truth = np.array([classes.index(t) for t in df["true"]])
    return df, classes, log_p, truth


def nll(log_p: np.ndarray, truth: np.ndarray, T: float) -> float:
    """Средняя перекрёстная энтропия после деления логитов на T."""
    return -log_softmax(log_p / T, axis=1)[np.arange(len(truth)), truth].mean()


def fit_temperature(log_p: np.ndarray, truth: np.ndarray) -> float:
    return minimize_scalar(lambda T: nll(log_p, truth, T), bounds=(0.2, 10.0), method="bounded").x


def ece(conf: np.ndarray, ok: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - ok[m].mean())
    return total


def reliability(conf: np.ndarray, ok: np.ndarray, bins: int = 10) -> None:
    edges = np.linspace(0, 1, bins + 1)
    print(f"    {'корзина':<12}{'n':>5}{'уверенность':>13}{'точность':>10}   расхождение")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            bar = "#" * int(round(20 * ok[m].mean()))
            print(f"    {lo:.1f}–{hi:.1f}    {m.sum():>5}{conf[m].mean():>13.3f}{ok[m].mean():>10.3f}   "
                  f"{conf[m].mean() - ok[m].mean():+.3f}  {bar}")


def thresholds_table(conf: np.ndarray, ok: np.ndarray) -> list[dict]:
    rows = []
    print(f"    {'порог':>6}{'покрытие':>10}{'точность':>10}")
    for t in THRESHOLDS:
        m = conf >= t
        cov, acc = m.mean(), (ok[m].mean() if m.any() else float("nan"))
        rows.append({"threshold": t, "coverage": float(cov), "precision": float(acc)})
        print(f"    {t:>6.2f}{100 * cov:>9.1f}%{100 * acc:>9.1f}%")
    return rows


def analyse(path: str) -> dict:
    df, classes, log_p, truth = load(path)
    conf_raw = softmax(log_p, axis=1).max(1)
    ok = (log_p.argmax(1) == truth)
    print(f"\n=== {path}: {len(df)} строк, точность {100 * ok.mean():.1f}%")

    # Честная оценка T: подбор на 4 фолдах, применение к 5-му.
    conf_loo = np.zeros(len(df))
    for fold in sorted(df["fold"].unique()):
        test = (df["fold"] == fold).to_numpy()
        T = fit_temperature(log_p[~test], truth[~test])
        conf_loo[test] = softmax(log_p[test] / T, axis=1).max(1)
    T_all = fit_temperature(log_p, truth)
    conf_cal = softmax(log_p / T_all, axis=1).max(1)

    print(f"  T (по всем фолдам) = {T_all:.3f}   "
          f"{'самоуверенна' if T_all > 1.05 else 'неуверенна' if T_all < 0.95 else 'уже откалибрована'}")
    print(f"  ECE до калибровки {ece(conf_raw, ok):.3f}, после (честно, leave-one-fold-out) {ece(conf_loo, ok):.3f}, "
          f"после (T по всем) {ece(conf_cal, ok):.3f}")
    print(f"  средняя уверенность: до {conf_raw.mean():.3f}, после {conf_cal.mean():.3f}; фактическая точность {ok.mean():.3f}")

    print("  диаграмма надёжности ДО:")
    reliability(conf_raw, ok)
    print("  диаграмма надёжности ПОСЛЕ (T по всем):")
    reliability(conf_cal, ok)

    print("  пороги ДО калибровки:")
    table_raw = thresholds_table(conf_raw, ok)
    print("  пороги ПОСЛЕ калибровки:")
    table_cal = thresholds_table(conf_cal, ok)
    return {"path": path, "n": int(len(df)), "accuracy": float(ok.mean()), "T": float(T_all),
            "ece_raw": float(ece(conf_raw, ok)), "ece_loo": float(ece(conf_loo, ok)), "ece_cal": float(ece(conf_cal, ok)),
            "thresholds_raw": table_raw, "thresholds_calibrated": table_cal, "classes": classes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dump", help="дамп предсказаний нашей модели (с p_<класс>)")
    parser.add_argument("--compare", help="дамп другой модели (e5) для сравнения рядом")
    parser.add_argument("--save", help="куда записать T, пороги и классы (json), например export/calibration.json")
    args = parser.parse_args()

    result = analyse(args.dump)
    if args.compare:
        analyse(args.compare)
    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\nсохранено: {args.save}")


if __name__ == "__main__":
    main()

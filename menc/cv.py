# -*- coding: utf-8 -*-
r"""
Кросс-валидация по мерчантам. Группа определяется столбцом merchant.
Для пропущенных значений используется нормализованный текст строки.
Данные группы целиком попадают в один проверочный фолд.

Запуск из корня проекта:
    python -m menc.cv --encoder "menc=models/menc;head=proto;freeze=1"
    python -m menc.cv --encoder "e5=e5:contrastive" --encoder "menc=models/menc;head=proto;freeze=1"

Первый --encoder — база, остальные сравниваются с ним. После спецификации
через ';' — переопределения TrainConfig для этого варианта: lr_encoder,
lr_head, epochs, patience, batch, freeze, seeds, head.

Голова (head): mlp — Linear→ReLU→Dropout→Linear;
proto — прототипы: вектор класса = среднее нормированных векторов его строк,
логиты = cos(z, прототип)/tau. Обучаемых параметров нет; с freeze=1 —
вообще без обучения (секунды на фолд).

Ансамбль (seeds=K): на каждом фолде K раз независимо обучаются энкодер +
голова (разный сид инициализации, порядка батчей и деления 80/20), их
softmax усредняется. Обучаются по очереди, в памяти один энкодер.
"""

import argparse
import json
import os
import statistics
import time
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight

from menc.encoders import TextEncoder, load_encoder
from menc.train_contrastive import supcon_loss

DATASET = os.getenv("MENC_DATASET") or os.path.join("data", "dataset_full.xlsx")
RUNS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", "cv")


def dataset_texts() -> set[str]:
    """
    Строки датасета измерителя в нижнем регистре. ПРАВИЛО ПРОЕКТА: ни один
    этап обучения (токенизатор, дистилляция, контраст) не должен их видеть —
    даже если замер показывает, что это не влияет.
    """
    return set(pd.read_excel(DATASET)["text"].astype(str).str.strip().str.lower())


def merchant_of(row) -> str:
    """Группа для разбиения: бренд, а если его нет — сама строка."""
    merchant = row.get("merchant")
    if isinstance(merchant, str) and merchant.strip():
        return merchant.strip().lower()
    return str(row["text"]).strip().lower()


def build_folds(data: pd.DataFrame, folds: int = 5, seed: int = 42) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """[(train_df, test_df), ...] — по одному на фолд; группы не рвутся, классы стратифицированы."""
    groups = data.apply(merchant_of, axis=1)
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    prepared = []
    for train_idx, test_idx in splitter.split(data, data["category"], groups):
        train_df = data.iloc[train_idx]
        test_df = data.iloc[test_idx]
        # Класс, которого нет в обучающей части, предсказать нельзя по построению —
        # такие строки из проверки убираем.
        test_df = test_df[test_df["category"].isin(set(train_df["category"]))]
        prepared.append((train_df, test_df))
    return prepared


# ----------------------------------------------------------------------
# Обучение головы на фолде
# ----------------------------------------------------------------------

@dataclass
class TrainConfig:
    lr_encoder: float = 2e-5    # энкодер уже обучен — двигаем осторожно
    lr_head: float = 1e-3       # голова с нуля — можно быстро
    epochs: int = 8
    patience: int = 2           # эпох без улучшения val_loss до остановки
    batch: int = 16
    freeze: bool = False        # True — энкодер заморожен, учится только голова
    dropout: float = 0.3
    max_grad_norm: float = 1.0
    seeds: int = 1              # голов в ансамбле: >1 — усреднение softmax K независимых обучений
    head: str = "mlp"           # mlp | proto
    tau: float = 0.05           # температура косинусов для proto (на argmax не влияет)


class ClassifierHead(nn.Module):
    """Linear(dim→256) → ReLU → Dropout → Linear(256→классы)."""

    def __init__(self, embed_dim: int, num_classes: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PrototypeHead(nn.Module):
    """Логиты = cos(z, прототип класса) / tau. Прототипы — буфер, не параметры."""

    def __init__(self, protos: torch.Tensor, tau: float):
        super().__init__()
        self.register_buffer("protos", F.normalize(protos, dim=-1))   # [классы, dim]
        self.tau = tau

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x.float(), dim=-1) @ self.protos.T / self.tau


@torch.no_grad()
def class_prototypes(encoder: TextEncoder, texts: list[str], labels: np.ndarray,
                     num_classes: int, batch: int, device: torch.device) -> torch.Tensor:
    """Сумма нормированных векторов строк каждого класса: [классы, dim] (нормировка — в PrototypeHead)."""
    encoder.eval()
    protos = torch.zeros(num_classes, encoder.embed_dim, device=device)
    for start in range(0, len(texts), batch):
        z = F.normalize(encoder.encode(texts[start:start + batch]).float(), dim=-1)
        protos.index_add_(0, torch.tensor(labels[start:start + batch], device=device), z)
    return protos


def train_prototypes(encoder: TextEncoder, x_tr, y_tr, x_va, y_va, num_classes: int,
                     cfg: TrainConfig, rng: torch.Generator, device: torch.device) -> PrototypeHead:
    """
    Дообучение энкодера SupCon-потерей по классам датасета (та же функция, что
    на контрастном этапе), ранняя остановка по SupCon-потере на 20%,
    прототипы — по обучающим 80%. Голова параметров не имеет.
    Батч нужен крупнее 16: якорь без одноклассника в батче пропускается.
    """
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=cfg.lr_encoder)
    best_loss, best_state, bad_epochs = float("inf"), None, 0
    for epoch in range(cfg.epochs):
        encoder.train()
        for texts, labels in batches(x_tr, y_tr, cfg.batch, True, rng):
            optimizer.zero_grad()
            loss = supcon_loss(encoder.encode(texts), labels.to(device), cfg.tau)
            loss.backward()
            nn.utils.clip_grad_norm_(encoder.parameters(), cfg.max_grad_norm)
            optimizer.step()

        encoder.eval()
        with torch.no_grad():
            val_loss = statistics.mean(supcon_loss(encoder.encode(t), l.to(device), cfg.tau).item()
                                       for t, l in batches(x_va, y_va, cfg.batch, False, rng))
        if val_loss < best_loss:
            best_loss, bad_epochs = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in encoder.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                break

    encoder.load_state_dict(best_state)
    protos = class_prototypes(encoder, x_tr, y_tr, num_classes, 64, device)
    return PrototypeHead(protos, cfg.tau).to(device)


def batches(texts: list[str], labels: np.ndarray, size: int, shuffle: bool, rng: torch.Generator):
    """Режет данные на батчи; порядок — из своего генератора, чтобы прогон был воспроизводим."""
    order = torch.randperm(len(texts), generator=rng).tolist() if shuffle else list(range(len(texts)))
    for start in range(0, len(order), size):
        idx = order[start:start + size]
        yield [texts[i] for i in idx], torch.tensor(labels[idx], dtype=torch.long)


def train_fold(encoder: TextEncoder, train_df: pd.DataFrame, classes: list[str],
               cfg: TrainConfig, seed: int, device: torch.device, split_seed: int = 42) -> nn.Module:
    """
    Учит голову (и энкодер, если не freeze) на обучающей части фолда.
    Внутри — деление 80/20 (сид split_seed): по 20% выбирается лучшая эпоха
    (ранняя остановка). Это НЕ отложенный фолд: его модель не видит вовсе.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = torch.Generator().manual_seed(seed)

    class_index = {c: i for i, c in enumerate(classes)}
    tr, va = train_test_split(train_df, test_size=0.2, random_state=split_seed, stratify=train_df["category"])
    x_tr, y_tr = tr["text"].astype(str).tolist(), tr["category"].map(class_index).to_numpy()
    x_va, y_va = va["text"].astype(str).tolist(), va["category"].map(class_index).to_numpy()

    if cfg.head == "proto" and cfg.freeze:
        # Энкодер не меняется — ранняя остановка не нужна, прототипы по всем строкам фолда.
        protos = class_prototypes(encoder, x_tr + x_va, np.concatenate([y_tr, y_va]), len(classes), 64, device)
        return PrototypeHead(protos, cfg.tau).to(device)
    if cfg.head == "proto":
        return train_prototypes(encoder, x_tr, y_tr, x_va, y_va, len(classes), cfg, rng, device)

    # Взвешивание классов: ошибка на редком классе стоит дороже.
    weights = compute_class_weight("balanced", classes=np.arange(len(classes)), y=y_tr)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    head = ClassifierHead(encoder.embed_dim, len(classes), cfg.dropout).to(device)
    for p in encoder.parameters():
        p.requires_grad = not cfg.freeze
    groups = [{"params": head.parameters(), "lr": cfg.lr_head}]
    if not cfg.freeze:
        groups.append({"params": encoder.parameters(), "lr": cfg.lr_encoder})
    optimizer = torch.optim.AdamW(groups)

    best_loss, best_state, bad_epochs = float("inf"), None, 0
    for epoch in range(cfg.epochs):
        encoder.train(not cfg.freeze)
        head.train()
        for texts, labels in batches(x_tr, y_tr, cfg.batch, True, rng):
            optimizer.zero_grad()
            if cfg.freeze:
                with torch.no_grad():
                    emb = encoder.encode(texts)
            else:
                emb = encoder.encode(texts)
            loss = criterion(head(emb), labels.to(device))
            loss.backward()
            # Обрезка градиента: у головы lr 1e-3, без обрезки примерно каждый
            # восьмой прогон улетал в NaN.
            nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(head.parameters()), cfg.max_grad_norm)
            optimizer.step()

        # Валидация: средняя потеря на отложенных 20%.
        encoder.eval()
        head.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for texts, labels in batches(x_va, y_va, cfg.batch, False, rng):
                total += criterion(head(encoder.encode(texts)), labels.to(device)).item()
                n += 1
        val_loss = total / max(n, 1)

        if val_loss < best_loss:
            best_loss, bad_epochs = val_loss, 0
            best_state = (
                {k: v.detach().clone() for k, v in encoder.state_dict().items()},
                {k: v.detach().clone() for k, v in head.state_dict().items()},
            )
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                break

    if best_state is None:
        raise RuntimeError("обучение разошлось: ни одна эпоха не дала конечный val_loss")
    encoder.load_state_dict(best_state[0])
    head.load_state_dict(best_state[1])
    return head


@torch.no_grad()
def predict(encoder: TextEncoder, head: ClassifierHead, texts: list[str], classes: list[str],
            batch: int) -> tuple[list[str], list[float], np.ndarray]:
    """Ответ, уверенность (максимум softmax) и все вероятности [N, классы] — для калибровки."""
    encoder.eval()
    head.eval()
    preds, confs, all_probs = [], [], []
    for start in range(0, len(texts), batch):
        probs = torch.softmax(head(encoder.encode(texts[start:start + batch])), dim=-1)
        conf, idx = probs.max(dim=-1)
        preds += [classes[i] for i in idx.tolist()]
        confs += conf.tolist()
        all_probs.append(probs.float().cpu().numpy())
    return preds, confs, np.concatenate(all_probs)


# ----------------------------------------------------------------------
# Прогон по фолдам, сводка, парное сравнение
# ----------------------------------------------------------------------

@dataclass
class Variant:
    name: str
    spec: str            # спецификация энкодера для load_encoder
    cfg: TrainConfig


def parse_variant(text: str, base: TrainConfig) -> Variant:
    """'имя=spec;lr_encoder=1e-4;freeze=1' -> Variant. Без '=' имя = spec."""
    name, sep, rest = text.partition("=")
    if not sep:
        name, rest = text, text
    spec, *overrides = rest.split(";")
    cfg = base
    for item in overrides:
        key, _, value = item.partition("=")
        key = key.strip()
        if key not in TrainConfig.__dataclass_fields__:
            raise SystemExit(f"неизвестный параметр {key!r} в варианте {name!r}")
        typ = type(getattr(base, key))
        parsed = value.strip() in ("1", "true", "да") if typ is bool else typ(value)
        cfg = replace(cfg, **{key: parsed})
    return Variant(name.strip(), spec.strip(), cfg)


def run_variant(variant: Variant, folds, seed: int, device: torch.device,
                dump_rows: list | None = None) -> list[dict]:
    results = []
    for fold, (train_df, test_df) in enumerate(folds, start=1):
        started = time.time()
        classes = sorted(train_df["category"].unique())
        texts = test_df["text"].astype(str).tolist()
        truth = test_df["category"].tolist()
        probs = np.zeros((len(texts), len(classes)))
        for k in range(variant.cfg.seeds):
            # Энкодер заново на каждый фолд и каждого члена ансамбля: дообучение
            # одного не должно просачиваться в другой.
            encoder = load_encoder(variant.spec).to(device)
            # Сид привязан к фолду, а не к варианту: все варианты на одном фолде
            # стартуют одинаково, их разница не смешивается со случайностью.
            # Член k=0 — ровно то же обучение, что при seeds=1; остальные
            # отличаются инициализацией, порядком батчей и делением 80/20.
            head = train_fold(encoder, train_df, classes, variant.cfg, seed + fold + 1000 * k, device,
                              split_seed=42 + k)
            probs += predict(encoder, head, texts, classes, variant.cfg.batch)[2]
            del encoder, head
            if device.type == "cuda":
                torch.cuda.empty_cache()
        probs /= variant.cfg.seeds                       # среднее softmax членов ансамбля
        preds = [classes[j] for j in probs.argmax(1)]
        confs = probs.max(1).tolist()
        correct = sum(p == t for p, t in zip(preds, truth))
        f1 = f1_score(truth, preds, average="macro", zero_division=0)
        results.append({"fold": fold, "correct": correct, "total": len(truth),
                        "accuracy": 100 * correct / len(truth), "macro_f1": f1})
        if dump_rows is not None:
            # Вероятности всех классов — колонки p_<класс>; нужны калибровке (menc/calibrate.py).
            for i, (x, t, p, c) in enumerate(zip(texts, truth, preds, confs)):
                row = {"fold": fold, "text": x, "true": t, "pred": p, "conf": c, "ok": p == t}
                row.update({f"p_{cls}": float(probs[i, j]) for j, cls in enumerate(classes)})
                dump_rows.append(row)
        print(f"  [{variant.name}] фолд {fold}/{len(folds)}: обучение {len(train_df)}, "
              f"проверка {len(truth)} -> {correct}/{len(truth)} = {100 * correct / len(truth):5.1f}%   "
              f"macro-F1 {f1:.3f}   ({time.time() - started:.0f} c)", flush=True)
    return results


def summarize(variant: Variant, results: list[dict]) -> dict:
    accuracies = [r["accuracy"] for r in results]
    correct = sum(r["correct"] for r in results)
    checked = sum(r["total"] for r in results)
    summary = {"name": variant.name, "spec": variant.spec, "config": asdict(variant.cfg),
               "folds": results, "accuracies": accuracies, "correct": correct, "checked": checked,
               "accuracy": 100 * correct / checked,
               "macro_f1": statistics.mean(r["macro_f1"] for r in results)}
    line = f"\n{variant.name}: {correct}/{checked} = {summary['accuracy']:.1f}%   macro-F1 {summary['macro_f1']:.3f}"
    if len(results) > 1:
        sigma = statistics.stdev(accuracies)
        summary["sem"] = sigma / len(results) ** 0.5
        line += f"   (по фолдам sigma {sigma:.1f} п.п., ошибка среднего {summary['sem']:.1f} п.п.)"
    print(line)
    return summary


def compare(base: dict, other: dict) -> dict:
    """Парный критерий Стьюдента: фолд с фолдом, а не среднее со средним."""
    diffs = [b - a for a, b in zip(base["accuracies"], other["accuracies"])]
    mean_diff = statistics.mean(diffs)
    print(f"\n{'=' * 62}\nПАРНОЕ СРАВНЕНИЕ: «{other['name']}» против базы «{base['name']}»")
    print(f"{'фолд':<6}{base['name'][:20]:>22}{other['name'][:20]:>22}{'разница':>12}")
    for i, (a, b, d) in enumerate(zip(base["accuracies"], other["accuracies"], diffs), 1):
        print(f"{i:<6}{a:>21.1f}%{b:>21.1f}%{d:>+11.1f}")
    print(f"{'':6}{'':>22}{'среднее':>22}{mean_diff:>+11.1f}")

    out = {"base": base["name"], "other": other["name"], "mean_diff": mean_diff}
    if len(diffs) < 2:
        return out
    t = stats.ttest_rel(other["accuracies"], base["accuracies"])
    sem = statistics.stdev(diffs) / len(diffs) ** 0.5
    out.update({"t": float(t.statistic), "p": float(t.pvalue), "sem": sem})
    print(f"\nразница {mean_diff:+.1f} п.п., ошибка {sem:.1f} п.п., t = {t.statistic:.2f}, p = {t.pvalue:.3f}")
    print("Парный t-тест здесь ориентировочный. Обучающие части фолдов пересекаются.")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoder", action="append", required=True, metavar="ИМЯ=SPEC[;k=v]",
                        help="вариант; первый — база, остальные сравниваются с ним")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dump-predictions", metavar="CSV", help="построчные предсказания первого варианта")
    parser.add_argument("--tag", default="", help="метка для файла результатов в runs/cv")
    parser.add_argument("--freeze", action="store_true", help="не дообучать энкодер (все варианты)")
    args = parser.parse_args()

    base_cfg = TrainConfig(freeze=args.freeze)
    variants = [parse_variant(v, base_cfg) for v in args.encoder]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = pd.read_excel(DATASET)
    print(f"датасет: {len(data)} строк, {data['category'].nunique()} классов, "
          f"{data.apply(merchant_of, axis=1).nunique()} мерчантов; устройство {device}")
    print(f"фолдов: {args.folds}, разбиение по мерчантам, вариантов: {len(variants)}\n")

    folds = build_folds(data, args.folds, args.seed)
    started = time.time()
    summaries = []
    for index, variant in enumerate(variants):
        dump_rows = [] if (args.dump_predictions and index == 0) else None
        results = run_variant(variant, folds, args.seed, device, dump_rows)
        summaries.append(summarize(variant, results))
        if dump_rows:
            pd.DataFrame(dump_rows).to_csv(args.dump_predictions, index=False, encoding="utf-8")
            print(f"  предсказания сохранены: {args.dump_predictions}")

    comparisons = [compare(summaries[0], s) for s in summaries[1:]]
    os.makedirs(RUNS_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S") + (f"_{args.tag}" if args.tag else "")
    out_path = os.path.join(RUNS_DIR, f"{stamp}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"folds": args.folds, "seed": args.seed, "variants": summaries,
                   "comparisons": comparisons, "seconds": time.time() - started},
                  f, ensure_ascii=False, indent=2)
    print(f"\nвсего {time.time() - started:.0f} c; результаты: {os.path.normpath(out_path)}")


if __name__ == "__main__":
    main()

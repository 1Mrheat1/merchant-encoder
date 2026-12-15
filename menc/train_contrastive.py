# -*- coding: utf-8 -*-
r"""
Контрастный этап: сблизить векторы строк, которые должны быть похожи, раздвинуть остальные.

Данные — osm_variants.csv (text, category, source). Две связи:
  source   — одно место в разных написаниях (pyaterochka / ooo pyaterochka moscow rus / пятерочка)
             -> инвариантность к транслиту, префиксам, хвостам города
  category — разные места одного класса -> геометрия классов, которой у e5 нет

Потеря — supervised contrastive (обобщение InfoNCE): для якоря i позитивы —
все строки батча с той же меткой, остальные — негативы:

    L_i = -1/|P(i)| * sum_{p in P(i)} log( exp(cos(z_i,z_p)/tau) / sum_{j!=i} exp(cos(z_i,z_j)/tau) )

Одна и та же функция с меткой source и с меткой category; итог
L = alpha * L_source + (1 - alpha) * L_class. alpha — параметр запуска.

Батч по классам: класс равновероятно, место равновероятно внутри класса,
2 варианта от места -> перекос классов (до 100x) не влияет.
Без проекционной головы: контраст прямо на mean pooling (то, что идёт в классификатор).
Контроль: 2% мест отложены; прототип класса = среднее векторов обучающих
строк; точность = доля отложенных строк с верным ближайшим прототипом.

Запуск (из корня, из venv; ~5 мин на 5000 шагов):
    python -m menc.train_contrastive --init runs\mlm_v1\export --out runs\contr_mlm --alpha 0.5
    python -m menc.train_contrastive --init runs\distill_v1\export --out runs\contr_distill --alpha 0.5
"""

import argparse
import csv
import json
import math
import os
import random
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from menc.encoders import MencEncoder, save_menc_checkpoint
from menc.train_utils import Progress, load_checkpoint, save_checkpoint

OSM_VARIANTS = os.path.join("data", "processed", "osm_variants.csv")


def supcon_loss(z: torch.Tensor, labels: torch.Tensor, tau: float) -> torch.Tensor:
    """
    z [B, D] — векторы (нормируются здесь), labels [B] — метка группы.
    Для каждого якоря: среднее по позитивам log-softmax'а косинусов/tau по всем чужим.
    Якоря без позитивов (единственная строка своей метки в батче) пропускаются.
    """
    z = F.normalize(z.float(), dim=-1)
    sim = z @ z.T / tau                                        # [B, B]
    self_mask = torch.eye(len(z), dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, float("-inf"))            # себя из знаменателя
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True) # log softmax по строке
    positives = (labels[:, None] == labels[None, :]) & ~self_mask
    n_pos = positives.sum(1)
    valid = n_pos > 0
    # Не умножать на маску: на диагонали log_prob = -inf, а -inf * 0 = NaN.
    # masked_fill обнуляет лишние клетки, не трогая арифметику.
    per_anchor = log_prob.masked_fill(~positives, 0.0).sum(1)[valid] / n_pos[valid]
    return -per_anchor.mean()


class PairSampler:
    """Держит места по классам; выдаёт батчи «класс → место → 2 варианта»."""

    def __init__(self, path: str, val_share: float, seed: int, forbidden: set[str] | None = None):
        by_source = defaultdict(list)
        category_of = {}
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                by_source[row["source"]].append(row["text"])
                category_of[row["source"]] = row["category"]
        sources = [s for s, v in by_source.items() if len(v) >= 2]
        if forbidden:
            # Честный замер переноса: убрать места, у которых хоть один вариант
            # дословно совпадает со строкой датасета измерителя.
            before = len(sources)
            sources = [s for s in sources if not any(v in forbidden for v in by_source[s])]
            print(f"исключено мест, пересекающихся с датасетом: {before - len(sources):,}")
        rng = random.Random(seed)
        rng.shuffle(sources)
        n_val = int(len(sources) * val_share)
        self.val_sources, train_sources = sources[:n_val], sources[n_val:]
        self.variants = by_source
        self.category_of = category_of
        self.classes = sorted(set(category_of.values()))
        self.class_index = {c: i for i, c in enumerate(self.classes)}
        self.by_class = defaultdict(list)
        for s in train_sources:
            self.by_class[category_of[s]].append(s)
        self.rng = rng
        print(f"мест с >=2 вариантами: {len(sources):,} (обучение {len(train_sources):,}, контроль {n_val:,}); "
              f"классов {len(self.classes)}; самый малый класс: "
              f"{min(len(v) for v in self.by_class.values()):,} мест")

    def batch(self, n_sources: int):
        texts, src_ids, cls_ids = [], [], []
        for k in range(n_sources):
            cls = self.rng.choice(self.classes)
            src = self.rng.choice(self.by_class[cls])
            a, b = self.rng.sample(self.variants[src], 2)
            texts += [a, b]
            src_ids += [k, k]
            cls_ids += [self.class_index[cls]] * 2
        return texts, torch.tensor(src_ids), torch.tensor(cls_ids)


def lr_schedule(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return step / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init", required=True, help="каталог экспорта (MLM или дистилляция)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--sources", type=int, default=128, help="мест в батче (строк вдвое больше)")
    parser.add_argument("--alpha", type=float, default=0.5, help="вес L_source; 1-alpha — вес L_class")
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--val-every", type=int, default=1000)
    parser.add_argument("--val-share", type=float, default=0.02)
    parser.add_argument("--save-every", type=float, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-dataset", action="store_true",
                        help="НЕ убирать места, пересекающиеся с датасетом (только для экспериментов; по умолчанию убираются)")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(args.seed)

    from menc.cv import dataset_texts
    forbidden = None if args.allow_dataset else dataset_texts()
    sampler = PairSampler(OSM_VARIANTS, args.val_share, args.seed, forbidden)
    encoder = MencEncoder(args.init).to(device)
    model = encoder.model
    tokenizer_path = os.path.join(args.init, "tokenizer.json")
    print(f"старт от {args.init}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} млн параметров")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_schedule(s, args.warmup, args.steps))
    step = 0
    last = os.path.join(args.out, "last.pt")
    if os.path.isfile(last):
        step = load_checkpoint(last, model, optimizer, scheduler, device)["step"]
        sampler.rng = random.Random(args.seed + step)   # порядок батчей после продолжения — новый, но воспроизводимый

    @torch.no_grad()
    def validate() -> float:
        """Точность по прототипам классов на отложенных местах."""
        model.eval()
        rng = random.Random(0)
        protos = torch.zeros(len(sampler.classes), model.cfg.dim, device=device)
        for cls, sources in sampler.by_class.items():
            sample = rng.sample(sources, min(300, len(sources)))
            texts = [sampler.variants[s][0] for s in sample]
            vecs = torch.cat([encoder.encode(texts[i:i + 256]) for i in range(0, len(texts), 256)])
            protos[sampler.class_index[cls]] = F.normalize(vecs.float(), dim=-1).mean(0)
        protos = F.normalize(protos, dim=-1)
        texts = [v for s in sampler.val_sources for v in sampler.variants[s]]
        truth = torch.tensor([sampler.class_index[sampler.category_of[s]]
                              for s in sampler.val_sources for _ in sampler.variants[s]], device=device)
        correct = 0
        for i in range(0, len(texts), 512):
            z = F.normalize(encoder.encode(texts[i:i + 512]).float(), dim=-1)
            correct += ((z @ protos.T).argmax(1) == truth[i:i + 512]).sum().item()
        model.train()
        return correct / len(texts)

    acc0 = validate()
    print(f"до обучения: точность по прототипам на контроле {100 * acc0:.1f}%", flush=True)

    progress = Progress(args.steps, log_path=os.path.join(args.out, "log.jsonl"), every=100, start_step=step)
    model.train()
    while step < args.steps:
        texts, src_ids, cls_ids = sampler.batch(args.sources)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = encoder.encode(texts)
        l_src = supcon_loss(z, src_ids.to(device), args.tau) if args.alpha > 0 else torch.zeros((), device=device)
        l_cls = supcon_loss(z, cls_ids.to(device), args.tau) if args.alpha < 1 else torch.zeros((), device=device)
        loss = args.alpha * l_src + (1 - args.alpha) * l_cls
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        step += 1

        progress.update(step, loss.item(), lr=scheduler.get_last_lr()[0], l_source=l_src.item(), l_class=l_cls.item())
        if step % args.val_every == 0 or step == args.steps:
            acc = validate()
            print(f"    контроль: точность по прототипам {100 * acc:.1f}%   (L_source {l_src.item():.3f}, L_class {l_cls.item():.3f})", flush=True)
            with open(os.path.join(args.out, "val.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "proto_acc": acc}) + "\n")
        if progress.time_to_save(args.save_every):
            save_checkpoint(last, model, optimizer, scheduler, step, 0)

    save_checkpoint(last, model, optimizer, scheduler, step, 0)
    save_menc_checkpoint(os.path.join(args.out, "export"), model, tokenizer_path)
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)
    print(f"готово -> {os.path.join(args.out, 'export')}")


if __name__ == "__main__":
    main()

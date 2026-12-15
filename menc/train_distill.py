# -*- coding: utf-8 -*-
r"""
Дистилляция: наш Encoder учится выдавать векторы, сонаправленные с векторами e5.

    текст -> Encoder -> [512] -> Linear(512->768) -> s
    потеря = 1 - cos(s, t),  t — заранее посчитанный вектор e5 (distill_prepare)

Проекция Linear нужна только для сравнения с учителем; в чекпойнт для
измерителя идёт один Encoder (512), голова классификатора учится поверх него.

Расписание lr: линейный прогрев warmup шагов от 0 до lr, затем косинусное
затухание до 0.1·lr. bf16 autocast, AdamW с weight decay, обрезка градиента.
Порядок строк на эпоху — перестановка с сидом seed+epoch, поэтому после
загрузки чекпойнта первые step_in_epoch батчей пропускаются и обучение
продолжается ровно с того места.

Запуск (из корня, из venv):
    python -m menc.train_distill --data data\processed\distill --out runs\distill_v1 --epochs 3
Продолжить после прерывания — та же команда: найдёт runs\distill_v1\last.pt.
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from menc.encoders import save_menc_checkpoint
from menc.model import Encoder, EncoderConfig
from menc.train_utils import Progress, load_checkpoint, save_checkpoint

TOKENIZER = os.path.join("runs", "tokenizer", "bpe32k.json")


class Student(nn.Module):
    """Encoder + проекция в пространство учителя."""

    def __init__(self, cfg: EncoderConfig, teacher_dim: int):
        super().__init__()
        self.encoder = Encoder(cfg)
        self.proj = nn.Linear(cfg.dim, teacher_dim)

    def forward(self, ids, mask):
        return self.proj(self.encoder.encode(ids, mask))


def lr_schedule(step: int, warmup: int, total: int) -> float:
    """Множитель к lr: прогрев 0->1 за warmup шагов, потом косинус 1->0.1."""
    if step < warmup:
        return step / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))


def cosine_loss(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    return (1 - F.cosine_similarity(student.float(), teacher.float(), dim=-1)).mean()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="каталог distill_prepare: texts.txt, teacher.npy")
    parser.add_argument("--out", required=True, help="каталог прогона: last.pt, log.jsonl, export/")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--val", type=int, default=20_000, help="строк отложить для контроля")
    parser.add_argument("--save-every", type=float, default=10, help="минут между чекпойнтами")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="взять только первые N строк (пробный запуск)")
    parser.add_argument("--tokenizer", default=TOKENIZER, help="файл tokenizer.json (по умолчанию runs/tokenizer/bpe32k.json)")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda")

    # --- данные -------------------------------------------------------------
    with open(os.path.join(args.data, "texts.txt"), encoding="utf-8") as f:
        texts = f.read().split("\n")[:-1]
    teacher = np.load(os.path.join(args.data, "teacher.npy"), mmap_mode="r")   # [N, 768], лениво
    assert len(texts) == teacher.shape[0], "texts.txt и teacher.npy разной длины"
    if args.limit:
        texts, teacher = texts[:args.limit], teacher[:args.limit]
    n_train = len(texts) - args.val
    print(f"строк: {len(texts):,} (обучение {n_train:,}, контроль {args.val:,}); учитель dim {teacher.shape[1]}")

    tokenizer = Tokenizer.from_file(args.tokenizer)
    tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
    tokenizer.enable_truncation(max_length=args.max_len)

    def tokenize(batch_texts):
        enc = tokenizer.encode_batch(batch_texts)
        ids = torch.tensor([e.ids for e in enc], device=device)
        mask = torch.tensor([e.attention_mask for e in enc], device=device)
        return ids, mask

    # --- модель и оптимизатор -----------------------------------------------
    cfg = EncoderConfig()
    model = Student(cfg, teacher.shape[1]).to(device)
    print(f"ученик: {sum(p.numel() for p in model.encoder.parameters()) / 1e6:.1f} млн + проекция")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))
    steps_per_epoch = n_train // args.batch
    total_steps = steps_per_epoch * args.epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_schedule(s, args.warmup, total_steps))

    # --- продолжение --------------------------------------------------------
    step, epoch = 0, 0
    last = os.path.join(args.out, "last.pt")
    if os.path.isfile(last):
        state = load_checkpoint(last, model, optimizer, scheduler, device)
        step, epoch = state["step"], state["epoch"]
    print(f"шагов в эпохе {steps_per_epoch:,}, всего {total_steps:,}; старт с шага {step:,} (эпоха {epoch})")

    @torch.no_grad()
    def validate() -> float:
        """Средний косинус с учителем на отложенных строках."""
        model.eval()
        cos, n = 0.0, 0
        for i in range(n_train, len(texts), 1024):
            ids, mask = tokenize(texts[i:i + 1024])
            t = torch.from_numpy(np.array(teacher[i:i + 1024])).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s = model(ids, mask)
            cos += F.cosine_similarity(s.float(), t.float(), dim=-1).sum().item()
            n += len(ids)
        model.train()
        return cos / n

    # --- цикл ---------------------------------------------------------------
    progress = Progress(total_steps, log_path=os.path.join(args.out, "log.jsonl"), every=100, start_step=step)
    model.train()
    while epoch < args.epochs:
        # Порядок строк этой эпохи — из своего генератора: одинаков при продолжении.
        order = torch.randperm(n_train, generator=torch.Generator().manual_seed(args.seed + epoch)).tolist()
        start_batch = step - epoch * steps_per_epoch     # сколько батчей эпохи уже сделано
        for b in range(start_batch, steps_per_epoch):
            idx = order[b * args.batch:(b + 1) * args.batch]
            ids, mask = tokenize([texts[i] for i in idx])
            t = torch.from_numpy(np.array(teacher[idx])).to(device)   # строки учителя в порядке батча

            with torch.autocast("cuda", dtype=torch.bfloat16):
                s = model(ids, mask)
            loss = cosine_loss(s, t)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step += 1

            progress.update(step, loss.item(), lr=scheduler.get_last_lr()[0], epoch=epoch)
            if progress.time_to_save(args.save_every):
                save_checkpoint(last, model, optimizer, scheduler, step, epoch)

        epoch += 1
        val_cos = validate()
        print(f"=== эпоха {epoch}/{args.epochs}: средний cos с учителем на контроле {val_cos:.4f}", flush=True)
        with open(os.path.join(args.out, "epochs.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"epoch": epoch, "step": step, "val_cos": val_cos,
                                "time": time.strftime("%Y-%m-%d %H:%M")}) + "\n")
        save_checkpoint(last, model, optimizer, scheduler, step, epoch)
        save_menc_checkpoint(os.path.join(args.out, "export"), model.encoder, args.tokenizer)
        print(f"    чекпойнт для измерителя: {os.path.join(args.out, 'export')}", flush=True)


if __name__ == "__main__":
    main()

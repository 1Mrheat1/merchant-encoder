# -*- coding: utf-8 -*-
r"""
MLM (masked language modeling) с нуля: спрятать 15% токенов, угадать по контексту.

    окно из L токенов -> маскирование (80% [MASK], 10% случайный, 10% как есть)
    -> Encoder -> векторы токенов [B, L, D] -> только замаскированные позиции
    -> MLM-голова: Linear(D->D), GELU, LayerNorm, Linear(D->vocab) с матрицей,
       ПРИВЯЗАННОЙ к таблице эмбеддингов -> cross_entropy с исходными токенами

Данные — плоский поток uint16 из mlm_prepare (memmap); пример — окно из L
токенов подряд; порядок окон на эпоху — перестановка с сидом seed+epoch,
после загрузки чекпойнта первые батчи эпохи пропускаются.

Режим «эпоха в день»: --epochs задаёт ВСЁ расписание lr (например 3),
--epochs-per-run — сколько эпох сделать за этот запуск (1); следующий
запуск той же командой продолжит с last.pt.

Запуск (из корня, из venv; ~2.3 ч на эпоху):
    python -m menc.train_mlm --data data\processed\mlm --out runs\mlm_v1 --epochs 3 --epochs-per-run 1
    python -m menc.train_mlm --data data\processed\mlm --out runs\mlm_smoke --epochs 1 --limit 20000000 --warmup 200
"""

import argparse
import json
import math
import os
import shutil
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from menc.encoders import save_menc_checkpoint
from menc.model import Encoder, EncoderConfig
from menc.train_utils import Progress, load_checkpoint, save_checkpoint

TOKENIZER = os.path.join("runs", "tokenizer", "bpe32k.json")
MASK_ID, N_SPECIAL = 4, 5          # [PAD]=0 [UNK]=1 [CLS]=2 [SEP]=3 [MASK]=4


class MLMHead(nn.Module):
    """Linear(D->D) -> GELU -> LayerNorm -> decoder; decoder.weight = таблица эмбеддингов."""

    def __init__(self, cfg: EncoderConfig, embedding_weight: torch.Tensor):
        super().__init__()
        self.dense = nn.Linear(cfg.dim, cfg.dim)
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(cfg.dim)
        self.decoder = nn.Linear(cfg.dim, cfg.vocab_size, bias=True)
        self.decoder.weight = embedding_weight        # tied weights: один тензор на вход и выход

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:   # [n, D] -> [n, vocab]
        return self.decoder(self.norm(self.act(self.dense(hidden))))


class MLMModel(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.encoder = Encoder(cfg)
        self.head = MLMHead(cfg, self.encoder.embeddings.tokens.weight)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(ids, mask)                        # [B, L, D]
        return self.head(hidden[positions])                     # логиты только для замаскированных


def mask_tokens(ids: torch.Tensor, vocab_size: int, rate: float = 0.15):
    """
    ids [B, L] -> (вход с масками, позиции bool [B, L], цели [n_masked]).
    Спецтокены не маскируются. 80% -> [MASK], 10% -> случайный, 10% как есть.
    """
    candidates = ids >= N_SPECIAL
    positions = (torch.rand_like(ids, dtype=torch.float) < rate) & candidates
    labels = ids[positions]
    inp = ids.clone()
    roll = torch.rand_like(ids, dtype=torch.float)
    inp[positions & (roll < 0.8)] = MASK_ID
    random_pos = positions & (roll >= 0.8) & (roll < 0.9)
    inp[random_pos] = torch.randint(N_SPECIAL, vocab_size, (int(random_pos.sum()),), device=ids.device)
    return inp, positions, labels


def lr_schedule(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return step / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=3, help="всё расписание lr")
    parser.add_argument("--epochs-per-run", type=int, default=None, help="сколько эпох сделать за этот запуск")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup", type=int, default=3000)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--val-windows", type=int, default=4096, help="окон отложить для контроля")
    parser.add_argument("--val-every", type=int, default=5000, help="шагов между контролями")
    parser.add_argument("--save-every", type=float, default=15, help="минут между чекпойнтами")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="взять только первые N токенов (проба)")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda")
    L = args.seq_len

    # --- данные -------------------------------------------------------------
    tokens = np.memmap(os.path.join(args.data, "tokens.bin"), dtype=np.uint16, mode="r")
    if args.limit:
        tokens = tokens[:args.limit]
    n_windows = len(tokens) // L
    n_train = n_windows - args.val_windows
    steps_per_epoch = n_train // args.batch
    total_steps = steps_per_epoch * args.epochs
    print(f"токенов {len(tokens) / 1e9:.2f} млрд -> окон по {L}: {n_windows:,} "
          f"(обучение {n_train:,}, контроль {args.val_windows:,}); шагов в эпохе {steps_per_epoch:,}, всего {total_steps:,}")

    def load_windows(indices) -> torch.Tensor:
        # Окно i = tokens[i*L : (i+1)*L]; выбираем сразу батч через индексацию memmap.
        idx = np.asarray(indices, dtype=np.int64)[:, None] * L + np.arange(L)[None, :]
        return torch.from_numpy(tokens[idx].astype(np.int64)).to(device)

    # --- модель -------------------------------------------------------------
    cfg = EncoderConfig(max_len=max(L, EncoderConfig().max_len))
    model = MLMModel(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"модель: {n_params / 1e6:.1f} млн параметров (энкодер {sum(p.numel() for p in model.encoder.parameters()) / 1e6:.1f})")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_schedule(s, args.warmup, total_steps))

    step, epoch = 0, 0
    last = os.path.join(args.out, "last.pt")
    if os.path.isfile(last):
        state = load_checkpoint(last, model, optimizer, scheduler, device)
        step, epoch = state["step"], state["epoch"]
    print(f"старт с шага {step:,} (эпоха {epoch})")

    @torch.no_grad()
    def validate() -> tuple[float, float]:
        """Потеря и точность угадывания замаскированных токенов на отложенных окнах."""
        model.eval()
        loss_sum = correct = count = 0
        # fork_rng: внутри — свой генератор с сидом 0 (маска контроля одна и та же
        # от запуска к запуску), снаружи состояние генератора обучения не трогается.
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(0)
            for start in range(n_train, n_windows, 256):
                ids = load_windows(range(start, min(start + 256, n_windows)))
                inp, positions, labels = mask_tokens(ids, cfg.vocab_size)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(inp, torch.ones_like(ids), positions)
                loss_sum += F.cross_entropy(logits.float(), labels, reduction="sum").item()
                correct += (logits.argmax(-1) == labels).sum().item()
                count += len(labels)
        model.train()
        return loss_sum / count, correct / count

    # --- цикл ---------------------------------------------------------------
    progress = Progress(total_steps, log_path=os.path.join(args.out, "log.jsonl"), every=100, start_step=step)
    model.train()
    epochs_done_this_run = 0
    while epoch < args.epochs:
        order = torch.randperm(n_train, generator=torch.Generator().manual_seed(args.seed + epoch))
        start_batch = step - epoch * steps_per_epoch
        for b in range(start_batch, steps_per_epoch):
            ids = load_windows(order[b * args.batch:(b + 1) * args.batch].tolist())
            inp, positions, labels = mask_tokens(ids, cfg.vocab_size)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(inp, torch.ones_like(ids), positions)
            loss = F.cross_entropy(logits.float(), labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step += 1

            progress.update(step, loss.item(), lr=scheduler.get_last_lr()[0], epoch=epoch)
            if step % args.val_every == 0:
                val_loss, val_acc = validate()
                print(f"    контроль: loss {val_loss:.3f}, угадано {100 * val_acc:.1f}% замаскированных", flush=True)
                with open(os.path.join(args.out, "val.jsonl"), "a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": step, "epoch": epoch, "val_loss": val_loss, "val_acc": val_acc}) + "\n")
            if progress.time_to_save(args.save_every):
                save_checkpoint(last, model, optimizer, scheduler, step, epoch)

        epoch += 1
        val_loss, val_acc = validate()
        print(f"=== эпоха {epoch}/{args.epochs}: контроль loss {val_loss:.3f}, угадано {100 * val_acc:.1f}%", flush=True)
        with open(os.path.join(args.out, "epochs.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"epoch": epoch, "step": step, "val_loss": val_loss, "val_acc": val_acc,
                                "time": time.strftime("%Y-%m-%d %H:%M")}) + "\n")
        save_checkpoint(last, model, optimizer, scheduler, step, epoch)
        shutil.copyfile(last, os.path.join(args.out, f"epoch_{epoch}.pt"))
        save_menc_checkpoint(os.path.join(args.out, "export"), model.encoder, TOKENIZER)
        print(f"    чекпойнт для измерителя: {os.path.join(args.out, 'export')}", flush=True)

        epochs_done_this_run += 1
        if args.epochs_per_run and epochs_done_this_run >= args.epochs_per_run and epoch < args.epochs:
            print(f"сделано {epochs_done_this_run} эпох за запуск — стоп; продолжить той же командой")
            break


if __name__ == "__main__":
    main()

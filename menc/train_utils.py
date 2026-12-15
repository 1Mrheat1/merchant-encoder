# -*- coding: utf-8 -*-
"""
Инструменты для долгого обучения: прогресс с оценкой оставшегося времени
и чекпойнты с продолжением после прерывания.

Эпоха MLM — 5–6 часов, обучение идёт по одной эпохе в день. Значит цикл
обучения обязан:
  1) показывать, сколько прошло и сколько осталось (Progress);
  2) сохранять ПОЛНОЕ состояние — не только веса, но и оптимизатор, номер
     шага, состояние генераторов случайности (save_checkpoint), иначе
     после продолжения обучение пойдёт не так, как шло бы без перерыва;
  3) уметь продолжить с сохранённого шага (load_checkpoint).

Использование в цикле обучения (схема):

    progress = Progress(total_steps, log_path="runs/mlm/log.jsonl", start_step=step)
    for batch in data:
        loss = train_step(batch)
        step += 1
        progress.update(step, loss.item(), lr=scheduler.get_last_lr()[0])
        if progress.time_to_save(every_minutes=20):
            save_checkpoint("runs/mlm/last.pt", model, optimizer, scheduler, step, epoch)
"""

import json
import os
import random
import time
from datetime import datetime, timedelta

import numpy as np
import torch


# ----------------------------------------------------------------------
# Прогресс
# ----------------------------------------------------------------------

def _hms(seconds: float) -> str:
    """секунды -> 'ч:мм:сс'"""
    seconds = max(0, int(seconds))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


class Progress:
    """
    Считает скорость, сглаженную потерю и оставшееся время; раз в `every`
    шагов печатает строку и дописывает запись в лог (JSONL — по строке
    JSON на запись, удобно потом читать pandas и рисовать график).

    Скорость меряется по окну с прошлой печати, а не с самого начала:
    после продолжения с чекпойнта «с начала» было бы враньём.
    Потеря сглаживается экспоненциально (EMA): loss на одном батче скачет,
    а EMA показывает тенденцию.
    """

    def __init__(self, total_steps: int, log_path: str | None = None,
                 every: int = 50, start_step: int = 0, ema: float = 0.98):
        self.total = total_steps
        self.every = every
        self.ema_weight = ema
        self.log_path = log_path
        self.started = time.time()
        self.last_print_time = self.started
        self.last_print_step = start_step
        self.last_save_time = self.started
        self.smoothed: float | None = None
        if log_path:
            os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)

    def update(self, step: int, loss: float, lr: float | None = None, **extra) -> None:
        # EMA: новое значение входит с весом (1 - ema), старое среднее — с весом ema.
        self.smoothed = loss if self.smoothed is None else (
            self.ema_weight * self.smoothed + (1 - self.ema_weight) * loss)

        if step % self.every != 0 and step != self.total:
            return

        now = time.time()
        steps_done = step - self.last_print_step
        speed = steps_done / max(now - self.last_print_time, 1e-9)      # шагов/с
        remaining = (self.total - step) / max(speed, 1e-9)
        finish = datetime.now() + timedelta(seconds=remaining)

        line = (f"шаг {step}/{self.total} ({100 * step / self.total:4.1f}%) | "
                f"loss {loss:.3f} (сглаж. {self.smoothed:.3f}) | "
                f"{speed:.2f} шаг/с | прошло {_hms(now - self.started)} | "
                f"осталось ~{_hms(remaining)} | конец ~{finish:%H:%M}")
        if lr is not None:
            line += f" | lr {lr:.2e}"
        if torch.cuda.is_available():
            line += f" | память {torch.cuda.max_memory_allocated() / 2**30:.1f} ГБ"
        print(line, flush=True)

        if self.log_path:
            record = {"time": datetime.now().isoformat(timespec="seconds"), "step": step,
                      "loss": loss, "loss_ema": self.smoothed, "steps_per_s": speed,
                      "lr": lr, **extra}
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        self.last_print_time, self.last_print_step = now, step

    def time_to_save(self, every_minutes: float) -> bool:
        """True раз в every_minutes — цикл обучения по этому сигналу пишет чекпойнт."""
        if time.time() - self.last_save_time >= every_minutes * 60:
            self.last_save_time = time.time()
            return True
        return False


# ----------------------------------------------------------------------
# Чекпойнты
# ----------------------------------------------------------------------

def _rng_state() -> dict:
    """Состояние всех генераторов случайности — чтобы продолжение было точным."""
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    # Состояния генераторов — ByteTensor'ы и обязаны быть на CPU; torch.load
    # с map_location="cuda" переносит на GPU всё подряд — возвращаем.
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def save_checkpoint(path: str, model: torch.nn.Module, optimizer, scheduler,
                    step: int, epoch: int, extra: dict | None = None) -> None:
    """
    Полное состояние обучения в один файл.

    Пишется во временный файл и переименовывается: если процесс убьют
    посреди записи, старый чекпойнт останется целым, а не превратится в
    половину файла. Заодно обходит ошибку Windows 1224 (файл «занят»).
    """
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "step": step,
        "epoch": epoch,
        "rng": _rng_state(),
        "extra": extra or {},
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)          # атомарно: либо старый файл, либо новый целиком
    print(f"чекпойнт сохранён: {path} (шаг {step}, эпоха {epoch})", flush=True)


def load_checkpoint(path: str, model: torch.nn.Module, optimizer=None, scheduler=None,
                    device: str | torch.device = "cpu") -> dict:
    """
    Восстанавливает состояние из файла. Возвращает {"step", "epoch", "extra"}.

    optimizer и scheduler можно не передавать, если нужны только веса
    (например, для инференса или замера).
    """
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and state["scheduler"] is not None:
        scheduler.load_state_dict(state["scheduler"])
    _set_rng_state(state["rng"])
    print(f"чекпойнт загружен: {path} (шаг {state['step']}, эпоха {state['epoch']}, "
          f"сохранён {state['saved_at']})", flush=True)
    return {"step": state["step"], "epoch": state["epoch"], "extra": state["extra"]}

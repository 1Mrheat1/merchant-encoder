# -*- coding: utf-8 -*-
r"""
Интерфейс энкодера для измерителя и его реализации.

Энкодер — то, что превращает список строк в матрицу векторов [B, dim].
Измеритель (menc/cv.py) знает только этот интерфейс; e5 и наша модель —
его реализации. Так их можно сравнивать одной программой на одних фолдах.

encode(texts) не ставит no_grad сам: при дообучении градиент должен течь
через него внутрь модели; при оценке вызывающий код оборачивает вызов.

Спецификации для load_encoder:
    "e5"                   базовая multilingual-e5-base
    "e5:contrastive"       e5 с локальным контрастным чекпойнтом
    "e5:<путь.pt>"         e5 с произвольным state_dict
    "<каталог>"            наша модель: config.json + tokenizer.json + weights.pt
"""

import json
import os

import torch
import torch.nn as nn

from menc.model import mean_pooling

E5_PATH = os.getenv("E5_PATH") or os.path.join("models", "multilingual-e5-base")
E5_CONTRASTIVE = os.getenv("E5_CONTRASTIVE") or os.path.join("models", "encoder_contrastive.pt")


class TextEncoder(nn.Module):
    """Базовый класс: наследник задаёт embed_dim и реализует encode."""

    embed_dim: int

    def encode(self, texts: list[str]) -> torch.Tensor:
        raise NotImplementedError

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device


class E5Encoder(TextEncoder):
    """
    Настройки базовой модели multilingual-e5-base для сравнения:
    префикс "passage: ", max_length 64, mean pooling по маске.
    """

    def __init__(self, init_weights: str | None = None, max_length: int = 64):
        super().__init__()
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
        from transformers import AutoModel, AutoTokenizer   # тяжёлый импорт — только здесь

        if not os.path.isdir(E5_PATH):
            raise FileNotFoundError(f"нет локальной копии e5: {E5_PATH}")
        self.tokenizer = AutoTokenizer.from_pretrained(E5_PATH)
        self.model = AutoModel.from_pretrained(E5_PATH)
        if init_weights:
            self.model.load_state_dict(torch.load(init_weights, map_location="cpu"))
        self.max_length = max_length
        self.embed_dim = self.model.config.hidden_size

    def encode(self, texts: list[str]) -> torch.Tensor:
        batch = self.tokenizer(
            ["passage: " + t for t in texts],
            padding=True, truncation=True, max_length=self.max_length, return_tensors="pt",
        ).to(self.device)
        output = self.model(**batch)
        return mean_pooling(output.last_hidden_state, batch["attention_mask"])


class MencEncoder(TextEncoder):
    """
    Энкодер загружается из каталога с config.json, tokenizer.json и weights.pt.
    """

    def __init__(self, directory: str, max_length: int = 64):
        super().__init__()
        from tokenizers import Tokenizer   # лёгкий, но держим импорты рядом
        from menc.model import Encoder, EncoderConfig

        with open(os.path.join(directory, "config.json"), encoding="utf-8") as f:
            cfg = EncoderConfig(**json.load(f))
        self.tokenizer = Tokenizer.from_file(os.path.join(directory, "tokenizer.json"))
        self.tokenizer.enable_padding(pad_id=cfg.pad_id, pad_token="[PAD]")
        self.tokenizer.enable_truncation(max_length=max_length)
        self.model = Encoder(cfg)
        weights = os.path.join(directory, "weights.pt")
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.embed_dim = cfg.dim

    def tokenize(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Строки -> input_ids [B, L], attention_mask [B, L] на устройстве модели."""
        batch = self.tokenizer.encode_batch(texts)
        ids = torch.tensor([e.ids for e in batch], device=self.device)
        mask = torch.tensor([e.attention_mask for e in batch], device=self.device)
        return ids, mask

    def encode(self, texts: list[str]) -> torch.Tensor:
        ids, mask = self.tokenize(texts)
        return self.model.encode(ids, mask)


def save_menc_checkpoint(directory: str, model, tokenizer_path: str) -> None:
    """Собрать каталог чекпойнта из обученной модели и файла токенизатора."""
    import shutil
    from dataclasses import asdict
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "config.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(model.cfg), f, ensure_ascii=False, indent=2)
    shutil.copyfile(tokenizer_path, os.path.join(directory, "tokenizer.json"))
    tmp = os.path.join(directory, "weights.pt.tmp")
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, os.path.join(directory, "weights.pt"))


def load_encoder(spec: str) -> TextEncoder:
    """Строка-спецификация -> энкодер на CPU (на устройство переносит вызывающий)."""
    if spec == "e5":
        return E5Encoder()
    if spec.startswith("e5:"):
        init = spec[len("e5:"):]
        return E5Encoder(init_weights=E5_CONTRASTIVE if init == "contrastive" else init)
    if os.path.isdir(spec):
        return MencEncoder(spec)
    raise ValueError(f"не понимаю спецификацию энкодера: {spec!r}")

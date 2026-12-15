# -*- coding: utf-8 -*-
"""
Архитектура энкодера: трансформер-энкодер (семейство BERT), написанный
руками на PyTorch. Собирается снизу вверх: mean pooling → FFN → attention
→ блок → модель целиком.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EncoderConfig:
    """Все размеры модели в одном месте: сохраняется рядом с весами."""
    vocab_size: int = 32000     # размер словаря токенизатора (runs/tokenizer/bpe32k.json)
    dim: int = 512              # D — размерность векторов
    num_layers: int = 8         # N — число блоков
    num_heads: int = 8          # H — голов внимания, d = D/H = 64
    ffn_dim: int = 2048         # ширина FFN, 4·D
    max_len: int = 128          # максимум токенов в строке (таблица позиций)
    dropout: float = 0.1
    pad_id: int = 0             # номер [PAD] в словаре


class MultiHeadAttention(nn.Module):
    """
    Многоголовое self-attention: каждый токен собирает контекст из остальных.

        Attention(Q, K, V) = softmax(Q·Kᵀ / √d) · V

    Q, K, V получаются из входа одним линейным слоем (три матрицы склеены
    в одну ради одного вызова вместо трёх). Вектор D режется на H голов по
    d = D/H, внимание считается в каждой независимо, результаты склеиваются
    и смешиваются выходным слоем. Само произведение с softmax делает
    F.scaled_dot_product_attention — та же формула, но под капотом
    FlashAttention: не строит матрицу L×L в памяти, в разы быстрее.
    """

    def __init__(self, dim: int, num_heads: int, dropout: float):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} не делится на num_heads={num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dropout = dropout
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """x: [B, L, D], attention_mask: [B, L] (1 токен, 0 паддинг) -> [B, L, D]"""
        B, L, D = x.shape

        # [B, L, 3D] -> [B, L, 3, H, d] -> [3, B, H, L, d]: три тензора по головам
        qkv = self.qkv(x).view(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                      # каждый [B, H, L, d]

        # Маска ключей: True — на этот токен смотреть можно. [B, L] -> [B, 1, 1, L],
        # растянется на все головы и все запросы.
        key_mask = attention_mask.bool()[:, None, None, :]

        context = F.scaled_dot_product_attention(
            q, k, v, attn_mask=key_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )                                                     # [B, H, L, d]

        # Склеить головы: [B, H, L, d] -> [B, L, H, d] -> [B, L, D]
        context = context.transpose(1, 2).reshape(B, L, D)
        return self.out(context)


def attention_by_hand(q, k, v, key_mask):
    """
    Та же формула, написанная явно, — только для проверки, что
    scaled_dot_product_attention считает именно её. В модели не используется.
    q, k, v: [B, H, L, d]; key_mask: [B, 1, 1, L] bool.
    """
    scores = q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5    # [B, H, L, L]
    scores = scores.masked_fill(~key_mask, float("-inf"))    # паддинг -> вес 0
    weights = torch.softmax(scores, dim=-1)
    return weights @ v                                        # [B, H, L, d]


class FeedForward(nn.Module):
    """
    Полносвязная часть слоя трансформера: обрабатывает каждый токен отдельно.

    Linear(D → 4D) → GELU → Dropout → Linear(4D → D)
    Внимание перемешивает информацию МЕЖДУ токенами, этот блок — «думает»
    над каждым токеном по отдельности. Здесь же ~2/3 параметров слоя.
    """

    def __init__(self, dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.up = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.down = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # [B, L, D] -> [B, L, D]
        return self.down(self.drop(self.act(self.up(x))))


class TransformerBlock(nn.Module):
    """
    Один слой энкодера: внимание + FFN, каждый с pre-LayerNorm и
    остаточной связью.

        x = x + dropout(attention(norm1(x)))
        x = x + dropout(ffn(norm2(x)))

    Остаток: подслой учит поправку к вектору, а не вектор заново — так
    градиент не затухает через 8 слоёв. Pre-LN (нормализация до подслоя,
    остаточная дорога чистая) обучается стабильнее post-LN из BERT.
    """

    def __init__(self, dim: int, num_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, ffn_dim, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """x: [B, L, D], attention_mask: [B, L] -> [B, L, D]"""
        x = x + self.drop(self.attn(self.norm1(x), attention_mask))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


def mean_pooling(token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
   
    mask = attention_mask.unsqueeze(-1).to(token_embeddings.dtype)   # [B, L, 1]
    summed = (token_embeddings * mask).sum(dim=1)                     # [B, D]
    count = mask.sum(dim=1).clamp(min=1.0)                            # [B, 1]
    return summed / count


class Embeddings(nn.Module):
    """
    Номера токенов -> векторы: таблица токенов + таблица позиций.

    Внимание не видит порядка (для него вход — множество), поэтому позиция
    добавляется прямо в вектор: x = tok[id] + pos[i]. Позиции обучаемые,
    как в BERT.
    """

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.tokens = nn.Embedding(cfg.vocab_size, cfg.dim, padding_idx=cfg.pad_id)
        self.positions = nn.Embedding(cfg.max_len, cfg.dim)
        self.drop = nn.Dropout(cfg.dropout)
        self.max_len = cfg.max_len

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:   # [B, L] -> [B, L, D]
        L = input_ids.shape[1]
        if L > self.max_len:
            raise ValueError(f"длина {L} больше max_len={self.max_len}")
        pos = torch.arange(L, device=input_ids.device)              # [L]: 0, 1, ..., L-1
        return self.drop(self.tokens(input_ids) + self.positions(pos))


class Encoder(nn.Module):
    """
    Модель целиком: embeddings -> N блоков -> финальный LayerNorm.

    forward возвращает векторы токенов [B, L, D] — они нужны MLM-голове.
    encode усредняет их по маске в один вектор на строку [B, D] — это
    интерфейс для головы классификатора и дистилляции.
    """

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        self.embeddings = Embeddings(cfg)
        self.blocks = nn.ModuleList(
            TransformerBlock(cfg.dim, cfg.num_heads, cfg.ffn_dim, cfg.dropout)
            for _ in range(cfg.num_layers)
        )
        # Pre-LN оставляет выход последнего блока ненормированным — выравниваем.
        self.final_norm = nn.LayerNorm(cfg.dim)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Рецепт BERT/GPT-2: веса ~ N(0, 0.02), смещения 0, LayerNorm — единицы и нули."""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
            if isinstance(module, nn.Embedding) and module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """[B, L], [B, L] -> векторы токенов [B, L, D]"""
        x = self.embeddings(input_ids)
        for block in self.blocks:
            x = block(x, attention_mask)
        return self.final_norm(x)

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """[B, L], [B, L] -> вектор строки [B, D]"""
        return mean_pooling(self.forward(input_ids, attention_mask), attention_mask)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

"""Классификация описаний транзакций по ближайшему прототипу на CPU."""

from pathlib import Path

import torch
import torch.nn.functional as F

from menc.encoders import MencEncoder

MODEL_DIR = Path(__file__).resolve().parent / "models" / "menc"


class MerchantClassifier:
    def __init__(self, directory: Path = MODEL_DIR):
        files = ("config.json", "tokenizer.json", "weights.pt", "prototypes.pt")
        missing = [name for name in files if not (directory / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"В {directory} отсутствуют {', '.join(missing)}. "
                "Распакуйте merchant-encoder-v1.zip по инструкции в README.md."
            )

        self.encoder = MencEncoder(str(directory)).eval()
        bundle = torch.load(directory / "prototypes.pt", map_location="cpu", weights_only=True)
        self.classes = bundle["classes"]
        self.prototypes = bundle["prototypes"]
        self.scale = bundle["scale"]
        if self.prototypes.shape != (len(self.classes), self.encoder.embed_dim):
            raise ValueError("Размеры прототипов и энкодера не совпадают.")

    @torch.inference_mode()
    def classify_text(self, text: str) -> tuple[str, float]:
        text = text.strip()
        if not text:
            raise ValueError("Введите непустое описание операции.")

        vector = F.normalize(self.encoder.encode([text]).float(), dim=-1)
        # Прототипы уже нормированы, scale включает температуру калибровки.
        logits = vector @ self.prototypes.T / self.scale
        confidence, index = logits.softmax(dim=-1).max(dim=-1)
        return self.classes[index.item()], round(confidence.item(), 4)

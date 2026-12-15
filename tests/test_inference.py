"""Проверка комплекта весов v1 и результатов переноса классификатора."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from classifier_menc import MerchantClassifier


class TestInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = MerchantClassifier()

    def test_examples_from_service(self):
        cases = [
            ("kofeynya", "Кафе, рестораны, фастфуд", 0.8900),
            ("АЗС 42", "Транспорт", 0.8241),
            ("ooo romashka", "Супермаркеты", 0.2200),
        ]
        for text, expected, score in cases:
            with self.subTest(text=text):
                label, confidence = self.model.classify_text(text)
                self.assertEqual(label, expected)
                self.assertAlmostEqual(confidence, score, delta=0.001)

    def test_padding_does_not_change_embedding(self):
        with torch.inference_mode():
            single = self.model.encoder.encode(["apteka"])
            batch = self.model.encoder.encode(["apteka", "pyaterochka 4512 moscow rus"])
        self.assertEqual(batch.shape, (2, 512))
        torch.testing.assert_close(single[0], batch[0], atol=1e-5, rtol=1e-5)

    def test_empty_input(self):
        with self.assertRaises(ValueError):
            self.model.classify_text("   ")

    def test_incomplete_release(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "weights.pt"):
                MerchantClassifier(Path(directory))


if __name__ == "__main__":
    unittest.main()

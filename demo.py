"""Запуск из терминала с одной строкой или в интерактивном режиме."""

import argparse

from classifier_menc import MerchantClassifier


def main() -> None:
    parser = argparse.ArgumentParser(description="Определить категорию расхода на CPU")
    parser.add_argument("text", nargs="?", help="Описание в кавычках, например «АЗС 42»")
    args = parser.parse_args()
    if args.text is not None and not args.text.strip():
        parser.error("Введите непустое описание операции.")

    try:
        model = MerchantClassifier()
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Ошибка загрузки модели: {error}\n")

    if args.text is not None:
        show_prediction(model, args.text)
        return

    print("Введите описание операции. Для выхода оставьте строку пустой.")
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            break
        show_prediction(model, text)


def show_prediction(model: MerchantClassifier, text: str) -> None:
    category, confidence = model.classify_text(text)
    print(f"Категория: {category}")
    print(f"Уверенность: {confidence:.2%}")


if __name__ == "__main__":
    main()

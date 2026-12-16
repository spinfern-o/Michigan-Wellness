from pathlib import Path
import sys

from qexp.final import load_frozen


def main():
    model_dir = Path(__file__).resolve().parent
    model, thresholds, meta = load_frozen(
        model_dir / "experiments" / "frozen" / "cand-t75"
    )
    texts = sys.argv[1:]
    print("Model: cand-t75 (emotion classification)")
    for text, scores in zip(texts, model.predict_proba(texts)):
        top = sorted(zip(meta["labels"], scores), key=lambda item: -item[1])[:3]
        labels = [
            label
            for label, score, threshold in zip(meta["labels"], scores, thresholds)
            if score >= threshold
        ]
        print(text)
        print("Top scores:", [(label, round(float(score), 2)) for label, score in top])
        print("Predicted emotions:", ", ".join(labels) or "none")


if __name__ == "__main__":
    main()

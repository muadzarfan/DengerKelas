"""Metrik WER dan entry point untuk uji validation kecil."""

from src.evaluation.generated import corpus_wer, evaluate
from src.evaluation.small import main

__all__ = ["corpus_wer", "evaluate"]


if __name__ == "__main__":
    main()

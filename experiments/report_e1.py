"""
Write the E1 policy std intervals and plots from a finished final evaluation.

Reads results/e1/evaluation/final and writes the new directory results/e1/report.
It stops if that directory exists and never changes the evaluation results.
"""

from pathlib import Path

from galactica.evaluation.e1_report import write_report


def main():
    root = Path(__file__).resolve().parents[1]
    results = root / "results" / "e1"

    for path in write_report(results / "evaluation" / "final", results / "report"):
        print(path)


if __name__ == "__main__":
    main()

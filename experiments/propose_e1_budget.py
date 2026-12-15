"""
Write the approval record of the E1 final budget for review. Trains nothing.

The record is computed from the pilot evaluation (see
galactica.evaluation.e1_budget). Review it, then commit it. The file is never
overwritten and nothing is committed by this script.
"""

from pathlib import Path

from galactica.evaluation import e1_budget


def main():
    root = Path(__file__).resolve().parents[1]
    path = e1_budget.propose(root)
    print("Approval record written:", path)
    print("Review it and commit it before the first final run.")


if __name__ == "__main__":
    main()

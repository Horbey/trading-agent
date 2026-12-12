"""One learning cycle on made-up prices. Shows how the parts fit together, says nothing about profit.

    python3 example.py
"""
import tempfile
from pathlib import Path

from trading_agent.journal import Journal
from trading_agent.learner import improve
from trading_agent.synthetic import synthetic_history

if __name__ == "__main__":
    print("Synthetic prices, not market data.")
    with tempfile.TemporaryDirectory() as folder:
        journal = Journal(Path(folder) / "journal.sqlite")
        improve(synthetic_history(), journal, n_folds=3, fold_months=6, n_explore=4, seed=1)
        journal.close()

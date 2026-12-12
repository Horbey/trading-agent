# HORBEY: a trading agent that tests its own changes

The research core of a rule-based trading agent for Bitcoin and Ether. It detects the market phase, looks for
entries, limits risk, labels its own mistakes and tests small changes against past periods before adopting one.

**Status: experiment.** The agent has run on a demo account since 7 December 2026. No real money is traded, and
there is no proven edge. Simulated results do not predict future results. This is not investment advice.

## What is in here

| File | Job |
|---|---|
| `regime.py` | five votes on the daily chart: bull, bear or sideways |
| `cycle.py` | position in the four-year Bitcoin cycle, can only reduce risk |
| `strategies.py` | breakout, pullback and mean reversion |
| `risk.py`, `config.py` | position size and hard limits the learner cannot change |
| `engine.py`, `backtest.py` | candle-by-candle simulation with fees, slippage and funding |
| `reflection.py` | labels closed trades and turns recurring mistakes into ideas |
| `learner.py` | tests ideas on several past periods, adopts or rejects them, can roll back |
| `journal.py` | keeps trades, lessons and every strategy version |

**Left out on purpose:** the connection to an exchange, order execution, coin selection and the settings the demo
agent currently uses. The defaults are a starting point, not a recommendation. This code cannot place orders.

## Try it

Python 3.10 or newer, no other packages.

    python3 example.py
    python3 -m unittest discover -s tests

The example uses made-up prices. To use your own candles, load them with `trading_agent.data.load_csv` and build
a `MarketHistory` (see `backtest.py`).

## Known weaknesses

- Choosing the best of many tests is itself a form of fitting to the past.
- The four-year cycle rests on three complete cycles.
- Stops can fill worse than planned when the price jumps.

Written with the help of an AI coding assistant.

## License

MIT, see [LICENSE](LICENSE).

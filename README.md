# EPAT sample code

Python scripts and Jupyter notebooks from two topics in QuantInsti's Executive Programme in Algorithmic Trading (EPAT): a pairs trade on country ETFs and a GAN that simulates stock returns.

## Contents

### [`Statistical Arbitrage/`](Statistical%20Arbitrage)

The example trades the spread between two country ETFs, EWA (Australia) and EWC (Canada).
EPAT module: Statistical Arbitrage and Time Series.

- `EWA.csv`, `EWC.csv`: daily prices used in the example
- `half_life.py`: finds the hedge ratio and how quickly the spread tends to revert
- `optimization.py`: runs a Bollinger Band mean reversion strategy over a grid of lookback and band-width values
- `Trade Analysis.ipynb`: splits the trades into winners and losers so you can compare them

### [`Blogs/GAN Simulation/`](Blogs/GAN%20Simulation)

Notebooks that train a GAN on Apple (AAPL) daily returns and generate new return paths for risk analysis.
EPAT module: Machine Learning for Trading.

- `GAN_Risk.ipynb`: tunes the GAN's settings with Bayesian optimisation
- `Small_GAN_Risk.ipynb`: a simpler version with fixed settings
- `GBS_MC_Empirical.ipynb`: checks a geometric Brownian motion Monte Carlo against the real AAPL distribution

## Getting started

Install Python 3, then:

```bash
pip install pandas numpy matplotlib seaborn statsmodels scipy scikit-learn yfinance torch bayesian-optimization
```

Clone the repository and open the notebooks in Jupyter.

Known quirks:

- `GBS_MC_Empirical.ipynb` was written for Google Colab and mounts Google Drive. Change those paths to run it locally.
- `Trade Analysis.ipynb` imports `fix_yahoo_finance`. That package is now called `yfinance`.

The code is from 2019 and 2020 and isn't maintained. Expect to make small fixes for newer library versions.

## About EPAT

EPAT is QuantInsti's six-month online programme in algorithmic trading. Lectures are live, mostly at weekends, and there's a proctored exam at the end. Before the lectures start, seven self-paced primers cover the basics. The 13 modules then move through five stages:

1. Statistics, Python and backtesting
2. Market microstructure, then equity, futures, pairs and options strategies
3. Portfolio and risk management
4. Machine learning, LLMs and agentic AI
5. Broker APIs and setting up a trading desk

An optional capstone project with a mentor is available. See the [full curriculum](https://www.quantinsti.com/epat#curriculum), and the [EPAT page](https://www.quantinsti.com/epat) for dates and fees.

## Free resources

- [Quantitative trading for beginners](https://quantra.quantinsti.com/learning-track/guide-quantitative-trading-beginners): nine free Quantra courses
- [Python for Trading: Basic](https://quantra.quantinsti.com/course/python-trading-basic)
- [Introduction to Machine Learning for Trading](https://quantra.quantinsti.com/course/introduction-to-machine-learning-for-trading)
- [QuantInsti blog](https://blog.quantinsti.com)
- More code: [Algorithmic-Trading-Code-Examples](https://github.com/QuantInsti/Algorithmic-Trading-Code-Examples), [webinars](https://github.com/QuantInsti/webinars), [quantra-courses](https://github.com/QuantInsti/quantra-courses)

## About QuantInsti

QuantInsti is an algorithmic trading education company based in Mumbai, India. It runs EPAT and the Quantra self-paced learning platform. See [quantinsti.com](https://www.quantinsti.com).

## Issues

Found a bug or a broken link? Please open an issue.

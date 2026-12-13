"""Data layer exports: simulator, features, feeds, and persistent storage."""

from quant_tree_turnover.data.features import FeatureExtractor, classify_regime
from quant_tree_turnover.data.feeds import (
    HistoricalFeed,
    MarketDataFeed,
    PolymarketCLOBFeedStub,
    SimulatedMarketFeed,
)
from quant_tree_turnover.data.simulator import CryptoUpDownSimulator
from quant_tree_turnover.data.storage import DecisionTraceLogger, StateStore

__all__ = [
    "CryptoUpDownSimulator",
    "DecisionTraceLogger",
    "FeatureExtractor",
    "HistoricalFeed",
    "MarketDataFeed",
    "PolymarketCLOBFeedStub",
    "SimulatedMarketFeed",
    "StateStore",
    "classify_regime",
]

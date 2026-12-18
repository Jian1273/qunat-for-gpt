"""Integration tests that run only after a real BaoStock snapshot is downloaded."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantlab.engine import run_backtest
from quantlab.portfolio import run_portfolio_backtest
from quantlab.strategies import generate_signal
from quantlab.walkforward import run_walk_forward

DATA_DIR = Path(os.environ.get("QUANTLAB_REAL_DATA_DIR", "data/real_a_share"))
MANIFEST_PATH = DATA_DIR / "manifest.json"

pytestmark = pytest.mark.skipif(
    not MANIFEST_PATH.exists(),
    reason="real BaoStock snapshot is not present; run scripts/fetch_a_share_history.py",
)


def _read_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["date"])
    return frame.set_index("date").sort_index()


def _load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def test_manifest_contains_at_least_three_years_of_real_provider_data():
    manifest = _load_manifest()
    assert manifest["provider"] == "BaoStock"
    assert manifest["minimum_calendar_years"] >= 3
    assert len(manifest["symbols"]) == 11

    end = pd.Timestamp(manifest["requested_end_date"])
    required_start = end - pd.DateOffset(years=3)
    for entry in manifest["symbols"].values():
        assert pd.Timestamp(entry["first_date"]) <= required_start
        assert pd.Timestamp(entry["last_date"]) >= required_start
        assert entry["rows"] >= 700
        assert len(entry["sha256"]) == 64
        assert (DATA_DIR.parent.parent / entry["file"]).exists()


@pytest.mark.parametrize(
    "code",
    ["600519", "000858", "601318", "600036", "300750"],
)
def test_real_stock_raw_and_forward_adjusted_bars_are_valid(code: str):
    qfq = _read_csv(DATA_DIR / "stocks" / f"{code}_qfq.csv")
    raw = _read_csv(DATA_DIR / "stocks" / f"{code}_raw.csv")

    assert len(qfq) >= 700
    assert len(raw) >= 700
    assert qfq.index.is_unique and qfq.index.is_monotonic_increasing
    assert raw.index.is_unique and raw.index.is_monotonic_increasing
    assert qfq.index.min() == raw.index.min()
    assert qfq.index.max() == raw.index.max()

    for frame in (qfq, raw):
        ohlc = frame[["open", "high", "low", "close"]]
        assert np.isfinite(ohlc.to_numpy(dtype=float)).all()
        assert (ohlc > 0).all().all()
        assert (frame["high"] >= ohlc[["open", "close"]].max(axis=1)).all()
        assert (frame["low"] <= ohlc[["open", "close"]].min(axis=1)).all()
        assert (frame["volume"] >= 0).all()
        assert (frame["amount"] >= 0).all()


def test_real_csi300_benchmark_has_three_year_daily_history():
    index = _read_csv(DATA_DIR / "indices" / "000300_csi300.csv")
    assert len(index) >= 700
    assert index.index.is_unique
    assert index.index.is_monotonic_increasing
    assert index.index.min() <= pd.Timestamp(_load_manifest()["requested_end_date"]) - pd.DateOffset(years=3)


def test_real_ma_strategy_and_walk_forward_run_on_kweichow_moutai():
    frame = _read_csv(DATA_DIR / "stocks" / "600519_qfq.csv")
    result = run_backtest(
        frame,
        generate_signal(frame, "ma_cross", {"fast": 20, "slow": 60}),
        commission_bps=5,
        slippage_bps=10,
    )
    assert len(result.returns) >= 700
    assert np.isfinite(list(result.metrics.values())).all()

    wf = run_walk_forward(
        frame,
        strategy="momentum",
        param_grid={"lookback": [20, 40, 60], "threshold": [0.0, 0.02]},
        train_size=504,
        test_size=63,
        commission_bps=5,
        slippage_bps=10,
    )
    assert len(wf.folds) >= 3
    assert len(wf.returns) >= 180
    assert np.isfinite(list(wf.metrics.values())).all()


def test_real_multi_asset_equal_weight_portfolio_runs_against_market_data():
    symbols = ["600519", "000858", "601318", "600036", "300750"]
    close_prices = pd.concat(
        {
            code: _read_csv(DATA_DIR / "stocks" / f"{code}_qfq.csv")["close"]
            for code in symbols
        },
        axis=1,
        join="inner",
    ).dropna()
    assert len(close_prices) >= 700

    rebalance_dates = close_prices.groupby(close_prices.index.to_period("M")).head(1).index
    weights = pd.DataFrame(
        1.0 / len(symbols),
        index=rebalance_dates,
        columns=symbols,
    )
    result = run_portfolio_backtest(
        close_prices,
        weights,
        commission_bps=5,
        slippage_bps=10,
    )
    assert len(result.returns) >= 700
    assert np.isfinite(list(result.metrics.values())).all()
    assert (result.weights.sum(axis=1) <= 1.0 + 1e-8).all()

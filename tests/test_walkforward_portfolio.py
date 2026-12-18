import pandas as pd
import pytest

from quantlab.data import make_demo_data
from quantlab.engine import run_backtest
from quantlab.portfolio import run_portfolio_backtest
from quantlab.walkforward import run_walk_forward


def test_portfolio_positions_apply_on_next_bar():
    index = pd.bdate_range("2024-01-01", periods=4)
    prices = pd.DataFrame({"AAA": [100, 100, 110, 110]}, index=index)
    weights = pd.DataFrame({"AAA": [1.0, 1.0, 1.0, 1.0]}, index=index)

    result = run_portfolio_backtest(
        prices, weights, commission_bps=0, slippage_bps=0
    )

    assert result.weights.iloc[0]["AAA"] == 0.0
    assert result.weights.iloc[1]["AAA"] == 1.0
    assert result.returns.iloc[1] == pytest.approx(0.10)


def test_portfolio_charges_rebalance_for_natural_weight_drift():
    index = pd.bdate_range("2024-01-01", periods=4)
    prices = pd.DataFrame(
        {"AAA": [100, 100, 110, 110], "BBB": [100, 100, 100, 100]},
        index=index,
    )
    equal_weights = pd.DataFrame(
        {"AAA": [0.5, 0.5, 0.5, 0.5], "BBB": [0.5, 0.5, 0.5, 0.5]},
        index=index,
    )

    result = run_portfolio_backtest(
        prices,
        equal_weights,
        commission_bps=10,
        slippage_bps=0,
    )

    assert result.turnover.iloc[1] == pytest.approx(1.0)
    assert result.turnover.iloc[2] > 0
    assert result.weights.iloc[2]["AAA"] == pytest.approx(0.5)
    assert result.weights.iloc[2]["BBB"] == pytest.approx(0.5)


def test_portfolio_forward_fills_weights_between_explicit_rebalance_dates():
    index = pd.bdate_range("2024-01-01", periods=4)
    prices = pd.DataFrame(
        {"AAA": [100, 100, 110, 110], "BBB": [100, 100, 100, 100]},
        index=index,
    )
    weights = pd.DataFrame(
        {"AAA": [0.5], "BBB": [0.5]},
        index=[index[0]],
    )

    result = run_portfolio_backtest(
        prices, weights, commission_bps=0, slippage_bps=0
    )

    assert result.weights.iloc[2]["AAA"] > result.weights.iloc[2]["BBB"]
    assert result.turnover.iloc[2] == 0.0


def test_portfolio_turnover_costs_reduce_equity():
    index = pd.bdate_range("2024-01-01", periods=5)
    prices = pd.DataFrame({"AAA": [100, 100, 100, 100, 100]}, index=index)
    weights = pd.DataFrame({"AAA": [1.0, 1.0, 0.0, 0.0, 0.0]}, index=index)

    free = run_portfolio_backtest(prices, weights, commission_bps=0, slippage_bps=0)
    charged = run_portfolio_backtest(prices, weights, commission_bps=10, slippage_bps=0)

    assert charged.equity.iloc[-1] < free.equity.iloc[-1]


def test_portfolio_rejects_leverage_and_short_weights():
    index = pd.bdate_range("2024-01-01", periods=3)
    prices = pd.DataFrame({"AAA": [100, 101, 102], "BBB": [100, 99, 98]}, index=index)
    leveraged = pd.DataFrame({"AAA": [0.7] * 3, "BBB": [0.4] * 3}, index=index)
    short = pd.DataFrame({"AAA": [-0.1] * 3, "BBB": [0.0] * 3}, index=index)

    with pytest.raises(ValueError):
        run_portfolio_backtest(prices, leveraged)
    with pytest.raises(ValueError):
        run_portfolio_backtest(prices, short)


def test_walk_forward_returns_only_non_overlapping_future_windows():
    data = make_demo_data(periods=241, seed=11)
    result = run_walk_forward(
        data,
        strategy="momentum",
        param_grid={"lookback": [5, 10], "threshold": [0.0]},
        train_size=120,
        test_size=30,
    )

    assert len(result.folds) == 4
    assert len(result.returns) == 120
    assert result.returns.index.is_unique
    assert result.positions.index[0] == data.index[120]
    assert result.returns.index[0] == data.index[121]
    assert result.returns.index[-1] == data.index[-1]
    assert result.equity.index[0] == data.index[120]
    assert result.equity.index[-1] == data.index[-1]
    assert result.equity.iloc[-1] > 0


def test_walk_forward_parameter_selection_does_not_see_first_test_window():
    data = make_demo_data(periods=241, seed=19)
    changed = data.copy()
    future_mask = changed.index >= data.index[120]
    changed.loc[future_mask, ["open", "high", "low", "close"]] *= 1.7

    grid = {"lookback": [5, 10, 20], "threshold": [0.0]}
    original = run_walk_forward(
        data, "momentum", grid, train_size=120, test_size=30
    )
    altered = run_walk_forward(
        changed, "momentum", grid, train_size=120, test_size=30
    )

    assert original.folds.loc[0, "best_params"] == altered.folds.loc[0, "best_params"]


def test_walk_forward_rejects_insufficient_history():
    data = make_demo_data(periods=100)
    with pytest.raises(ValueError):
        run_walk_forward(data, "buy_hold", train_size=80, test_size=30)

def test_single_asset_and_one_asset_portfolio_apply_identical_cost_timing():
    index = pd.bdate_range("2024-01-01", periods=5)
    open_price = pd.Series([100, 100, 100, 100, 110], index=index)
    bars = pd.DataFrame({"open": open_price, "close": open_price}, index=index)
    signal = pd.Series([0, 0, 1, 1, 1], index=index)
    prices = pd.DataFrame({"AAA": open_price}, index=index)
    weights = pd.DataFrame({"AAA": [0, 0, 1, 1, 1]}, index=index)

    single = run_backtest(
        bars, signal, commission_bps=100, slippage_bps=100
    )
    portfolio = run_portfolio_backtest(
        prices, weights, commission_bps=100, slippage_bps=100
    )

    assert single.returns.iloc[-1] == pytest.approx(0.078)
    assert portfolio.returns.iloc[-1] == pytest.approx(0.078)
    assert single.returns.iloc[-1] == pytest.approx(portfolio.returns.iloc[-1])

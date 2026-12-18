import pandas as pd
import pytest

from quantlab.data import make_demo_data, normalize_ohlcv
from quantlab.engine import run_backtest
from quantlab.strategies import generate_signal


def test_signal_executes_on_next_bar_not_same_bar():
    index = pd.bdate_range("2024-01-01", periods=5)
    open_price = pd.Series([100, 100, 100, 110, 110], index=index)
    data = pd.DataFrame({"open": open_price, "close": open_price}, index=index)
    signal = pd.Series([0, 1, 1, 1, 1], index=index)

    result = run_backtest(data, signal, commission_bps=0, slippage_bps=0)

    assert result.positions.iloc[0] == 0
    assert result.positions.iloc[1] == 0
    assert result.positions.iloc[2] == 1
    assert result.returns.iloc[1] == pytest.approx(0.0)
    assert result.returns.iloc[2] == pytest.approx(0.10)
    assert result.returns.index[2] == index[3]
    assert result.equity.index[0] == index[0]
    assert result.equity.index[-1] == index[-1]



def test_strategy_does_not_earn_overnight_gap_before_next_open_entry():
    index = pd.bdate_range("2024-01-01", periods=5)
    open_price = pd.Series([100, 100, 120, 120, 120], index=index)
    data = pd.DataFrame({"open": open_price, "close": open_price}, index=index)
    signal = pd.Series([0, 1, 1, 1, 1], index=index)

    result = run_backtest(data, signal, commission_bps=0, slippage_bps=0)

    # The jump from 100 to 120 occurs before the next-open entry is active.
    assert result.positions.iloc[2] == 1
    assert result.returns.iloc[1] == 0.0
    assert result.returns.iloc[2] == 0.0


def test_trading_costs_reduce_equity():
    data = make_demo_data(periods=100)
    signal = pd.Series(1.0, index=data.index)
    free = run_backtest(data, signal, commission_bps=0, slippage_bps=0)
    charged = run_backtest(data, signal, commission_bps=10, slippage_bps=5)
    assert charged.equity.iloc[-1] < free.equity.iloc[-1]


def test_buy_and_hold_signal_is_bounded():
    data = make_demo_data(periods=50)
    signal = generate_signal(data, "buy_hold")
    assert signal.min() == 1.0
    assert signal.max() == 1.0


def test_invalid_capital_is_rejected():
    data = make_demo_data(periods=30)
    signal = pd.Series(1.0, index=data.index)
    with pytest.raises(ValueError):
        run_backtest(data, signal, initial_capital=0)


def test_normalize_rejects_missing_close():
    with pytest.raises(ValueError):
        normalize_ohlcv(pd.DataFrame({"open": [1, 2]}))



def test_backtest_rejects_non_finite_cost_parameters():
    data = make_demo_data(periods=30)
    signal = pd.Series(1.0, index=data.index)
    with pytest.raises(ValueError):
        run_backtest(data, signal, commission_bps=float("nan"))
    with pytest.raises(ValueError):
        run_backtest(data, signal, slippage_bps=10_000)


def test_normalize_rejects_non_positive_ohlc_prices():
    index = pd.bdate_range("2024-01-01", periods=2)
    data = pd.DataFrame({"open": [100, 0], "close": [100, 101]}, index=index)
    with pytest.raises(ValueError):
        normalize_ohlcv(data)



def test_normalize_rejects_inconsistent_high_low_bounds():
    index = pd.bdate_range("2024-01-01", periods=2)
    bad_high = pd.DataFrame(
        {"open": [100, 100], "high": [99, 105], "low": [98, 99], "close": [100, 102]},
        index=index,
    )
    bad_low = pd.DataFrame(
        {"open": [100, 100], "high": [101, 105], "low": [101, 99], "close": [100, 102]},
        index=index,
    )

    with pytest.raises(ValueError):
        normalize_ohlcv(bad_high)
    with pytest.raises(ValueError):
        normalize_ohlcv(bad_low)

def test_transaction_cost_is_paid_before_the_holding_period_return():
    index = pd.bdate_range("2024-01-01", periods=5)
    open_price = pd.Series([100, 100, 100, 100, 110], index=index)
    data = pd.DataFrame({"open": open_price, "close": open_price}, index=index)
    signal = pd.Series([0, 0, 1, 1, 1], index=index)

    result = run_backtest(
        data,
        signal,
        commission_bps=100,
        slippage_bps=100,
    )

    # A 2% execution cost is paid at the entry open, then the position earns
    # 10% over the following interval: (1 - 0.02) * (1 + 0.10) - 1.
    assert result.returns.iloc[-1] == pytest.approx(0.078)


def test_backtest_rejects_leveraged_or_non_finite_target_exposure():
    data = make_demo_data(periods=30)
    with pytest.raises(ValueError, match="0 到 1"):
        run_backtest(data, pd.Series(1.1, index=data.index))
    with pytest.raises(ValueError, match="无穷"):
        run_backtest(data, pd.Series(float("inf"), index=data.index))

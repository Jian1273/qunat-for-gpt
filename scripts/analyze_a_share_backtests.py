"""Run reproducible strategy and portfolio backtests on the downloaded A-share snapshot."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from quantlab.engine import run_backtest
from quantlab.portfolio import run_portfolio_backtest
from quantlab.strategies import generate_signal
from quantlab.walkforward import run_walk_forward


DEFAULT_DATA_DIR = Path("data/real_a_share")
STOCKS = {
    "600519": "贵州茅台",
    "000858": "五粮液",
    "601318": "中国平安",
    "600036": "招商银行",
    "300750": "宁德时代",
}


def load_bars(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["date"])
    return frame.set_index("date").sort_index()


def finite_metrics(metrics: dict[str, float]) -> dict[str, float | None]:
    output: dict[str, float | None] = {}
    for key, value in metrics.items():
        number = float(value)
        output[key] = number if math.isfinite(number) else None
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/real_a_share/backtest_report.json"),
    )
    parser.add_argument("--commission-bps", type=float, default=5.0)
    parser.add_argument("--slippage-bps", type=float, default=10.0)
    args = parser.parse_args()

    data_dir = args.data_dir
    if not data_dir.is_absolute():
        data_dir = Path.cwd() / data_dir
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))

    asset_reports: dict[str, Any] = {}
    stock_frame = load_bars(data_dir / "stocks" / "600519_qfq.csv")
    strategies = {
        "buy_hold": ("buy_hold", {}),
        "ma_cross_20_60": ("ma_cross", {"fast": 20, "slow": 60}),
        "rsi_reversion_14": (
            "rsi_reversion",
            {"period": 14, "entry": 30, "exit": 55},
        ),
        "momentum_60": ("momentum", {"lookback": 60, "threshold": 0.0}),
    }
    for label, (strategy_name, params) in strategies.items():
        signal = generate_signal(stock_frame, strategy_name, params)
        result = run_backtest(
            stock_frame,
            signal,
            commission_bps=args.commission_bps,
            slippage_bps=args.slippage_bps,
        )
        asset_reports[label] = {
            "strategy": strategy_name,
            "parameters": params,
            "metrics": finite_metrics(result.metrics),
            "trade_count": result.trade_count,
            "return_observations": int(len(result.returns)),
            "start_date": result.equity.index[0].date().isoformat(),
            "end_date": result.equity.index[-1].date().isoformat(),
        }

    walk_forward = run_walk_forward(
        stock_frame,
        strategy="momentum",
        param_grid={"lookback": [20, 40, 60], "threshold": [0.0, 0.02]},
        train_size=504,
        test_size=63,
        commission_bps=args.commission_bps,
        slippage_bps=args.slippage_bps,
        objective="sharpe",
    )
    walk_forward_report = {
        "strategy": "momentum",
        "parameter_grid": {"lookback": [20, 40, 60], "threshold": [0.0, 0.02]},
        "train_size_bars": 504,
        "test_size_bars": 63,
        "metrics": finite_metrics(walk_forward.metrics),
        "benchmark_metrics": finite_metrics(walk_forward.benchmark_metrics),
        "fold_count": int(len(walk_forward.folds)),
        "oos_return_observations": int(len(walk_forward.returns)),
        "folds": walk_forward.folds.to_dict(orient="records"),
    }

    symbols = list(STOCKS)
    close_prices = pd.concat(
        {
            code: load_bars(data_dir / "stocks" / f"{code}_qfq.csv")["close"]
            for code in symbols
        },
        axis=1,
        join="inner",
    ).dropna()
    rebalance_dates = (
        close_prices.groupby(close_prices.index.to_period("M")).head(1).index
    )
    monthly_weights = pd.DataFrame(
        1.0 / len(symbols),
        index=rebalance_dates,
        columns=symbols,
    )
    portfolio = run_portfolio_backtest(
        close_prices,
        monthly_weights,
        commission_bps=args.commission_bps,
        slippage_bps=args.slippage_bps,
    )
    portfolio_report = {
        "universe": {code: STOCKS[code] for code in symbols},
        "weighting": "equal_weight",
        "rebalance_frequency": "monthly",
        "execution": "next_available_close_after_signal_date",
        "metrics": finite_metrics(portfolio.metrics),
        "benchmark_metrics": finite_metrics(
            {
                "total_return": float(
                    portfolio.benchmark.iloc[-1] / portfolio.benchmark.iloc[0] - 1.0
                )
            }
        ),
        "rebalance_count": int(len(rebalance_dates)),
        "return_observations": int(len(portfolio.returns)),
        "start_date": portfolio.equity.index[0].date().isoformat(),
        "end_date": portfolio.equity.index[-1].date().isoformat(),
    }

    csi300 = load_bars(data_dir / "indices" / "000300_csi300.csv")
    csi300_result = run_backtest(
        csi300,
        generate_signal(csi300, "buy_hold"),
        commission_bps=args.commission_bps,
        slippage_bps=args.slippage_bps,
    )
    csi300_report = {
        "symbol": "sh.000300",
        "name": "沪深300",
        "metrics": finite_metrics(csi300_result.metrics),
        "return_observations": int(len(csi300_result.returns)),
        "start_date": csi300_result.equity.index[0].date().isoformat(),
        "end_date": csi300_result.equity.index[-1].date().isoformat(),
    }

    report = {
        "report_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "provider": manifest["provider"],
        "source_retrieved_at_utc": manifest["retrieved_at_utc"],
        "data_start": manifest["requested_start_date"],
        "data_end": manifest["requested_end_date"],
        "source_manifest_symbols": manifest["symbols"],
        "assumptions": {
            "commission_bps": args.commission_bps,
            "slippage_bps": args.slippage_bps,
            "single_asset_execution": "signal_at_close_next_open_open_to_next_open",
            "portfolio_execution": "signal_at_close_next_available_close_then_close_to_close",
            "cash_return": 0.0,
            "risk_free_rate": 0.0,
            "warning": "Historical in-sample and out-of-sample results are not forecasts or investment recommendations.",
        },
        "kweichow_moutai_strategy_comparison": asset_reports,
        "kweichow_moutai_walk_forward": walk_forward_report,
        "five_stock_monthly_equal_weight_portfolio": portfolio_report,
        "csi300_buy_and_hold": csi300_report,
    }

    output_path = args.output
    if not output_path.is_absolute():
        output_path = Path.cwd() / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "report_file": str(output_path),
                "stock_strategies": {
                    key: value["metrics"]["total_return"]
                    for key, value in asset_reports.items()
                },
                "walk_forward_oos": walk_forward_report["metrics"],
                "five_stock_portfolio": portfolio_report["metrics"],
                "csi300_buy_and_hold": csi300_report["metrics"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

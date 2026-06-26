"""Full backtest of WBTC with different label/threshold configurations."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import ml_backtest, ml_scorer

path = os.path.join(ml_scorer.DATA_DIR, "WBTC_1m.csv")
candles = ml_scorer.load_candles(path)
print(f"Loaded {len(candles)} WBTC bars (21 days)\n")


def sweep(label_cfg, trade_thresholds, tag):
    ml_scorer.TOKEN_TRAIN_CONFIGS["WBTC"] = label_cfg
    print(f"=== {tag} ===")
    print(f"{'Thresh':>6} | {'Trades':>6} | {'WR%':>6} | {'Net PnL':>9} | {'MaxDD':>8} | {'Ret%':>7} | {'/day':>5} | Exits")
    print("-" * 80)
    for t in trade_thresholds:
        ml_backtest.TOKEN_THRESHOLDS["WBTC"] = t
        r = ml_backtest._run_symbol("WBTC", candles, 200.0, 25.0)  # compound_pct=25 (%)
        trades   = r["trades"]
        wr       = r["win_rate"]
        pnl      = r["total_pnl"]
        dd       = r["max_dd"]
        ret      = r["total_return_pct"]
        oos_days = r["oos_days"]
        per_day  = trades / oos_days if oos_days else 0
        ec       = r["exit_counts"]
        print(f"  {t:.2f}  | {trades:6d} | {wr:5.1f}% | ${pnl:8.2f}  | ${dd:7.2f} | {ret:6.2f}%  | {per_day:4.1f}  "
              f"| SL={ec['SL']} TR={ec['TRAIL']} TI={ec['TIME']}")
    print()


# Current config (broken - max prob 0.45, never fires)
print("[CURRENT path_dependent tp=0.8% sl=0.3% h=60]")
sweep(
    {"label_mode": "path_dependent", "tp_label_pct": 0.8, "sl_label_pct": 0.3, "horizon": 60},
    [0.40, 0.45, 0.50],
    "path_dependent tp=0.8 sl=0.3 h=60  (max prob = 0.45 — should be 0 trades)"
)

# Best alternative: max_high tp=0.8% h=60 (max prob = 0.57)
sweep(
    {"label_mode": "max_high", "tp_label_pct": 0.8, "horizon": 60},
    [0.50, 0.52, 0.54, 0.55],
    "max_high tp=0.8% h=60  (max prob = 0.57)"
)

# Restore original
ml_scorer.TOKEN_TRAIN_CONFIGS["WBTC"] = {
    "label_mode": "path_dependent", "tp_label_pct": 0.8, "sl_label_pct": 0.3, "horizon": 60
}
print("WBTC config restored to original path_dependent")

import ml_scorer, os
c = ml_scorer.load_candles(os.path.join(ml_scorer.DATA_DIR, "WBTC_1m.csv"))
print("Bars:", len(c), "  Days:", round(len(c)/1440, 1))
print("First:", c[0]["time"])
print("Last: ", c[-1]["time"])

import csv, datetime, time, os
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "PYTH_1m.csv")
rows = list(csv.DictReader(open(path)))
first = rows[0]   # newest bar (GeckoTerminal CSV is newest-first)
last  = rows[-1]  # oldest bar

first_ts = int(float(first["timestamp"]))
last_ts  = int(float(last["timestamp"]))
age_h = (time.time() - first_ts) / 3600

print(f"Total bars : {len(rows)} ({len(rows)/1440:.1f}d)")
print(f"Newest bar : {datetime.datetime.fromtimestamp(first_ts)}  close={float(first['close']):.6f}")
print(f"Oldest bar : {datetime.datetime.fromtimestamp(last_ts)}   close={float(last['close']):.6f}")
print(f"Age        : {age_h:.2f}h  -> {'FRESH OK' if age_h < 6 else 'STALE - problem!'}")
print(f"Order      : {'NEWEST-FIRST (correct)' if first_ts > last_ts else 'OLDEST-FIRST'}")

"""Diagnose the 401: shows Coinbase's raw error body, checks clock skew,
and tries the JWT with the raw key ID. Read-only — no orders.
"""

import datetime
import email.utils

import requests

import config

BASE = "https://api.coinbase.com"


def main():
    # 1. Public endpoint sanity check (no auth)
    r = requests.get(f"{BASE}/api/v3/brokerage/market/products/BTC-USD", timeout=10)
    print(f"[1] Public endpoint: HTTP {r.status_code} "
          f"(price={r.json().get('price', '?') if r.ok else 'n/a'})")

    # 2. Clock skew vs Coinbase server time (JWTs expire in 2 min)
    server_dt = email.utils.parsedate_to_datetime(r.headers["Date"])
    local_dt = datetime.datetime.now(datetime.timezone.utc)
    skew = (local_dt - server_dt).total_seconds()
    print(f"[2] Clock skew vs Coinbase: {skew:+.1f} seconds "
          f"({'OK' if abs(skew) < 30 else 'TOO LARGE - fix Windows clock!'})")

    # 3. Authenticated call with full error body
    from coinbase import jwt_generator

    path = "/api/v3/brokerage/accounts"
    token = jwt_generator.build_rest_jwt(
        jwt_generator.format_jwt_uri("GET", path),
        config.COINBASE_API_KEY_NAME,
        config.COINBASE_PRIVATE_KEY,
    )
    r = requests.get(
        f"{BASE}{path}",
        headers={"Authorization": f"Bearer {token}"},
        timeout=10,
    )
    print(f"[3] Authenticated /accounts: HTTP {r.status_code}")
    print(f"    Response body: {r.text[:500]}")


if __name__ == "__main__":
    main()

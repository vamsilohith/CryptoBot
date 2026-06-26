"""Check if the key authenticates against the CDP platform API
(api.cdp.coinbase.com) rather than the Advanced Trade API (api.coinbase.com).
"""

import base64
import secrets
import time

import jwt as pyjwt
import requests
from cryptography.hazmat.primitives.asymmetric import ed25519

import config

KEY_ID = config.COINBASE_API_KEY_NAME
raw = base64.b64decode("".join(config.COINBASE_PRIVATE_KEY.split()))
PRIVATE_KEY = ed25519.Ed25519PrivateKey.from_private_bytes(raw[:32])


def probe(host, path):
    now = int(time.time())
    token = pyjwt.encode(
        {"sub": KEY_ID, "iss": "cdp", "nbf": now, "exp": now + 120,
         "uri": f"GET {host}{path}"},
        PRIVATE_KEY,
        algorithm="EdDSA",
        headers={"kid": KEY_ID, "nonce": secrets.token_hex()},
    )
    for attempt in (1, 2):
        try:
            r = requests.get(
                f"https://{host}{path}",
                headers={"Authorization": f"Bearer {token}"},
                timeout=10,
            )
            print(f"{host}{path}\n  -> HTTP {r.status_code} | {r.text[:200]}\n")
            return
        except requests.exceptions.RequestException as e:
            if attempt == 2:
                print(f"{host}{path}\n  -> CONNECTION FAILED: {e}\n")


if __name__ == "__main__":
    probe("api.cdp.coinbase.com", "/platform/v2/evm/accounts")
    probe("api.coinbase.com", "/api/v3/brokerage/key_permissions")
    # Coinbase App (v2) API with the same JWT style
    probe("api.coinbase.com", "/v2/user")

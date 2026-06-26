"""Probe Advanced Trade auth with JWT variants to isolate the 401 cause."""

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

PATH = "/api/v3/brokerage/key_permissions"
URI = f"GET api.coinbase.com{PATH}"


def try_variant(label, iss, sub):
    now = int(time.time())
    token = pyjwt.encode(
        {"sub": sub, "iss": iss, "nbf": now, "exp": now + 120, "uri": URI},
        PRIVATE_KEY,
        algorithm="EdDSA",
        headers={"kid": sub, "nonce": secrets.token_hex()},
    )
    r = requests.get(
        f"https://api.coinbase.com{PATH}",
        headers={"Authorization": f"Bearer {token}"},
        timeout=10,
    )
    print(f"{label}: HTTP {r.status_code} | {r.text[:300]}")


if __name__ == "__main__":
    try_variant("A iss=cdp            ", "cdp", KEY_ID)
    try_variant("B iss=coinbase-cloud ", "coinbase-cloud", KEY_ID)
    try_variant("C iss=key-uuid       ", KEY_ID, KEY_ID)

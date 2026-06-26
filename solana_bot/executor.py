"""Order execution for the Solana momentum bot.

Two modes:
  * PAPER (SOLANA_PAPER=true, default): fills are simulated locally at the
    current GeckoTerminal price + slippage estimate. No wallet or RPC needed.
  * LIVE: swaps are routed through Jupiter v6 Aggregator, signed with the
    wallet private key, and submitted via the Helius RPC.

Jupiter swap flow (live):
  1. GET /v6/quote  — best route for the input/output mint pair
  2. POST /v6/swap  — get a serialized VersionedTransaction
  3. Sign with solders Keypair, send via Helius sendTransaction
  4. Poll getSignatureStatuses until confirmed (up to 30 s)
"""

import base64
import logging
import time
import uuid

import requests

import config

log = logging.getLogger("solana.executor")

JUPITER_QUOTE_URL = "https://api.jup.ag/swap/v1/quote"
JUPITER_SWAP_URL  = "https://api.jup.ag/swap/v1/swap"
USDC_MINT         = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
USDC_DECIMALS     = 6

_paper_usdc: float | None = None
_keypair = None  # solders.keypair.Keypair, loaded lazily


# ---------------------------------------------------------------------------
# Fee helpers (used by strategy.py)
# ---------------------------------------------------------------------------

def estimate_fees(entry_price, exit_price, base_size: float) -> float:
    """Estimated round-trip fee in USDC for a completed trade.

    Jupiter charges ~0.25 % per swap. We also budget half of the slippage
    tolerance as an additional cost on each leg.
    """
    rate = (config.EFFECTIVE_FEE_PCT + config.SLIPPAGE_PCT / 2) / 100.0
    entry_notional = entry_price * base_size
    exit_notional  = exit_price  * base_size
    return (entry_notional + exit_notional) * rate


# ---------------------------------------------------------------------------
# Paper-mode wallet
# ---------------------------------------------------------------------------

def _paper_balance() -> float:
    global _paper_usdc
    if _paper_usdc is None:
        _paper_usdc = config.CAPITAL_USDC
    return _paper_usdc


def _paper_deduct(amount: float):
    global _paper_usdc
    _paper_balance()
    _paper_usdc -= amount


def _paper_credit(amount: float):
    global _paper_usdc
    _paper_balance()
    _paper_usdc += amount


def reset_paper_balance():
    """Reset to starting capital — used by tests."""
    global _paper_usdc
    _paper_usdc = config.CAPITAL_USDC


# ---------------------------------------------------------------------------
# Live wallet helpers
# ---------------------------------------------------------------------------

def _b58decode(s: str) -> bytes:
    ALPHA = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
    n = 0
    for c in s:
        n = n * 58 + ALPHA.index(c)
    result = []
    while n > 0:
        result.append(n & 0xff)
        n >>= 8
    pad = len(s) - len(s.lstrip("1"))
    return bytes([0] * pad + result[::-1])


def _get_keypair():
    global _keypair
    if _keypair is None:
        from solders.keypair import Keypair  # type: ignore
        raw = _b58decode(config.WALLET_PRIVATE_KEY)
        _keypair = Keypair.from_bytes(raw)
    return _keypair


def _wallet_pubkey() -> str:
    return str(_get_keypair().pubkey())


def _rpc(method: str, params: list) -> dict:
    """Send a JSON-RPC request to Helius."""
    payload = {"jsonrpc": "2.0", "id": str(uuid.uuid4()), "method": method, "params": params}
    resp = requests.post(config.HELIUS_RPC_URL, json=payload, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    if "error" in data:
        raise RuntimeError(f"RPC error {method}: {data['error']}")
    return data.get("result", {})


# ---------------------------------------------------------------------------
# Balance queries
# ---------------------------------------------------------------------------

def get_usdc_balance() -> float:
    """Return available USDC balance (paper or on-chain)."""
    if config.PAPER:
        return _paper_balance()

    pubkey = _wallet_pubkey()
    result = _rpc("getTokenAccountsByOwner", [
        pubkey,
        {"mint": USDC_MINT},
        {"encoding": "jsonParsed"},
    ])
    accounts = result.get("value", [])
    if not accounts:
        return 0.0
    raw = accounts[0]["account"]["data"]["parsed"]["info"]["tokenAmount"]["uiAmount"]
    return float(raw or 0)


def get_token_balance(mint: str) -> float:
    """Return on-chain balance for any SPL token."""
    if config.PAPER:
        return 0.0
    pubkey = _wallet_pubkey()
    result = _rpc("getTokenAccountsByOwner", [
        pubkey,
        {"mint": mint},
        {"encoding": "jsonParsed"},
    ])
    accounts = result.get("value", [])
    if not accounts:
        return 0.0
    raw = accounts[0]["account"]["data"]["parsed"]["info"]["tokenAmount"]["uiAmount"]
    return float(raw or 0)


# ---------------------------------------------------------------------------
# Trade execution
# ---------------------------------------------------------------------------

def open_trade(pair, usdc_amount: float, price_feed) -> dict | None:
    """Buy `pair` token with `usdc_amount` USDC.

    Returns a dict with fill_price, token_amount, usdc_spent or None on failure.
    """
    if config.PAPER:
        return _paper_open(pair, usdc_amount, price_feed)
    return _live_swap(
        input_mint=USDC_MINT,
        output_mint=pair.mint,
        input_amount_ui=usdc_amount,
        input_decimals=USDC_DECIMALS,
        output_decimals=pair.decimals,
        usdc_spent=usdc_amount,
        side="buy",
        pair=pair,
    )


def close_trade(pair, token_amount: float, price_feed) -> dict | None:
    """Sell all `token_amount` of `pair` token back to USDC.

    Returns a dict with fill_price, usdc_received or None on failure.
    """
    if config.PAPER:
        return _paper_close(pair, token_amount, price_feed)
    return _live_swap(
        input_mint=pair.mint,
        output_mint=USDC_MINT,
        input_amount_ui=token_amount,
        input_decimals=pair.decimals,
        output_decimals=USDC_DECIMALS,
        usdc_spent=0,
        side="sell",
        pair=pair,
    )


# ---------------------------------------------------------------------------
# Paper mode internals
# ---------------------------------------------------------------------------

def _paper_open(pair, usdc_amount: float, price_feed) -> dict | None:
    price = price_feed.last_price_for(pair.symbol)
    if price <= 0:
        log.warning("No price for %s — skipping open", pair.symbol)
        return None

    balance = _paper_balance()
    usdc_amount = min(usdc_amount, balance * 0.999)
    if usdc_amount <= 0:
        log.warning("Insufficient paper balance (%.2f USDC)", balance)
        return None

    slip = config.SLIPPAGE_PCT / 100.0
    fee_rate = config.EFFECTIVE_FEE_PCT / 100.0
    fill_price   = price * (1 + slip)
    fee_usdc     = usdc_amount * fee_rate
    net_usdc     = usdc_amount - fee_usdc
    token_amount = net_usdc / fill_price

    _paper_deduct(usdc_amount)
    log.info("[PAPER] BUY %s: %.6f tokens @ %.6f USDC (fee %.4f)",
             pair.symbol, token_amount, fill_price, fee_usdc)
    return {"fill_price": fill_price, "token_amount": token_amount, "usdc_spent": usdc_amount}


def _paper_close(pair, token_amount: float, price_feed) -> dict | None:
    price = price_feed.last_price_for(pair.symbol)
    if price <= 0:
        log.warning("No price for %s — skipping close", pair.symbol)
        return None

    slip = config.SLIPPAGE_PCT / 100.0
    fee_rate = config.EFFECTIVE_FEE_PCT / 100.0
    fill_price   = price * (1 - slip)
    gross_usdc   = token_amount * fill_price
    fee_usdc     = gross_usdc * fee_rate
    net_usdc     = gross_usdc - fee_usdc

    _paper_credit(net_usdc)
    log.info("[PAPER] SELL %s: %.6f tokens @ %.6f → %.4f USDC (fee %.4f)",
             pair.symbol, token_amount, fill_price, net_usdc, fee_usdc)
    return {"fill_price": fill_price, "usdc_received": net_usdc}


# ---------------------------------------------------------------------------
# Live mode internals
# ---------------------------------------------------------------------------

def _live_swap(*, input_mint, output_mint, input_amount_ui, input_decimals,
               output_decimals, usdc_spent, side, pair) -> dict | None:
    """Full Jupiter quote → swap → sign → send → confirm cycle.

    On 0x1788 (SlippageToleranceExceeded / early account validation failure),
    retries up to 2 more times with 2× slippage each round.
    On sells, queries the actual on-chain token balance first so the swap
    amount exactly matches what is in the wallet.
    """
    # Use actual on-chain balance for sells to avoid amount-mismatch failures.
    if side == "sell":
        actual = get_token_balance(pair.mint)
        if actual <= 0:
            log.error("No %s tokens found in wallet — cannot close", pair.symbol)
            return None
        # Sell whichever is smaller: recorded amount vs actual balance.
        if actual < input_amount_ui * 0.999:
            log.warning("%s: recorded %.6f tokens but wallet has %.6f — using wallet amount",
                        pair.symbol, input_amount_ui, actual)
        input_amount_ui = min(input_amount_ui, actual)

    slippage_bps = config.SLIPPAGE_BPS
    for attempt in range(3):
        if attempt > 0:
            slippage_bps = slippage_bps * 2
            log.warning("%s: swap retry %d/3 with %d bps slippage", pair.symbol, attempt + 1, slippage_bps)
        try:
            raw_amount = int(input_amount_ui * (10 ** input_decimals))
            quote = _jupiter_quote(input_mint, output_mint, raw_amount, slippage_bps)
            if not quote:
                continue

            signed_tx_b64 = _jupiter_build_and_sign(quote)
            sig = _send_transaction(signed_tx_b64)
            if not sig:
                continue

            confirmed = _wait_confirmed(sig, timeout=30)
            if not confirmed:
                log.error("Transaction %s not confirmed within 30 s", sig)
                continue

            out_amount_ui = int(quote["outAmount"]) / (10 ** output_decimals)
            if side == "buy":
                fill_price = input_amount_ui / out_amount_ui if out_amount_ui else 0
                return {"fill_price": fill_price, "token_amount": out_amount_ui, "usdc_spent": usdc_spent}
            else:
                usdc_received = out_amount_ui
                fill_price = usdc_received / input_amount_ui if input_amount_ui else 0
                return {"fill_price": fill_price, "usdc_received": usdc_received}

        except Exception as exc:
            err_str = str(exc)
            # Retry on any Jupiter custom program error (0x17xx = error 6000-6xxx)
            if "custom program error: 0x17" in err_str and attempt < 2:
                log.warning("%s: Jupiter error %s — retrying with higher slippage",
                            pair.symbol, err_str[err_str.find("0x17"):err_str.find("0x17")+6])
                continue
            log.error("Live swap failed (%s): %s", pair.symbol, exc)
            return None

    return None


def _jupiter_quote(input_mint: str, output_mint: str, amount_raw: int,
                   slippage_bps: int | None = None) -> dict | None:
    params = {
        "inputMint":   input_mint,
        "outputMint":  output_mint,
        "amount":      amount_raw,
        "slippageBps": slippage_bps if slippage_bps is not None else config.SLIPPAGE_BPS,
    }
    resp = requests.get(JUPITER_QUOTE_URL, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    if "error" in data:
        log.error("Jupiter quote error: %s", data["error"])
        return None
    return data


def _jupiter_build_and_sign(quote: dict) -> str:
    """POST to Jupiter /swap, get serialized VersionedTransaction, sign it."""
    from solders.transaction import VersionedTransaction  # type: ignore

    kp = _get_keypair()
    body = {
        "quoteResponse":             quote,
        "userPublicKey":             str(kp.pubkey()),
        "wrapAndUnwrapSol":          True,   # handles routes through SOL as intermediate
        "dynamicComputeUnitLimit":   True,
        "prioritizationFeeLamports": "auto",
    }
    resp = requests.post(JUPITER_SWAP_URL, json=body, timeout=15)
    resp.raise_for_status()
    swap_tx_b64 = resp.json()["swapTransaction"]

    raw = base64.b64decode(swap_tx_b64)
    tx  = VersionedTransaction.from_bytes(raw)
    signed = VersionedTransaction(tx.message, [kp])
    return base64.b64encode(bytes(signed)).decode()


def _send_transaction(signed_b64: str) -> str | None:
    result = _rpc("sendTransaction", [
        signed_b64,
        {"encoding": "base64", "skipPreflight": False, "maxRetries": 3},
    ])
    if isinstance(result, str):
        log.info("Transaction submitted: %s", result)
        return result
    log.error("sendTransaction returned unexpected result: %s", result)
    return None


def _wait_confirmed(sig: str, timeout: int = 30) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        result = _rpc("getSignatureStatuses", [[sig], {"searchTransactionHistory": True}])
        statuses = result.get("value", [None])
        status = statuses[0] if statuses else None
        if status:
            err = status.get("err")
            if err:
                log.error("Transaction %s failed on-chain: %s", sig, err)
                return False
            conf = status.get("confirmationStatus", "")
            if conf in ("confirmed", "finalized"):
                return True
        time.sleep(1.5)
    return False

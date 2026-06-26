"""Force-close stuck positions via Jupiter with high slippage.

Run this when the bot cannot close positions due to 0x1788 errors:

    cd "C:\\Users\\inuga\\OneDrive\\Documents\\Crypto Bot\\solana_bot"
    python force_close.py

The script queries the actual on-chain wallet balance for each token,
then sells whatever it finds back to USDC. Uses 300 bps slippage and
retries up to 1200 bps — far above the bot's normal 100 bps limit.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
import executor
from pairs import PairConfig, MINT_ADDRESS, _DECIMALS

# Tokens to force-close — edit if different positions are stuck
CLOSE_SYMBOLS = ["RAY", "DRIFT"]

# Start at 800 bps; executor retries at 1600 then 3200 bps on any Jupiter 0x17xx error
FORCE_SLIPPAGE_BPS = 800


def main():
    if config.PAPER:
        print("ERROR: SOLANA_PAPER=true in .env — set it to false before running this script.")
        sys.exit(1)

    pubkey = executor._wallet_pubkey()
    print(f"Wallet : {pubkey}")
    print(f"Slippage: {FORCE_SLIPPAGE_BPS} bps (retries escalate to 600 -> 1200 bps)\n")

    # Override slippage so the retry sequence starts at 300 bps
    config.SLIPPAGE_BPS = FORCE_SLIPPAGE_BPS

    closed_any = False
    for symbol in CLOSE_SYMBOLS:
        mint = MINT_ADDRESS.get(symbol)
        if not mint:
            print(f"{symbol}: unknown mint — skipping")
            continue

        balance = executor.get_token_balance(mint)
        if balance <= 0:
            print(f"{symbol}: wallet balance = 0 — already closed or never opened")
            continue

        decimals = _DECIMALS.get(symbol, 6)
        print(f"{symbol}: {balance:.6f} tokens found — closing...")

        pair = PairConfig(symbol=symbol, mint=mint, decimals=decimals)
        result = executor.close_trade(pair, balance, price_feed=None)

        if result:
            print(f"  CLOSED  {symbol}: received {result['usdc_received']:.4f} USDC "
                  f"@ fill price {result['fill_price']:.6f}")
            closed_any = True
        else:
            print(f"  FAILED  {symbol}: could not close — go to jup.ag and swap manually with 3% slippage")

    print()
    usdc = executor.get_usdc_balance()
    print(f"Wallet USDC balance: ${usdc:.2f}")

    if closed_any:
        print("\nPositions closed. Stop the running bot, then restart it with:")
        print("  cd solana_bot && python main.py")
    else:
        print("\nNothing was closed. If tokens are still in the wallet, check jup.ag manually.")


if __name__ == "__main__":
    main()

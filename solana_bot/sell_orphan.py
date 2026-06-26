"""One-shot script: sell the orphaned PYTH tokens back to USDC."""
import config, executor
config.reload()

from pairs import PairConfig

pair = PairConfig(
    symbol="PYTH",
    mint="HZ1JovNiVvGrGNiiYvEozEVgZ58xaU3RKwX8eACQBCt3",
    decimals=6,
    pool_address="",
)

pyth_tokens = executor.get_token_balance(pair.mint)
print(f"Selling {pyth_tokens:.4f} PYTH tokens...")

class _DummyFeed:
    def last_price_for(self, sym):
        return 0.035

fill = executor.close_trade(pair, pyth_tokens, _DummyFeed())
if fill:
    print(f"Sold {pyth_tokens:.4f} PYTH -> {fill['usdc_received']:.4f} USDC @ {fill['fill_price']:.6f}")
    usdc = executor.get_usdc_balance()
    print(f"New USDC balance: {usdc:.2f}")
else:
    print("Sell failed — check error above")

"""Read-only check that the Coinbase API keys in .env work.

Makes no trades: only fetches accounts and the BTC-USD order book.
Run: python verify_keys.py
"""

import config


def main():
    print(f"Key ID:  {config.COINBASE_API_KEY_NAME[:13]}...")
    print(f"Secret:  {'set (' + str(len(config.COINBASE_PRIVATE_KEY)) + ' chars)' if config.COINBASE_PRIVATE_KEY else 'MISSING'}")
    print(f"REST:    {config.REST_URL}\n")

    from coinbase.rest import RESTClient

    client = RESTClient(
        api_key=config.COINBASE_API_KEY_NAME,
        api_secret=config.COINBASE_PRIVATE_KEY,
    )

    # 1. Authenticated market data
    book = client.get_best_bid_ask(product_ids=["BTC-USD"])
    pricebooks = book["pricebooks"] if isinstance(book, dict) else book.pricebooks
    pb = pricebooks[0]
    bid = pb["bids"][0]["price"] if isinstance(pb, dict) else pb.bids[0].price
    ask = pb["asks"][0]["price"] if isinstance(pb, dict) else pb.asks[0].price
    print(f"[OK] Market data: BTC-USD bid={bid} ask={ask}")

    # 2. Account access (proves View permission)
    response = client.get_accounts()
    accounts = response["accounts"] if isinstance(response, dict) else response.accounts
    print(f"[OK] Account access: {len(accounts)} account(s) visible")
    for account in accounts:
        currency = account["currency"] if isinstance(account, dict) else account.currency
        bal = account["available_balance"] if isinstance(account, dict) else account.available_balance
        value = bal["value"] if isinstance(bal, dict) else bal.value
        if float(value) > 0:
            print(f"     {currency}: {value}")

    print("\nKeys are VALID. The bot can read your account and market data.")


if __name__ == "__main__":
    main()

# Scholarly and Institutional Positions

This document is informational and is not a fatwa.

## Strict/prohibitive position

Some scholars and bodies object to cryptocurrency trading because of gharar, maysir/qimar, speculative behavior, unclear intrinsic utility, volatility, regulatory uncertainty, custody/possession ambiguity, and possible use in prohibited activity. In this position the software mode is `strict_block_all_crypto`.

## Conditional-permissibility position

Other analyses consider certain crypto-assets potentially permissible when the asset is lawful, owned, deliverable/possessed, transferable, not debt/interest-bearing, not a derivative, not used for prohibited activity, and traded without manipulation, leverage, margin, shorting, or yield products. In this position the software mode is `conditional_allowlist`, with versioned screening and expiry.

## Research-only position

Where the user lacks scholar-approved screening or is uncertain, the safest mode is `research_only_no_orders`, which permits analysis and paper research but blocks orders.

## Limitations

Institutional rulings are jurisdictional and product-specific. Mapping a ruling for one venue, custody model, or asset to global Binance Spot listings is unsafe without qualified review. The MVP therefore implements a policy engine, not automated religious authority.

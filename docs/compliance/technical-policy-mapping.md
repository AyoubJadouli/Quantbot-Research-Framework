# Technical Policy Mapping

| Technical behavior | Riba | Gharar | Maysir/qimar | Ownership/possession | Manipulation | P0 policy |
|---|---|---|---|---|---|---|
| Spot fully funded buy | low if no interest | depends on asset and custody | depends on intent/strategy | requires available quote and settled delivery | must not manipulate | Allowed only in conditional allowlist paper mode |
| Sell base not owned | low | high | high | violation | possible | Always denied |
| Margin/futures/perps/options | high/derivative concerns | high | high | no spot ownership | possible | Not implemented |
| Earn/staking/lending/yield | riba/yield concern | depends | depends | custody concern | no | Not implemented |
| Blind grid/martingale | no direct interest | high uncertainty | gambling-like | depends | no | Banned |
| Spoofing/layering/wash/self trade | no | deception | unfair | false liquidity | high | Banned |
| Passive limit order | no | execution uncertainty | depends on strategy | must own inventory | must be genuine | Paper-only with no spoof intent |
| LLM-directed order | depends | high operational uncertainty | strategy risk | unsafe authority | unsafe | Forbidden |

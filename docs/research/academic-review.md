# Academic Review

## Deep LOB and order-book predictability

DeepLOB and related LOB papers show that deep networks can predict short-horizon mid-price movements on benchmark or equity LOB datasets. This supports researching L2 features, not deploying a spot-crypto bot. A predicted direction is not the same as a filled, risk-controlled, net-profitable trade.

## Fill probability and adverse selection

Limit orders are exposed to queue position and adverse selection. Public L2 data usually cannot reveal a retail account's precise queue priority. A realistic passive-execution model therefore needs prospective public L2 plus actual order/fill data from Testnet or live controlled experiments before claiming edge.

## Overfitting controls

Financial ML labels often overlap in time. Purged and embargoed validation, chronological holdouts, walk-forward evaluation, bootstrap intervals, multiple-testing ledgers, PBO approximations, and deflated Sharpe calculations are mandatory before accepting results.

## Crypto ML after costs

Recent crypto ML work continues to show that naive directional forecasts can disappear after transaction costs. Cost-aware filters, abstention thresholds, and turnover control are more important than headline accuracy.

## P0 decision

Use tabular ML only as a meta-label filter over a transparent base rule. Deep LOB and reinforcement learning remain P1/P2 research topics requiring prospective L2 data and much stronger execution simulation.

# ExecPlan 0010 Permissive Trade Controller

Objective: add a YAML-controlled permissiveness model that targets more daily paper trades, then tune and validate it across SOL/USDT, BTC/USDT, and a shifted validation period.

Scope:
- dynamic per-day ML threshold controller;
- YAML controls for daily trade target, threshold range, loss weights, strategy loosening, risk loosening, and cost assumptions;
- compact tuning outputs to avoid oversized per-row JSON artifacts;
- automated validation optimizer over YAML-defined permissiveness/strategy/risk profiles;
- SOL/USDT latest 7-month train and 3-month validation;
- BTC/USDT cross-pair 7-month train and 3-month validation;
- SOL/USDT shifted-period validation ending `2026-03-21`.

Non-goals:
- no live trading;
- no signed exchange endpoint;
- no forced broker orders outside approval/risk/compliance gates;
- no claim that daily trading is profitable.

Safety constraints:
- permissiveness is research-only;
- approval path remains paper-only;
- unknown/rejected orders remain penalized;
- results that lose money must not be promoted.

Evidence:
- Added `config/permissiveness.research.yaml`.
- Added `config/permissiveness.aggressive-research.yaml`.
- Added `config/permissiveness.optimizer.yaml`.
- Added `PermissiveDecisionUtilityModel` and `train_permissive_walk_forward`.
- Added `optimize_permissive_validation`.
- Added CLI command: `quantbot train permissive-walk-forward`.
- Added CLI command: `quantbot train permissive-optimizer`.
- Added compact backtest output mode to prevent disk exhaustion during large tuning runs.
- SOL/USDT mild latest 3-month validation: `8` fills, `-8.08006819999929 bps`, max drawdown `10.121263259625923 bps`, underfill `178`.
- SOL/USDT aggressive latest 3-month validation: `375` fills, `-16.972770299999993 bps`, max drawdown `28.788325533084524 bps`, underfill `58`.
- BTC/USDT aggressive latest 3-month validation: `698` fills, `-38.03543870000037 bps`, max drawdown `38.56622413577093 bps`, underfill `6`.
- BTC/USDT mild latest 3-month validation: `8` fills, `-3.4166512000000093 bps`, max drawdown `6.019893431958856 bps`, underfill `179`.
- SOL/USDT aggressive shifted validation ending `2026-03-21`: `353` fills, `-21.05541409999967 bps`, max drawdown `34.41758309999932 bps`, underfill `98`.
- SOL/USDT automated optimizer latest 3-month validation, 12 round-robin trials: objective-selected `trend_follow_two_daily` / `hgb_depth3_t55`, `8` fills, `-1.1372687999999798 bps`, max drawdown `3.720933077961952 bps`, underfill `184`.
- SOL/USDT automated optimizer best raw-return trial: `tight_cost_three_daily` / `hgb_depth3_t55`, `8` fills, `-0.5545716999999506 bps`, max drawdown `1.6837579403516933 bps`, underfill `276`.
- Conclusion: permissiveness increases trade count but worsens validation returns. The best validated result remains no-trade / abstention.

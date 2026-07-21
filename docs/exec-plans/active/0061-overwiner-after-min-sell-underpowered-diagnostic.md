# ExecPlan 0061: OverWiner After-Minimum Underpowered Sell Diagnostic

Status: active

Date: 2026-07-05

## Objective

Run one isolated, support-adjusted diagnostic of ExecPlan 0060 after its v1 campaign stopped
before sell training with 243 July fit episodes and 108 September selection episodes. V2 changes
only campaign identity, output location, the sell-fit minimum from 500 to 200, and the sell
validation minimum from 30 to 60. Every target, feature, split, model, threshold, action,
execution, cost, purge, replay, gate, and safety rule remains byte-for-byte equivalent in value.

This is an underpowered, post-hoc diagnostic selected after observing v1 support. It is never a
promotion candidate, even if its historical gates are positive. It creates no paper, testnet, or
mainnet order authority and its operational action remains `NO_TRADE`.

## Frozen Relationship To V1

The v2 wrapper loads the canonical v1 and v2 YAML files, normalizes exactly these four paths, and
requires the resulting mappings to be identical:

1. `campaign_id` becomes
   `overwiner_after_min_buy_sell_support_adjusted_posthoc_20260705_v2`.
2. `reporting.output_dir` becomes
   `labs/results/overwiner-after-min-buy-sell/support-adjusted-posthoc-20260705-v2`.
3. `sell_policy.minimum_fit_episodes` becomes 200.
4. `sell_policy.minimum_validation_episodes` becomes 60.

Any fifth difference fails before loading market data. V1 source, configuration, plan, and result
artifacts are immutable and must not be edited or overwritten.

The wrapper also verifies these canonical v1 hashes before accepting v2 configuration:

- v1 config: `9c12075baaeec4f4e3b7f9d96c300e6de55e65dff68c31e4d7e37459db0ecc52`
- v1 runner: `b0c2f2177472daca9c32df50879f2349a8342109b5568e07f58b43b08d26a3d8`
- v1 core: `84448451dcc9135c603591ccd016973078b8c0c2f0370b4c254afce313b176d2`
- Plan 0060: `36cca85389aeec3f17e708ff4b82a61a5b6e1c365294d72ecda89e444737f074`
- v1 artifact manifest:
  `2d49cc69277c4c1a2ee1a06bc912e71603527f4da03eeea75ae812fcbea2ab0b`
- v1 summary: `8934b9c14b7e59d227cc2f2f9104045173860e3f4a940b38cea9f1599b5588e4`

Those hashes are copied into every v2 selection and summary payload as immutable lineage.

## Interpretation

- The adjustment is justified only as an underpowered diagnostic because v1 observed 243/108
  episodes after its buy policy was frozen.
- Lowering July fit support from 500 to 200 was chosen after seeing v1 and consumes the same
  history. It cannot repair, supersede, or validate v1.
- Raising the validation minimum from 30 to 60 does not restore pristine evidence; it only makes
  the v2 support contract explicit.
- Positive November, December, or January-June results remain post-hoc historical diagnostics.
  The wrapper replaces any success-like summary status with
  `SUPPORT_ADJUSTED_UNDERPOWERED_POSTHOC_NEVER_PROMOTABLE` and retains the underlying runner
  status separately.

## Implementation

- `config/overwiner-after-min-buy-sell-v2.research.yaml`
- `scripts/train_overwiner_after_min_policy_v2.py`
- output under
  `labs/results/overwiner-after-min-buy-sell/support-adjusted-posthoc-20260705-v2`

The wrapper delegates all model and replay behavior to the v1 runner. During the delegated call it
scopes two additions only: v2 result decoration and source hashing. The v2 config, wrapper, and
this plan must appear in the source hash set before the selection manifest is sealed. The scoped
override is restored even when the run fails.

## Validation And Acceptance

- [ ] The v1 config, Plan 0060, runner, and artifacts retain their pre-v2 SHA-256 hashes.
- [ ] Strict validation proves exactly four allowed configuration differences.
- [ ] `--validate-only` loads and validates the immutable 656,640-row ten-pair panel.
- [ ] Smoke requires a noncanonical output directory and remains non-evidentiary.
- [ ] The selection manifest binds the v2 config, wrapper, and Plan 0061 before its seal.
- [ ] Every result says support-adjusted, underpowered, post-hoc, never promotable, and
  operational `NO_TRADE`.
- [ ] Ruff and strict mypy pass for the wrapper.

## Decision Log

- 2026-07-05: v1 stopped fail-closed with 243 July and 108 September episodes; no sell model or
  final evidence was opened by that stopped path.
- 2026-07-05: authorize one isolated 200/60 diagnostic rather than weakening or rerunning v1.
- 2026-07-05: permanently prohibit promotion because the support adjustment was chosen after
  inspecting v1 support.

# Supervisor

The LLM supervisor is provider-neutral and shadow-only. Allowed actions are NO_CHANGE, RECOMMEND_PAUSE, RECOMMEND_HALT, REQUEST_HUMAN, ANNOTATE_REGIME, and TIGHTEN_RISK_RECOMMENDATION. It cannot affect orders directly.

OCA access uses the same local OAuth and LiteLLM-compatible methods as `OCAStarter`:

- OCA config defaults to `~/cache/OCAStarter/config.yaml`;
- OCA tokens default to `~/cache/OCAStarter/token.json` and stay outside the repository;
- model discovery calls `<oca_base_url>/v1/model/info`;
- supervisor review calls `<oca_base_url>/v1/chat/completions` with `stream: true`;
- each request includes a generated `litellm_session_id` such as `Quantbot-supervisor-<random>`.

Use `quantbot supervisor oca-auth` to create or refresh local OCA tokens and `quantbot supervisor oca-models` to inspect available models. Even when `provider: oca` is enabled, provider errors, missing config, or malformed model output fail closed to `NO_CHANGE`.

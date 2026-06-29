# Execution and Reconciliation

P0 uses a paper broker with idempotent client order IDs. Timeout creates unknown execution state and blocks new orders until reconciled. Paper fills support partial, missed, rejected, stale, and unknown statuses.

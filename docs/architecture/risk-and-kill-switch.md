# Risk and Kill Switch

Risk gates are deterministic and fail closed. Kill switch blocks entries, stops strategy emissions, cancels only safely known unfilled entries in modes supporting cancel, reconciles state, then chooses HOLD_AND_HALT, BOUNDED_EXIT, or MANUAL_REVIEW_REQUIRED.

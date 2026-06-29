from __future__ import annotations
import pandas as pd
from quantbot.domain.signals import SignalProposal, SignalSide
from quantbot.strategy.transparent_baseline import VolatilityBreakoutBaseline

class MetaLabeledStrategy:
    strategy_id = "meta_labeled_vol_breakout_v1"

    def __init__(self, base: VolatilityBreakoutBaseline, model, threshold: float) -> None:
        self.base = base
        self.model = model
        self.threshold = threshold

    def propose(self, row: pd.Series, has_position: bool) -> SignalProposal:
        proposal = self.base.propose(row, has_position)
        if proposal.side != SignalSide.BUY or proposal.abstain:
            return proposal
        if "_meta_probability" in row:
            probability = float(row["_meta_probability"])
        else:
            probability = float(self.model.predict_frame(pd.DataFrame([row.to_dict()]))[0])
        threshold = float(row["_meta_threshold"]) if "_meta_threshold" in row else self.threshold
        if probability < threshold:
            return SignalProposal(
                proposal.symbol, SignalSide.HOLD, proposal.timestamp, proposal.strength_bps, proposal.confidence,
                "meta-label abstain", proposal.strategy_id, abstain=True,
                abstention_reasons=(f"meta_probability_below_threshold:{probability:.4f}<{threshold:.4f}",),
                features_hash=proposal.features_hash,
            )
        return proposal

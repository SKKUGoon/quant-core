"""Execution fill settled by the portfolio ledger."""

from collections.abc import Mapping
from dataclasses import dataclass, field

import pandas as pd


@dataclass(frozen=True)
class Fill:
    session: pd.Timestamp
    asset: str
    quantity: float
    price: float
    reason: str
    phase: str
    fee: float = 0.0
    reference_price: float | None = None
    slippage_cost: float = 0.0
    cost_components: dict[str, float] = field(default_factory=dict)
    commission_cap_applied: bool = False
    order_id: str | None = None
    execution_id: str | None = None
    lot_id: str | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    @property
    def trade_value(self) -> float:
        return self.quantity * self.price

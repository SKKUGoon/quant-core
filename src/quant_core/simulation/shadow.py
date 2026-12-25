"""Pure decision and fill primitives for scheduled paper portfolios."""

from dataclasses import dataclass, replace
from math import isfinite
from statistics import stdev
from collections.abc import Sequence


def standardized_move(move: float, history: Sequence[float], minimum: int) -> float:
    prior = [x for x in history if isfinite(x)]
    if len(prior) < max(2, minimum) or not isfinite(move):
        raise ValueError("Insufficient observations")
    scale = stdev(prior)
    if not scale:
        raise ValueError("Constant history")
    return move / scale


def marked_weights(
    units: Sequence[float], prices: Sequence[float], cash: float
) -> list[float]:
    if not isfinite(cash) or any(not isfinite(p) or p <= 0 for p in prices):
        raise ValueError("Invalid marks")
    values = [q * p for q, p in zip(units, prices, strict=True)]
    nav = sum(values) + cash
    if not isfinite(nav) or nav <= 0:
        raise ValueError("Invalid equity")
    return [v / nav for v in values]


@dataclass(frozen=True)
class PaperOrder:
    quantity: float
    filled: float = 0
    executions: tuple[str, ...] = ()
    cancelled: bool = False

    def apply_fill(self, execution_id: str, quantity: float) -> "PaperOrder":
        if execution_id in self.executions:
            return self
        if (
            not execution_id
            or self.cancelled
            or not all(map(isfinite, (quantity, self.quantity, self.filled)))
            or quantity * self.quantity <= 0
            or abs(self.filled + quantity) > abs(self.quantity)
        ):
            raise ValueError("Invalid execution")
        return replace(
            self,
            filled=self.filled + quantity,
            executions=self.executions + (execution_id,),
        )

    def cancel(self) -> "PaperOrder":
        return replace(self, cancelled=True)

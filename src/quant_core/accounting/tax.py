"""Optional annual realized capital-gains accounting."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from quant_core.accounting.ledger import PortfolioLedger


@dataclass(frozen=True)
class CapitalGainsTaxPolicy:
    rates_by_year: Mapping[int, float]
    due_dates_by_year: Mapping[int, date]
    currency: str
    calendar_timezone: str
    allowance_by_year: Mapping[int, float] = field(default_factory=dict)
    carry_losses_forward: bool = False

    def __post_init__(self) -> None:
        pd.Timestamp("2000-01-01", tz=self.calendar_timezone)
        if not self.currency:
            raise ValueError("Tax currency must be explicit")
        if not self.rates_by_year:
            raise ValueError("At least one annual tax rate is required")
        if any(
            not math.isfinite(rate) or not 0 <= rate <= 1
            for rate in self.rates_by_year.values()
        ):
            raise ValueError("Tax rates must be between zero and one")
        if any(
            not math.isfinite(value) or value < 0
            for value in self.allowance_by_year.values()
        ):
            raise ValueError("Annual allowances must be nonnegative")
        if any(due.year <= year for year, due in self.due_dates_by_year.items()):
            raise ValueError("Tax due dates must follow their tax year")


@dataclass
class AnnualCapitalGainsTaxEngine:
    policy: CapitalGainsTaxPolicy
    realized_by_year: dict[int, float] = field(default_factory=dict)
    finalized_years: set[int] = field(default_factory=set)
    paid_by_year: dict[int, float] = field(default_factory=dict)

    def record_realized_gain(self, sale_row: Mapping[str, object]) -> float:
        if float(sale_row["quantity"]) >= 0:
            raise ValueError("Realized gain requires a committed sale allocation")
        year = (
            pd.Timestamp(sale_row["session"])
            .tz_convert(self.policy.calendar_timezone)
            .year
        )
        if year in self.finalized_years:
            raise ValueError("Cannot add a sale to a finalized tax year")
        if year not in self.policy.rates_by_year:
            raise ValueError(f"Missing tax rate for {year}")
        quantity = -float(sale_row["quantity"])
        gain = (
            quantity * float(sale_row["price"])
            - float(sale_row["acquisition_cost"])
            - float(sale_row["acquisition_fee"])
            - float(sale_row["sale_fee"])
        )
        self.realized_by_year[year] = self.realized_by_year.get(year, 0.0) + gain
        return gain

    def calculate_annual_tax(self, year: int) -> float:
        if year not in self.policy.rates_by_year:
            raise ValueError(f"Missing tax rate for {year}")
        prior_losses = 0.0
        if self.policy.carry_losses_forward:
            for earlier in sorted(
                candidate for candidate in self.realized_by_year if candidate < year
            ):
                prior_losses = max(0.0, prior_losses - self.realized_by_year[earlier])
        taxable = max(
            0.0,
            self.realized_by_year.get(year, 0.0)
            - prior_losses
            - self.policy.allowance_by_year.get(year, 0.0),
        )
        return taxable * self.policy.rates_by_year[year]

    def finalize_tax_year(self, year: int) -> None:
        if year not in self.policy.due_dates_by_year:
            raise ValueError(f"Missing tax due date for {year}")
        self.finalized_years.add(year)

    def pay_due_tax(
        self, through: date, ledger: PortfolioLedger
    ) -> tuple[tuple[int, float], ...]:
        payments = []
        for year in sorted(self.finalized_years):
            if self.policy.due_dates_by_year[year] > through:
                continue
            outstanding = self.calculate_annual_tax(year) - self.paid_by_year.get(
                year, 0.0
            )
            if outstanding > 1e-9:
                ledger.pay_tax(outstanding)
                self.paid_by_year[year] = self.paid_by_year.get(year, 0.0) + outstanding
                payments.append((year, outstanding))
        return tuple(payments)

    def outstanding_liability(self) -> float:
        return sum(
            max(0.0, self.calculate_annual_tax(year) - self.paid_by_year.get(year, 0.0))
            for year in self.realized_by_year
        )

    def annual_rows(self) -> tuple[dict[str, object], ...]:
        return tuple(
            {
                "year": year,
                "realized_gain": self.realized_by_year[year],
                "assessed_tax": self.calculate_annual_tax(year),
                "paid_tax": self.paid_by_year.get(year, 0.0),
                "final": year in self.finalized_years,
            }
            for year in sorted(self.realized_by_year)
        )

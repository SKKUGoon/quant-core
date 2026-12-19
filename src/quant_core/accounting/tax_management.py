"""Thin optional tax hooks for the shared simulation coordinator."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date

from quant_core.accounting.ledger import PortfolioLedger
from quant_core.accounting.tax import AnnualCapitalGainsTaxEngine


class TaxManagementMixin:
    @staticmethod
    def record_committed_sale_allocations(
        tax_engine: AnnualCapitalGainsTaxEngine | None,
        lot_rows: tuple[Mapping[str, object], ...],
    ) -> None:
        if tax_engine is not None:
            for row in lot_rows:
                if float(row["quantity"]) < 0:
                    tax_engine.record_realized_gain(row)

    @staticmethod
    def pay_due_annual_tax(
        tax_engine: AnnualCapitalGainsTaxEngine | None,
        through: date,
        ledger: PortfolioLedger,
    ) -> tuple[tuple[int, float], ...]:
        return () if tax_engine is None else tax_engine.pay_due_tax(through, ledger)

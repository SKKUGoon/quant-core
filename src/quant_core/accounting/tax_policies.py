"""Named, explicit tax scenarios for repeatable simulation reports."""

from __future__ import annotations

from datetime import date

from quant_core.accounting.tax import CapitalGainsTaxPolicy


def japan_npr_policy(first_year: int, last_year: int) -> CapitalGainsTaxPolicy:
    """Apply the requested 20% annual realized-capital-gain simulation scenario."""
    if first_year > last_year:
        raise ValueError("First tax year must not follow last tax year")
    years = range(first_year, last_year + 1)
    return CapitalGainsTaxPolicy(
        rates_by_year={year: 0.20 for year in years},
        due_dates_by_year={year: date(year + 1, 1, 2) for year in years},
        currency="USD",
        calendar_timezone="America/New_York",
        allowance_by_year={year: 0.0 for year in years},
        carry_losses_forward=False,
    )

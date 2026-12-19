"""Prepare execution data; revision selection is explicit and shared."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime

import pandas as pd

from quant_core.market.market_data import MarketData


class SimulationInputsBuilder:
    def __init__(
        self,
        market_data: MarketData | None,
        assets: Iterable[str],
        *,
        point_in_time_execution: bool = False,
    ) -> None:
        self.point_in_time_execution = point_in_time_execution
        self.market_data = market_data
        self.assets = tuple(assets)

    def select_latest_interval_values(
        self,
        start: pd.Timestamp,
        as_of: pd.Timestamp,
        assets: set[str],
        name: str,
    ) -> pd.DataFrame:
        if self.market_data is None:
            raise ValueError("MarketData is required to select interval values.")
        rows = [
            {
                "asset": bar.asset,
                "start": bar.start,
                "end": bar.end,
                "known_time": bar.known_time,
                "value": bar.value,
            }
            for bar in self.market_data.get(start, as_of, True)
            if bar.asset in assets
            and start <= bar.start < as_of
            and (not self.point_in_time_execution or bar.known_time <= bar.end)
        ]
        if not rows:
            raise ValueError(
                f"MarketData has no requested {name} data available in range."
            )
        return (
            pd.DataFrame(rows)
            .sort_values(["asset", "start", "end", "known_time"])
            .drop_duplicates(["asset", "start", "end"], keep="last")
            .sort_values(["start", "asset"])
        )

    def build_price_frame(
        self,
        start: pd.Timestamp | datetime | None,
        as_of: pd.Timestamp | datetime,
        assets: Iterable[str],
    ) -> pd.DataFrame:
        if self.market_data is None:
            raise ValueError("MarketData is required to build prices.")
        report_time = pd.Timestamp(as_of)
        if report_time.tzinfo is None:
            raise ValueError("as_of must be timezone-aware.")
        range_start = (
            min(bar.start for bar in self.market_data)
            if start is None
            else pd.Timestamp(start)
        )
        if range_start.tzinfo is None:
            raise ValueError("start must be timezone-aware when provided.")

        asset_list = list(assets)
        requested_assets = set(asset_list)
        latest_vintages = self.select_latest_interval_values(
            range_start, report_time, requested_assets, "prices"
        )
        duplicate_asset_times = latest_vintages.duplicated(["asset", "start"])
        if duplicate_asset_times.any():
            duplicate = latest_vintages.loc[duplicate_asset_times].iloc[0]
            raise ValueError(
                "PortfolioSimulator requires one interval per asset/start: "
                f"asset={duplicate['asset']!r}, start={duplicate['start']!r}."
            )
        prices = latest_vintages.pivot(
            index="start",
            columns="asset",
            values="value",
        )
        missing_assets = requested_assets.difference(prices.columns)
        if missing_assets:
            raise ValueError(
                f"MarketData is missing requested assets: {sorted(missing_assets)}"
            )
        prices = prices.loc[:, asset_list]
        common = prices.dropna()
        if (
            not common.empty
            and prices.loc[common.index[0] : common.index[-1]].isna().any().any()
        ):
            raise ValueError(
                "Interior price gaps must not silently remove trading sessions."
            )
        prices = common
        if prices.empty:
            raise ValueError("Requested assets have no common price history.")
        if (prices <= 0.0).any().any():
            raise ValueError("Strategic allocation prices must be positive.")
        return prices

    def build_event_frame(
        self,
        start: pd.Timestamp | datetime | None,
        as_of: pd.Timestamp | datetime,
        event_assets_by_price_asset: Mapping[str, str] | None,
        trading_times: pd.DatetimeIndex,
        event_name: str,
    ) -> pd.DataFrame:
        event_frame = pd.DataFrame(
            0.0,
            index=trading_times,
            columns=list(self.assets),
        )
        if event_assets_by_price_asset is None:
            return event_frame
        if self.market_data is None:
            raise ValueError("MarketData is required to load corporate actions.")

        normalized_mapping = {
            str(price_asset).strip(): str(event_asset).strip()
            for price_asset, event_asset in event_assets_by_price_asset.items()
        }
        if set(normalized_mapping) != set(self.assets):
            raise ValueError(
                f"{event_name} mapping must define every allocation price asset."
            )
        if any(not event_asset for event_asset in normalized_mapping.values()):
            raise ValueError(f"{event_name} mapping contains an empty event asset.")
        if len(set(normalized_mapping.values())) != len(normalized_mapping):
            raise ValueError(f"{event_name} event assets must be unique.")

        report_time = pd.Timestamp(as_of)
        range_start = (
            min(bar.start for bar in self.market_data)
            if start is None
            else pd.Timestamp(start)
        )
        requested_event_assets = set(normalized_mapping.values())
        latest_vintages = self.select_latest_interval_values(
            range_start, report_time, requested_event_assets, event_name
        )
        if latest_vintages.duplicated(["asset", "start"]).any():
            duplicate = latest_vintages.loc[
                latest_vintages.duplicated(["asset", "start"])
            ].iloc[0]
            raise ValueError(
                f"PortfolioSimulator requires one {event_name} interval per "
                f"asset/start: asset={duplicate['asset']!r}, "
                f"start={duplicate['start']!r}."
            )
        available_event_assets = set(latest_vintages["asset"])
        missing_event_assets = requested_event_assets.difference(available_event_assets)
        if missing_event_assets:
            raise ValueError(
                f"MarketData is missing requested {event_name} assets: "
                f"{sorted(missing_event_assets)}"
            )

        values_by_event_asset = latest_vintages.pivot(
            index="start",
            columns="asset",
            values="value",
        ).reindex(index=trading_times, fill_value=0.0)
        for price_asset, event_asset in normalized_mapping.items():
            event_frame[price_asset] = values_by_event_asset[event_asset].fillna(0.0)
        if (event_frame < 0.0).any().any():
            raise ValueError(f"{event_name} values must be non-negative.")
        return event_frame

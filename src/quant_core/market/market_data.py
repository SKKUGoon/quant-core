"""Chronological storage and retrieval for market bars."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from datetime import datetime

import pandas as pd

from quant_core.market.types import Bar

logger = logging.getLogger(__name__)


class MarketData:
    """Own a chronological collection of completed market bars."""

    def __init__(self, bars: Iterable[Bar]) -> None:
        self.bars = sorted(
            bars,
            key=lambda bar: (bar.end, bar.asset, bar.start, bar.known_time),
        )
        self._remove_exact_duplicate_bars()

    def _remove_exact_duplicate_bars(self) -> None:
        duplicate_count = 0
        write_position = 0
        previous_bar: Bar | None = None
        previous_identity: tuple[object, ...] | None = None

        for bar in self.bars:
            identity = (bar.asset, bar.start, bar.end, bar.known_time)
            if identity == previous_identity:
                if bar != previous_bar:
                    raise ValueError(
                        "market data contains conflicting bars for "
                        f"asset/start/end/known_time={identity!r}."
                    )
                duplicate_count += 1
                continue

            self.bars[write_position] = bar
            write_position += 1
            previous_bar = bar
            previous_identity = identity

        del self.bars[write_position:]
        if duplicate_count:
            logger.warning(
                "Removed %d exact duplicate bars from MarketData.",
                duplicate_count,
            )

    def get(
        self,
        start: pd.Timestamp | datetime,
        end: pd.Timestamp | datetime | None,
        check_availability: bool,
    ) -> list[Bar]:
        """Return bars from ``start`` through the optional exclusive ``end``.

        ``start`` always limits the bar's data time. When ``check_availability``
        is true, ``end`` limits the time when the bar became known. Otherwise,
        ``end`` limits the bar's data time. A missing ``end`` returns every bar
        from ``start`` onward.
        """
        range_start = pd.Timestamp(start)
        range_end = None if end is None else pd.Timestamp(end)
        if range_start.tzinfo is None or (
            range_end is not None and range_end.tzinfo is None
        ):
            raise ValueError("market data range must be timezone-aware.")
        if range_end is not None and range_start > range_end:
            raise ValueError("market data range start must not be after end.")

        return [
            bar
            for bar in self.bars
            if bar.end >= range_start
            and (
                range_end is None
                or (
                    bar.known_time < range_end
                    if check_availability
                    else bar.end < range_end
                )
            )
        ]

    def to_frame(self) -> pd.DataFrame:
        """Return bars as a DataFrame indexed by end, asset, and start."""
        columns = [
            "end",
            "asset",
            "start",
            "known_time",
            "group",
            "value",
        ]
        rows = [
            {
                "end": bar.end,
                "asset": bar.asset,
                "start": bar.start,
                "known_time": bar.known_time,
                "group": bar.group,
                "value": bar.value,
            }
            for bar in self.bars
        ]
        frame = pd.DataFrame(rows, columns=columns)
        return frame.set_index(["end", "asset", "start"]).sort_index()

    def snapshot_frame(
        self,
        snapshot_times: Iterable[pd.Timestamp | datetime],
    ) -> pd.DataFrame:
        """Return the latest available Bar for every asset at each snapshot."""
        columns = [
            "snapshot_time",
            "available_bar_count",
            "asset",
            "group",
            "start",
            "end",
            "known_time",
            "value",
        ]
        times = [pd.Timestamp(value) for value in snapshot_times]
        if any(pd.isna(value) or value.tzinfo is None for value in times):
            raise ValueError("snapshot times must be timezone-aware.")
        source_bars = sorted(self.bars, key=lambda bar: bar.known_time)
        latest_by_asset: dict[str, Bar] = {}
        source_position = 0
        rows_by_position: dict[int, list[dict[str, object]]] = {}
        for position in sorted(range(len(times)), key=times.__getitem__):
            snapshot_time = times[position]
            while (
                source_position < len(source_bars)
                and source_bars[source_position].known_time < snapshot_time
            ):
                bar = source_bars[source_position]
                previous = latest_by_asset.get(bar.asset)
                if previous is None or (bar.known_time, bar.end) > (
                    previous.known_time,
                    previous.end,
                ):
                    latest_by_asset[bar.asset] = bar
                source_position += 1
            rows_by_position[position] = [
                {
                    "snapshot_time": snapshot_time,
                    "available_bar_count": source_position,
                    "asset": asset,
                    "group": bar.group,
                    "start": bar.start,
                    "end": bar.end,
                    "known_time": bar.known_time,
                    "value": bar.value,
                }
                for asset, bar in sorted(latest_by_asset.items())
            ]
        return pd.DataFrame(
            [
                row
                for position in range(len(times))
                for row in rows_by_position[position]
            ],
            columns=columns,
        )

    def __iter__(self) -> Iterator[Bar]:
        return iter(self.bars)

    def __len__(self) -> int:
        return len(self.bars)


__all__ = ["MarketData"]

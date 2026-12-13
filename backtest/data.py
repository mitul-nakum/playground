"""Causal tick-to-OHLCV data ingestion utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

DEFAULT_DATA_PATH = Path("data") / "btcusd-tick-2026-11-01-2026-12-01.csv"


def stream_ticks_to_ohlc(
    csv_path: str | Path = DEFAULT_DATA_PATH,
    timeframe_minutes: int = 15,
    max_ticks: Optional[int] = None,
) -> pd.DataFrame:
    """Strictly causal tick-by-tick aggregator into OHLCV bars."""
    tf_ms = timeframe_minutes * 60 * 1000
    bars: list[dict] = []
    cur_bucket: Optional[int] = None
    o = h = l = c = v = 0.0

    chunksize = 200_000
    seen = 0
    for chunk in pd.read_csv(csv_path, chunksize=chunksize):
        for row in chunk.itertuples(index=False):
            ts = int(row.timestamp)
            mid = 0.5 * (float(row.askPrice) + float(row.bidPrice))
            vol = float(row.askVolume) + float(row.bidVolume)
            bucket = (ts // tf_ms) * tf_ms

            if cur_bucket is None:
                cur_bucket = bucket
                o = h = l = c = mid
                v = vol
            elif bucket != cur_bucket:
                bars.append(
                    {
                        "datetime": pd.to_datetime(cur_bucket, unit="ms", utc=True),
                        "open": o,
                        "high": h,
                        "low": l,
                        "close": c,
                        "volume": v,
                    }
                )
                cur_bucket = bucket
                o = h = l = c = mid
                v = vol
            else:
                if mid > h:
                    h = mid
                if mid < l:
                    l = mid
                c = mid
                v += vol

            seen += 1
            if max_ticks is not None and seen >= max_ticks:
                break
        if max_ticks is not None and seen >= max_ticks:
            break

    if cur_bucket is not None:
        bars.append(
            {
                "datetime": pd.to_datetime(cur_bucket, unit="ms", utc=True),
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": v,
            }
        )

    df = pd.DataFrame(bars)
    if not df.empty:
        df.set_index("datetime", inplace=True)
    return df

"""Batched S&P 500 research scan, with explicit partial/missing-data coverage."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import pandas as pd
from indicators import wilder_rsi
from market_data import (
    ET, get_chart_quote, get_quote, get_fundamentals, get_history, market_status,
    number, quote_from_info, quote_volume_ratio,
)


def history_fields(quote, hist):
    if hist is None:
        return dict(avg_volume20=None, volume_ratio=None, rsi=None, history_time=None)
    # Use the original receipt time when replaying a successful input on restart.
    received = hist.attrs.get("received_at")
    today = datetime.fromisoformat(received).astimezone(ET).date() if received else market_status()["now"].date()
    finished = hist.loc[[stamp.date() < today for stamp in hist.index]]
    avg = number(finished["Volume"].tail(20).mean()) if len(finished) >= 20 else None
    rsi = wilder_rsi(hist["Close"]).iloc[-1]
    quote_received = quote.get("received_at")
    now = datetime.fromisoformat(quote_received) if quote_received else None
    return dict(avg_volume20=avg, volume_ratio=quote_volume_ratio(quote, avg, now),
                rsi=number(rsi), history_time=hist.index[-1].isoformat())


def quote_fields(quote):
    return dict(price=quote["regular"]["price"], quote=quote,
                change_pct=quote["change_pct"], volume=quote["volume"])


def build_record(ticker, force=False):
    quote = get_quote(ticker, force)
    errors = []
    try:
        facts = get_fundamentals(ticker, force)
        facts.pop("raw", None)
    except Exception as exc:
        facts = {"ticker": ticker, "name": ticker}
        errors.append(f"基本面：{exc}")
    try:
        hist = get_history(ticker, force=force)
        technical = history_fields(quote, hist)
    except Exception as exc:
        technical = history_fields(quote, None)
        errors.append(f"技術面：{exc}")
    return {**facts, **quote_fields(quote), **technical, "partial_errors": errors}


def fetch_scan_part(ticker, part):
    """Fetch one component; no silent cache fallback in the recovery queue."""
    if part == "quote":
        return {"quote": get_chart_quote(ticker)}
    if part == "history":
        hist = get_history(ticker, force=True)
        cols = ["Open", "High", "Low", "Close", "Volume"]
        data = hist[cols].to_numpy()
        return {"history": {
            "values": [[number(value) for value in row] for row in data],
            "columns": cols, "index": hist.index.asi8.tolist(),
            "timezone": str(hist.index.tz) if hist.index.tz else None,
            "unit": hist.index.unit, "received_at": hist.attrs.get("received_at"),
        }}
    if part != "facts":
        raise ValueError(f"Unknown scan component: {part}")
    from data_fetcher import get_factor_data
    facts = get_fundamentals(ticker, force=True)
    raw = facts["raw"]
    fd = get_factor_data(ticker, facts)
    result = {"facts": {
        "fields": {k: v for k, v in facts.items() if k != "raw"},
        "factor_data": {k: number(v) if isinstance(v, (float, int)) else v for k, v in fd.items()},
        "earnings": dict(start=number(raw.get("earningsTimestampStart") or raw.get("earningsTimestamp")),
                         confirmed=raw.get("isEarningsDateEstimate") is False),
        "spread": [number(raw.get("bid")), number(raw.get("ask"))],
    }}
    try:
        result["quote"] = dict(quote_from_info(ticker, raw), received_at=facts["received_at"], cache_hit=False)
    except ValueError:
        pass  # A chart quote can be fetched separately if Yahoo omitted the price.
    return result


def restore_history(part):
    if part is None:
        return None
    index = pd.to_datetime(part["index"], unit=part["unit"], utc=bool(part["timezone"]))
    if part["timezone"]:
        index = index.tz_convert(part["timezone"])
    frame = pd.DataFrame(part["values"], index=index, columns=part["columns"], dtype=float)
    frame.attrs.update(received_at=part["received_at"], price_basis="adjusted")
    return frame


def recovered_record(ticker, parts, errors):
    """Build a row from this cycle's inputs only (never fill holes with old data)."""
    quote = parts.get("quote")
    if not quote:
        return None
    facts = parts.get("facts", {})
    hist = restore_history(parts.get("history"))
    row = {**facts.get("fields", {"ticker": ticker, "name": ticker}), **quote_fields(quote),
           **history_fields(quote, hist), "partial_errors": list(errors.values()), "data_status": "fresh"}
    return row, hist, facts


def scan(symbols, progress=None, force=False, batch_size=6):
    records, failures = [], {}
    for start in range(0, len(symbols), batch_size):
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = {pool.submit(build_record, t, force): t for t in symbols[start:start+batch_size]}
            for job in as_completed(jobs):
                ticker = jobs[job]
                try:
                    records.append(job.result())
                except Exception as exc:
                    failures[ticker] = str(exc)
                if progress:
                    progress(len(records) + len(failures), len(symbols), ticker)
    return records, failures


def filter_records(records, ranges, sort_key="market_cap", descending=True):
    selected = []
    for row in records:
        valid = True
        for key, (minimum, maximum) in ranges.items():
            if minimum is None and maximum is None:
                continue
            value = row.get(key)
            if value is None or pd.isna(value):
                valid = False
                break
            if minimum is not None and value < minimum or maximum is not None and value > maximum:
                valid = False
                break
        if valid:
            selected.append(row)
    available = [r for r in selected if r.get(sort_key) is not None]
    missing = [r for r in selected if r.get(sort_key) is None]
    return sorted(available, key=lambda r: r[sort_key], reverse=descending) + missing

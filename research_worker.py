"""Unattended worker: no Streamlit sessions, browser requests, or startup migrations."""
import argparse
import logging
import time
from datetime import datetime, timezone

from market_data import get_sp500
from screener_engine import fetch_scan_part, recovered_record, restore_history
from research_store import ResearchStore
from research_pipeline import score_records, persist_scan, market_sentiment
from research_recovery import BENCHMARK, RecoveryQueue, advance_observation, new_cycle

LOG = logging.getLogger("research_worker")
INTERVAL = 3600


def _publish(store, queue, clock):
    state, items = queue.state, store.recovery_items(full=True)
    universe = state["universe"]
    raw_rows, inputs, failures = [], {}, {}
    updated, new_prices = set(), set()
    prior_revision = state["published_revision"]
    previous = store.latest(background=True) or store.latest() or {}
    old = {r["ticker"]: r for r in previous.get("records", [])}
    for ticker in state["symbols"]:
        item = items.get(ticker, {})
        value = recovered_record(ticker, item.get("data", {}), item.get("errors", {}))
        if value is None:
            failures[ticker] = ("；".join(item.get("errors", {}).values())
                                or ("本輪沒有觀測；回補已結束" if state["finished"] else "尚待回補"))
            continue
        row, hist, facts = value
        raw_rows.append(row)
        inputs[ticker] = hist, facts
        if item["revision"] > prior_revision:
            updated.add(ticker)
            if hist is not None:
                new_prices.add(ticker)
    if not raw_rows:
        return None

    spy = restore_history(items.get(BENCHMARK, {}).get("data", {}).get("history"))
    records, prices = score_records(raw_rows, universe, inputs=inputs, spy=spy,
                                    price_tickers=new_prices, store=store)
    observations = store.observed_inputs()
    score_tickers = set()
    for row in records:
        ticker = row["ticker"]
        if ticker in updated:
            watermark, changed = advance_observation(observations.get(ticker, {}), row["factors"])
            if watermark:
                observations[ticker] = watermark
            if changed:
                score_tickers.add(ticker)
    # Older rows are for display only; no old fields fill gaps in this cycle's rows.
    for ticker in failures:
        if ticker in old:
            row = old[ticker]
            records.append({**row, "data_status": "last_success",
                            "last_success_at": row.get("last_success_at") or
                            (row.get("quote") or {}).get("received_at") or previous.get("time")})
    members = set(universe["symbols"])
    state["summary"]["cached"] = sum(r["ticker"] in members and r["data_status"] == "last_success"
                                    for r in records)
    refresh_sentiment = not state.get("sentiment_checked") and state["gate"] <= clock()
    if refresh_sentiment or not state.get("sentiment"):
        state["sentiment"] = market_sentiment(previous.get("sentiment"), refresh=refresh_sentiment)
    state["sentiment_checked"] = state.get("sentiment_checked", False) or refresh_sentiment
    state["published_revision"] = state["revision"]
    stamp = persist_scan(records, prices, universe, failures, background=True, store=store,
                         sentiment=state["sentiment"], recovery=state, score_tickers=score_tickers,
                         alert_tickers=updated, prior_observations=observations)
    LOG.info("Published recovery cycle: %d fresh, %d cached, %d without new quotes, %d new score snapshots",
             len(raw_rows), len(records) - len(raw_rows), len(failures), len(score_tickers))
    return {"time": stamp, "records": len(raw_rows), "failures": len(failures), "scores": len(score_tickers)}


def run_once(store=None, *, clock=time.time, sleep=time.sleep, interval=INTERVAL):
    store = store or ResearchStore()
    # Session advisory lock is released automatically on exit/crash.
    with store.connect() as lock:
        lock.autocommit = True
        if not lock.execute("SELECT pg_try_advisory_lock(72190431)").fetchone()[0]:
            return {"skipped": True, "reason": "另一個背景工作正在執行"}
        try:
            now = clock()
            state = store.recovery_state()
            if not state or state["finished"]:
                completed = store.status().get("completed_at")
                last_done = datetime.fromisoformat(completed).timestamp() if isinstance(completed, str) else 0
                next_cycle = max(last_done, (state or {}).get("started", 0)) + interval
                next_cycle = max(next_cycle, (state or {}).get("gate", 0))
                if now < next_cycle:
                    return {"skipped": True, "reason": "未到下一輪全域更新時間", "wait": next_cycle - now}
                store.mark_worker()
                state = new_cycle(get_sp500(force=True), store.settings().get("watchlist", []), now, state)
                store.save_recovery(state, reset=True)
                items = {}
                LOG.info("Started background cycle: %d S&P constituents", len(state["universe"]["symbols"]))
            else:
                wake = min(state.get("wake", now), state["expires"])
                if now < wake:
                    return {"skipped": True, "wait": wake - now}
                items = store.recovery_items()

            queue = RecoveryQueue(state, items, store.save_recovery, fetch_scan_part, clock, sleep,
                                  load_item=store.recovery_item)
            queue.step()
            pending = queue.pending()
            previous_summary = state.get("summary") or {}
            state["summary"] = queue.status()
            state["summary"]["cached"] = previous_summary.get("cached", 0)
            state["finished"] = not pending
            state["summary"]["finished"] = state["finished"]
            state["wake"] = min(state["expires"], max(state["gate"], pending[0][0])) if pending else clock()
            first_pass_done = state["finished"] or all(ticker in items for ticker in state["symbols"])
            throttled_with_results = state["gate"] > clock() and state["summary"]["fresh"] >= 20
            result = None
            if (first_pass_done or throttled_with_results) and state["revision"] != state["published_revision"]:
                result = _publish(store, queue, clock)
            if result is None:
                store.save_recovery(state)
                if state["finished"] and state["published_revision"] < 0:
                    store.mark_worker(error="本輪沒有新報價；保留最近成功結果。")
            return {"wait": max(1, state["wake"] - clock()) if pending else 60,
                    "pending": len(pending), **(result or {})}
        except Exception as exc:
            # Never log a driver exception's credential-bearing connection string.
            store.mark_worker(error=f"{type(exc).__name__}：背景更新失敗，保留最近成功結果")
            LOG.error("Background update failed (%s)", type(exc).__name__)
            raise


def serve(stop=None, interval=INTERVAL):
    while stop is None or not stop.is_set():
        wait = 60
        try:
            wait = min(60, max(1, run_once(interval=interval).get("wait", 60)))
        except Exception as exc:
            LOG.error("Worker attempt unsuccessful (%s); next scheduled attempt will retry", type(exc).__name__)
        if stop is None:
            time.sleep(wait)
        elif stop.wait(wait):
            break


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.once:
        print(run_once())
    else:
        serve()

"""Deterministic clocks and source responses; optional isolated PostgreSQL checks."""
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import MagicMock, patch
import os

import pandas as pd
import psycopg
import requests
from yfinance.exceptions import YFRateLimitError

from market_data import YahooProvider, is_rate_limited
from research_recovery import MAX_AGE, MAX_ATTEMPTS, RecoveryQueue, advance_observation, new_cycle
from research_store import OBSERVATION_KEY, ResearchStore
from research_worker import run_once
from screener_engine import fetch_scan_part, restore_history

UTC = timezone.utc
ORIGINAL = "2026-11-20T20:30:00+00:00"
RECEIPT = "2026-11-20T21:00:00+00:00"


class Clock:
    def __init__(self):
        self.now = datetime.fromisoformat(RECEIPT).timestamp()
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def advance(self, seconds):
        self.now += seconds


def source_part(ticker, part, *, last="2026-11-20", receipt=RECEIPT):
    if part == "history":
        dates = pd.date_range(end=last, periods=220, freq="B", tz="America/New_York")
        values = [[i + 50., i + 54., i + 49., i + 52., float(10**6 + i)] for i in range(len(dates))]
        return {"history": {"values": values, "columns": ["Open", "High", "Low", "Close", "Volume"],
                            "index": dates.asi8.tolist(), "unit": dates.unit,
                            "timezone": "America/New_York", "received_at": receipt}}
    if part != "facts":
        raise AssertionError("No extra quote call should be needed")
    quote = {"regular": {"source_time": ORIGINAL, "price": 275.}, "change_pct": 1.,
             "volume": 5_000_000., "received_at": receipt, "cache_hit": False}
    return {"quote": quote, "facts": {
        "fields": {"ticker": ticker, "name": ticker, "received_at": receipt},
        "factor_data": {"pe_ratio": 20., "pb_ratio": 2., "roe": 11., "rev_growth": 5.,
                        "beta": 1., "rec_mean": 2.0, "financial_period": "2026-09-30",
                        "received_at": receipt},
    }}


class MemoryStore:
    """Persist by value so each call behaves like a new worker process."""
    def __init__(self):
        self.state, self.items, self.observations = None, {}, {}
        self.published, self.previous, self.error = [], None, None
        self.conn = MagicMock()
        self.conn.__enter__.return_value.execute.return_value.fetchone.return_value = (True,)

    def connect(self):
        return self.conn

    def status(self):
        return {"completed_at": self.published[-1]["time"]} if self.published else {}

    def recovery_state(self):
        return deepcopy(self.state)

    def recovery_items(self, *, full=False):
        return {t: deepcopy(i) if full else {k: deepcopy(v) for k, v in i.items() if k != "data"}
                for t, i in self.items.items()}

    def recovery_item(self, ticker):
        return deepcopy(self.items[ticker])

    def save_recovery(self, state, ticker=None, item=None, *, reset=False):
        self.state = deepcopy(state)
        if reset:
            self.items.clear()
        if ticker is not None:
            self.items[ticker] = deepcopy(item)

    def latest(self, **_):
        return deepcopy(self.published[-1] if self.published else self.previous)

    def observed_inputs(self):
        return deepcopy(self.observations)

    def mark_worker(self, error=None):
        self.error = error

    def settings(self):
        return {}

    def earliest(self):
        return datetime.fromisoformat("2026-11-19T00:00:00+00:00")

    def history(self):
        return [], []

    def append(self, records, universe, failures, sentiment, prices, alerts, background,
               *, recovery, score_tickers, prior_observations):
        stamp = datetime.fromtimestamp(recovery["wake"], UTC).isoformat()
        self.published.append(deepcopy(dict(time=stamp, records=records, universe=universe, failures=failures,
                                            scores=score_tickers, prices=prices, alerts=alerts,
                                            background=background, sentiment=sentiment)))
        self.save_recovery(recovery)
        self.observations = deepcopy(prior_observations)
        return stamp


class QueueTests(TestCase):
    def test_yahoo_type_http_response_and_wrapped_errors_are_distinguished(self):
        self.assertTrue(is_rate_limited(YFRateLimitError()))
        response = requests.Response()
        response.status_code = 429
        with self.assertRaises(RuntimeError) as caught:
            try:
                raise requests.HTTPError(response=response)
            except requests.HTTPError as exc:
                raise RuntimeError("transport failed") from exc
        self.assertTrue(is_rate_limited(caught.exception))
        self.assertFalse(is_rate_limited(ValueError("not enough observations")))
        with patch("market_data.yf.Ticker") as ticker:
            stock = ticker.return_value
            stock.get_info.side_effect = YFRateLimitError()
            with self.assertRaises(YFRateLimitError):
                YahooProvider().quote("A")
            stock.fast_info.last_price.assert_not_called()
            stock.history.side_effect = YFRateLimitError()
            with self.assertRaises(YFRateLimitError):
                YahooProvider().history("A")
            self.assertTrue(stock.history.call_args.kwargs["raise_errors"])

    def test_one_summary_supplies_quote_and_factors_with_original_times(self):
        raw = {"regularMarketPrice": 100.0, "regularMarketTime": ORIGINAL, "trailingPE": 14.0}
        facts = {"ticker": "A", "raw": raw, "received_at": RECEIPT, "financial_period": None}
        with patch("screener_engine.get_fundamentals", return_value=facts) as fetch, \
             patch("data_fetcher.get_fundamentals") as extra:
            parts = fetch_scan_part("A", "facts")
        fetch.assert_called_once_with("A", force=True)
        extra.assert_not_called()
        self.assertEqual(parts["quote"]["regular"]["source_time"], ORIGINAL)
        self.assertEqual(parts["quote"]["received_at"], RECEIPT)
        self.assertEqual(parts["facts"]["factor_data"]["pe_ratio"], 14)
        hist = restore_history(source_part("A", "history")["history"])
        self.assertEqual(hist.attrs["received_at"], RECEIPT)
        self.assertEqual(hist.index[-1].isoformat(), "2026-11-20T00:00:00-05:00")

    def test_503_ticker_recovery_does_not_recall_318_successes(self):
        clock = Clock()
        symbols = [f"T{i}" for i in range(503)]
        initial = set(symbols[:318])
        calls, hits = [], set()
        saved = MemoryStore()
        state = new_cycle({"symbols": symbols}, [], clock())

        def fetch(ticker, part):
            calls.append((ticker, part))
            if ticker == symbols[318] and not hits:
                hits.add(ticker)
                raise YFRateLimitError()
            return {"facts": True, "quote": True} if part == "facts" else {part: True}

        queue = RecoveryQueue(state, {}, saved.save_recovery, fetch, clock, clock.sleep)
        while not hits:
            self.assertLessEqual(queue.step(), 32)
        self.assertEqual(queue.status()["fresh"], 318)
        self.assertEqual(queue.status()["total"], 503)
        self.assertEqual(queue.status()["pending"], 185)
        self.assertEqual(queue.step(), 0)
        calls.clear()
        clock.advance(121)
        # Recreate the queue with durable metadata and lazy input loads.
        resumed = RecoveryQueue(saved.recovery_state(), saved.recovery_items(), saved.save_recovery,
                                fetch, clock, clock.sleep, load_item=saved.recovery_item)
        while resumed.pending():
            self.assertGreater(resumed.step(), 0)
        self.assertEqual(resumed.status()["fresh"], 503)
        self.assertFalse(initial & {ticker for ticker, part in calls})
        self.assertEqual(sum(ticker == symbols[318] and part == "facts" for ticker, part in calls), 1)

    def test_backoff_grows_honors_retry_after_and_exhausts_missing_parts(self):
        clock, saved = Clock(), MemoryStore()
        state = new_cycle({"symbols": []}, [], clock())
        response = requests.Response()
        response.status_code = 429
        response.headers["Retry-After"] = "90"
        attempts = []

        def limited(ticker, part):
            attempts.append((ticker, part, clock()))
            raise requests.HTTPError(response=response)

        queue = RecoveryQueue(state, {}, saved.save_recovery, limited, clock, clock.sleep)
        self.assertEqual(queue.step(), 1)
        self.assertEqual(state["gate"] - clock(), 90.)
        self.assertEqual(state["pace"], .75)
        for expected in (120, 240):
            self.assertEqual(queue.step(), 0)
            clock.now = queue.pending()[0][0]
            self.assertEqual(queue.step(), 1)
            self.assertEqual(state["gate"] - clock(), expected)
        self.assertEqual(len(attempts), MAX_ATTEMPTS)
        self.assertFalse(queue.pending())
        self.assertEqual(queue.status()["fresh"], 0)

    def test_deadline_does_not_clear_global_cooldown_or_start_new_requests(self):
        clock = Clock()
        state = new_cycle({"symbols": ["A"]}, [], clock())
        state["gate"] = state["expires"] + 300
        clock.advance(MAX_AGE)
        queue = RecoveryQueue(state, {}, MagicMock(), MagicMock(), clock, clock.sleep)
        self.assertEqual(queue.step(), 0)
        self.assertFalse(queue.pending())
        self.assertEqual(new_cycle({"symbols": ["A"]}, [], clock(), state)["gate"], state["gate"])

    def test_receipts_loss_and_restoration_of_same_input_are_not_new_scores(self):
        def model(value, date, fetched=RECEIPT):
            return {"Value": {"items": [dict(metric="pe", value_raw=value, input_time=date, fetched_at=fetched)]}}

        known, changed = advance_observation({}, model(20, "財報期間 2026-09-30"))
        self.assertTrue(changed)
        for value, date in ((None, "未知"), (20, "財報期間 2026-09-30"),
                            (17, "財報期間 2026-06-30"), (19, "未知"), (0, "財報期間 2026-12-31")):
            with self.subTest(value=value, date=date):
                self.assertEqual(advance_observation(known, model(value, date, "2027-01-01")), (known, False))
        self.assertTrue(advance_observation(known, model(19, "財報期間 2026-09-30"))[1])
        self.assertTrue(advance_observation(known, model(20, "財報期間 2026-12-31"))[1])


class WorkerRecoveryTests(TestCase):
    def test_cooldown_resume_only_missing_and_cached_rows_keep_their_source_times(self):
        store, clock = MemoryStore(), Clock()
        prior_quote = source_part("C", "facts")["quote"]
        store.previous = {"time": RECEIPT, "records": [{"ticker": "C", "quote": prior_quote, "price": 275.}],
                          "sentiment": {"combined": 55., "combined_fetched_at": RECEIPT}}
        calls, rate_limited = [], False

        def fetch(ticker, part):
            nonlocal rate_limited
            calls.append((ticker, part))
            if ticker == "C":
                raise OSError("unavailable")
            if ticker == "B" and not rate_limited:
                rate_limited = True
                raise YFRateLimitError()
            return source_part(ticker, part)

        def attempt():
            return run_once(store, clock=clock, sleep=clock.sleep)

        with patch("research_worker.get_sp500", return_value={"symbols": ["A", "B", "C"]}) as universe, \
             patch("research_worker.fetch_scan_part", side_effect=fetch), \
             patch("research_worker.market_sentiment", return_value={"combined": None}), \
             patch("research_pipeline.get_history", side_effect=AssertionError("scoring must not fetch history")), \
             patch("research_pipeline.get_fundamentals", side_effect=AssertionError("scoring must not fetch facts")):
            self.assertEqual(attempt()["pending"], 2)
            before = calls[:]
            self.assertTrue(attempt()["skipped"])
            self.assertEqual(calls, before)
            clock.advance(61)
            partial = attempt()
            self.assertEqual((partial["records"], partial["failures"], partial["scores"]), (1, 2, 1))
            self.assertEqual(store.published[-1]["scores"], {"A"})
            cached = next(r for r in store.published[-1]["records"] if r["ticker"] == "C")
            self.assertEqual(cached["data_status"], "last_success")
            self.assertEqual(cached["quote"], prior_quote)
            self.assertEqual(cached["last_success_at"], RECEIPT)
            clock.advance(62)
            result = attempt()
            self.assertEqual((result["records"], result["failures"], result["scores"]), (2, 1, 1))
            self.assertEqual(store.published[-1]["scores"], {"B"})
            self.assertEqual([r for r in store.published[-1]["records"] if r["ticker"] == "C"], [cached])
            self.assertEqual([key for key in calls if key[0] == "A"], [("A", "facts"), ("A", "history")])
            clock.advance(900)
            attempt()
            clock.advance(900)
            attempt()
            self.assertEqual(len(store.published), 2)  # terminal failure creates no new scores or display run
            self.assertEqual(universe.call_count, 1)
            clock.advance(3600)
            fresh_receipt = datetime.fromtimestamp(clock(), UTC).isoformat()
            with patch("research_worker.fetch_scan_part", side_effect=lambda t, p: source_part(t, p, receipt=fresh_receipt)):
                self.assertEqual(attempt()["scores"], 1)
                self.assertEqual(store.published[-1]["scores"], {"C"})  # A/B were fetched again but did not change

    def test_partial_ticker_retries_only_the_failed_component(self):
        store, clock = MemoryStore(), Clock()
        calls = []

        def fetch(ticker, part):
            calls.append((ticker, part))
            if calls.count(("A", "history")) == 1 and (ticker, part) == ("A", "history"):
                raise YFRateLimitError()
            return source_part(ticker, part)

        with patch("research_worker.get_sp500", return_value={"symbols": ["A"]}), \
             patch("research_worker.fetch_scan_part", side_effect=fetch), \
             patch("research_worker.market_sentiment", return_value={"combined": None}) as sentiment:
            partial = run_once(store, clock=clock, sleep=clock.sleep)
            self.assertEqual((partial["records"], partial["pending"]), (1, 1))
            self.assertFalse(sentiment.call_args.kwargs["refresh"])
            self.assertIsNone(store.latest()["records"][0]["history_time"])
            clock.advance(121)
            resumed = run_once(store, clock=clock, sleep=clock.sleep)
            self.assertEqual((resumed["records"], resumed["pending"]), (1, 0))
            self.assertEqual(calls.count(("A", "facts")), 1)
            self.assertEqual(calls.count(("A", "history")), 2)
            self.assertEqual(store.latest()["records"][0]["quote"]["regular"]["source_time"], ORIGINAL)
            self.assertEqual(store.latest()["records"][0]["partial_errors"], [])

    def test_expired_all_failed_cycle_keeps_last_success(self):
        store, clock = MemoryStore(), Clock()
        store.previous = {"time": RECEIPT, "records": [{"ticker": "A"}]}
        with patch("research_worker.get_sp500", return_value={"symbols": ["A"]}), \
             patch("research_worker.fetch_scan_part", side_effect=YFRateLimitError()):
            run_once(store, clock=clock, sleep=clock.sleep)
            clock.advance(MAX_AGE + 1)
            run_once(store, clock=clock, sleep=clock.sleep)
        self.assertFalse(store.published)
        self.assertEqual(store.latest(), store.previous)
        self.assertEqual(store.state["summary"]["fresh"], 0)
        self.assertTrue(store.state["finished"])
        self.assertIn("沒有新報價", store.error)


@skipUnless(os.environ.get("RECOVERY_TEST_DSN"), "requires a disposable PostgreSQL test database")
class PostgresRecoveryTests(TestCase):
    def test_checkpoint_coverage_and_score_watermark_commit_atomically(self):
        class TestStore(ResearchStore):
            def connect(self):
                return psycopg.connect(os.environ["RECOVERY_TEST_DSN"])

        store = TestStore()
        with store.connect() as conn:
            conn.execute(Path("schema/scientific_research.sql").read_text())
        state = {"summary": {"fresh": 1, "total": 2}, "published_revision": 1}
        checkpoint = {"available": ["quote"], "attempts": {}, "data": {"quote": {"price": 98.}}}
        store.save_recovery(state, reset=True)
        store.save_recovery(state, "A", checkpoint)
        self.assertEqual(TestStore().recovery_item("A"), checkpoint)
        self.assertNotIn("data", store.recovery_items()["A"])
        records = [{"ticker": "A", "data_status": "fresh", "factors": {"composite": .5}},
                   {"ticker": "B", "data_status": "last_success", "factors": {"composite": 1.2}}]
        original = store._setting

        def fail(conn, key, value):
            if key == OBSERVATION_KEY:
                raise RuntimeError("simulated failure")
            original(conn, key, value)

        new_state = {**state, "published_revision": 2}
        args = (records, {"symbols": ["A", "B"]}, {"B": "rate limited"}, {}, [], [])
        with patch.object(store, "_setting", side_effect=fail), self.assertRaises(RuntimeError):
            store.append(*args, background=True, recovery=new_state, score_tickers={"A"},
                         prior_observations={"A": {}})
        self.assertIsNone(store.latest())
        self.assertEqual(store.statistics()["count"], 0)
        self.assertEqual(store.recovery_state()["published_revision"], 1)
        stamp = store.append(*args, background=True, recovery=new_state, score_tickers={"A"},
                             prior_observations={"A": {}})
        self.assertEqual(store.status()["coverage"], .5)
        self.assertEqual(store.statistics(), {"count": 1, "first": stamp})
        self.assertEqual(store.history()[0][0]["ticker"], "A")
        self.assertGreater(datetime.fromisoformat(stamp), datetime.fromisoformat(ORIGINAL))
        self.assertEqual(store.recovery_state()["published_revision"], 2)
        self.assertEqual(store.observed_inputs(), {"A": {}})
        store.append(*args, background=True, recovery=new_state, score_tickers=set(),
                     prior_observations={"A": {}})
        self.assertEqual(store.statistics()["count"], 1)

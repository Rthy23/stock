"""Bounded, checkpointable Yahoo recovery policy. Times here are scheduling times."""
import logging
import time
from datetime import datetime, timezone

from market_data import is_rate_limited
from scientific_factors import FACTORS, benefit, finite

LOG = logging.getLogger("research_worker")
MAX_ATTEMPTS = 3                    # per missing component, not per successful ticker
MAX_AGE = 2 * 3600
SLICE_VISITS = 32
SLICE_SECONDS = 45                   # no new visit after the budget; in-flight I/O can finish
RETRY_SECONDS = 120
MIN_SPACING = .25
MAX_SPACING = 3.
MAX_COOLDOWN = 600
PARTS = ("facts", "history", "quote")
BENCHMARK = "SPY"


def new_cycle(universe, watchlist, now, prior=None):
    prior = prior or {}
    members = list(dict.fromkeys(universe["symbols"]))
    symbols = members + sorted(set(watchlist) - set(members))
    return {
        "universe": {**universe, "symbols": members}, "symbols": symbols,
        "started": now, "expires": now + MAX_AGE, "finished": False,
        "revision": 0, "published_revision": -1,
        "pace": prior.get("pace", MIN_SPACING), "strikes": prior.get("strikes", 0),
        "gate": prior.get("gate", now), "successes": prior.get("successes", 0),
    }


def missing(item, parts):
    return [part for part in parts if part not in available(item)
            and item["attempts"].get(part, 0) < MAX_ATTEMPTS]


def available(item):
    return item.get("available", item.get("data", {}))


class RecoveryQueue:
    def __init__(self, state, items, checkpoint, fetch, clock=time.time, sleep=time.sleep, *, load_item=None):
        self.state, self.items = state, items
        self.checkpoint, self.fetch = checkpoint, fetch
        self.clock, self.sleep = clock, sleep
        self.load_item = load_item

    def parts(self, ticker):
        return ("history",) if ticker == BENCHMARK and ticker not in self.state["symbols"] else PARTS

    def pending(self):
        if self.state["finished"] or self.clock() >= self.state["expires"]:
            return []
        symbols = list(dict.fromkeys([BENCHMARK, *self.state["symbols"]]))
        result = []
        for ticker in symbols:
            item = self.items.get(ticker)
            if item is None:
                result.append((self.state["started"], ticker))
            elif missing(item, self.parts(ticker)):
                result.append((item["due"], ticker))
        # Prioritize untried tickers before retries; among retries, oldest due first.
        return sorted(result, key=lambda pair: pair[0])

    def _pace(self):
        self.sleep(self.state["pace"])

    def _success(self):
        state = self.state
        state["successes"] += 1
        if state["successes"] >= 12:
            state["pace"] = max(MIN_SPACING, state["pace"] * .75)
            state["strikes"] = max(0, state["strikes"] - 1)
            state["successes"] = 0

    def _limited(self, now, exc):
        state = self.state
        state["strikes"] = min(5, state["strikes"] + 1)
        state["successes"] = 0
        state["pace"] = min(MAX_SPACING, max(.75, state["pace"] * 2))
        delay = min(MAX_COOLDOWN, 60 * 2 ** (state["strikes"] - 1))
        # Some providers propagate the upstream Retry-After; never resume sooner.
        seen = set()
        while exc is not None and id(exc) not in seen:
            seen.add(id(exc))
            headers = getattr(getattr(exc, "response", None), "headers", {})
            retry_after = (headers or {}).get("Retry-After")
            if retry_after:
                try:
                    delay = max(delay, int(retry_after))
                except ValueError:
                    from email.utils import parsedate_to_datetime
                    try:
                        delay = max(delay, parsedate_to_datetime(retry_after).timestamp() - now)
                    except (ValueError, TypeError, OverflowError):
                        pass
            exc = exc.__cause__ or exc.__context__
        state["gate"] = now + delay
        LOG.warning("Yahoo rate limited the background queue; %ds cooldown", delay)

    def step(self, visits=SLICE_VISITS, seconds=SLICE_SECONDS):
        """Checkpoint each attempted source request, even mid-ticker."""
        start = self.clock()
        if self.state["finished"] or start < self.state["gate"]:
            return 0
        deadline = min(start + seconds, self.state["expires"])
        processed = 0
        for due, ticker in self.pending()[:visits]:
            if self.clock() + self.state["pace"] >= deadline or due > self.clock():
                break
            item = self.items.setdefault(ticker, {"data": {}, "attempts": {}, "errors": {},
                                                  "due": due, "revision": 0})
            if "data" not in item:
                item = self.items[ticker] = self.load_item(ticker)
            processed += 1
            # Re-evaluate: a fundamentals response can also provide the quote.
            for part in self.parts(ticker):
                if part not in missing(item, self.parts(ticker)):
                    continue
                if self.clock() + self.state["pace"] >= deadline:
                    return processed
                self._pace()
                item["attempts"][part] = item["attempts"].get(part, 0) + 1
                try:
                    updates = self.fetch(ticker, part)
                except Exception as exc:
                    limited = is_rate_limited(exc)
                    label = {"facts": "基本面", "history": "技術面", "quote": "報價"}[part]
                    item["errors"][part] = f"{label}：{'Yahoo 限流' if limited else type(exc).__name__}"
                    item["due"] = max(item["due"],
                                      self.clock() + RETRY_SECONDS * 2 ** (item["attempts"][part] - 1))
                    if limited:
                        self._limited(self.clock(), exc)
                        item["due"] = max(item["due"], self.state["gate"])
                else:
                    limited = False
                    for name, value in updates.items():
                        if name not in item["data"]:
                            item["data"][name] = value
                            item["errors"].pop(name, None)
                    self.state["revision"] += 1
                    item["revision"] = self.state["revision"]
                    self._success()
                item["available"] = sorted(item["data"])
                self.checkpoint(self.state, ticker, item)
                if limited:
                    return processed
        return processed

    def status(self):
        pending = self.pending()
        symbols = set(self.state["universe"]["symbols"])
        fresh = sum("quote" in available(self.items.get(ticker, {})) for ticker in symbols)
        return {
            "total": len(symbols), "fresh": fresh, "pending": len(pending),
            "not_started": sum(ticker not in self.items for ticker in symbols),
            "cooldown_until": (datetime.fromtimestamp(self.state["gate"], timezone.utc).isoformat()
                               if self.state["gate"] > self.clock() else None),
        }


def advance_observation(prior, model):
    """Keep per-input high-water marks; receipts or re-ranking do not count."""
    result, changed = dict(prior), False
    for group in FACTORS:
        for item in model.get(group, {}).get("items", []):
            if benefit(item) is None:
                continue
            key = f"{group}:{item['metric']}"
            value = finite(item.get("value_raw"))
            stamp = item.get("input_time") or ""
            # Dates are bar dates or source financial periods, never inferred receipt dates.
            date = stamp[5:15] if stamp.startswith("財報期間 ") else stamp[:10]
            date = date if len(date) == 10 and date.replace("-", "").isdigit() else None
            old_date, old_value = result.get(key, (None, None))
            if old_date and (not date or date < old_date):
                continue
            if value != old_value or (old_date and date and date > old_date):
                changed = True
            result[key] = [date, value]
    return result, changed

"""Pre-registered forward test of the 7-day recalibration rule (paper trading only).

`freeze` writes the rule once (forward/rule.json). `pick` scans live Gamma markets that end
7 to 8 days from now and logs the rule's paper bets before they resolve. `score` settles
logged picks once their markets close. Logs are append-only CSV files plus a summary.json.
Nothing here places orders.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from .api import CLOB, DATA, GAMMA, Client
from .fetch import FIDELITIES
from .metrics import bootstrap_ci, expit, fit_recalibration, logit
from .parse import (
    CLEAN_TOL,
    DAY,
    MAX_STALE_DAYS,
    _loads,
    normalise_category,
    parse_history,
    parse_ts,
    price_at_horizon,
)
from .strategy import Costs, expected_and_realised_pnl, run_strategy, time_split

RULE_VERSION = 1
HORIZON_DAYS = 7
WINDOW_DAYS = 1.0  # endDate in [now + 7 days, now + 8 days)
MIN_VOLUME = 20_000.0
MIN_LIFETIME_DAYS = 31.0
PRIMARY_THRESHOLD = 0.0
REPORT_THRESHOLDS = (0.0, 0.02, 0.05)
VERDICT_AFTER = 300  # resolved picks at threshold 0
VOID_GRACE_DAYS = 7.0  # a closed market with an unclean price is void once UMA says resolved
MAX_PAGES = 200  # safety cap on the Gamma listing
CLOCK_SLACK_S = 300  # tolerated clock difference between this runner and Gamma
STUDY_DATA = "data/sample.parquet"
# CLOB /book for a token without an order book (probed live 2026-12-02: unknown token ids and
# the tokens of a resolved market both answer exactly this; a missing token_id answers 400)
NO_BOOK = (404, {"error": "No orderbook exists for the requested token id"})

PICK_COLS = [
    "pick_time_utc",  # this market's decision time: its price cutoff
    "run_time_utc",  # the run's start: the eligibility window
    "market_id",
    "slug",
    "question",
    "category",
    "end_date",
    "volume_at_pick",
    "price",
    "price_ts",
    "yes_bid",
    "yes_ask",
    "no_bid",
    "no_ask",
    "last_trade",
    "yes_book_ts",
    "no_book_ts",
    "p_hat",
    "side",
    "ev",
    "rule_version",
]
RESULT_COLS = [
    "market_id",
    "resolved_time",
    "resolved_time_source",
    "outcome",
    "status",
    "pnl_primary",
    "pnl_at_ask",
]
SEEN_COLS = ["first_seen_utc", "market_id", "decision"]
RUN_COLS = [
    "run_time_utc",
    "markets_scanned",
    "eligible",
    "new_picks",
    "newly_resolved",
    "newly_void",
    "picks_sha256",
    "results_sha256",
    "seen_sha256",
    "rule_sha256",
]
HASHED = ("picks", "results", "seen")


class ForwardError(RuntimeError):
    """Anything that must make the run fail visibly (API down, garbage, tampered log)."""


# ---------------------------------------------------------------- helpers


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _price(x) -> float | None:
    """A probability-like number in [0, 1] (number or numeric string), else None."""
    if isinstance(x, bool):
        return None
    v = _num(x)
    return v if v is not None and 0.0 <= v <= 1.0 else None


def _bool(raw: dict, key: str, where: str) -> bool:
    v = raw.get(key)
    if not isinstance(v, bool):
        raise ForwardError(f"{where}: field {key!r} is not a boolean: {v!r}")
    return v


def _json_list(raw: dict, key: str, where: str) -> list:
    try:
        v = _loads(raw.get(key))
    except (TypeError, ValueError) as e:
        raise ForwardError(f"{where}: field {key!r} is not a JSON list: {e}") from e
    if not isinstance(v, list):
        raise ForwardError(f"{where}: field {key!r} is not a list: {v!r}")
    return v


def _ts(raw: dict, key: str) -> int | None:
    v = raw.get(key)
    return parse_ts(v) if isinstance(v, str) else None


def _fmt(x, nd: int = 6) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return ""
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


# ---------------------------------------------------------------- live client


class LiveClient(Client):
    """api.Client without the disk cache, and loud. get_status_json keeps the HTTP status apart
    from the decoded body: 200, 400 and 404 come back as (status, body) (body is the decoded
    JSON, or the text when it is not JSON; a 200 must be JSON), anything else is retried and
    then raises. get_json returns the body of a 200 and raises on every other status."""

    def __init__(self, min_interval: float = 0.15, retries: int = 6):
        super().__init__(raw_dir=Path("."), min_interval=min_interval, retries=retries)

    def get_status_json(self, url: str, params: dict) -> tuple[int, object]:
        delay = 1.0
        last = "no attempt"
        for _ in range(self.retries):
            self._sleep_for_throttle()
            try:
                r = self._http.get(url, params=params)
                if r.status_code == 200:
                    return 200, r.json()
                if r.status_code in (400, 404):
                    try:
                        return r.status_code, r.json()
                    except ValueError:
                        return r.status_code, r.text
                last = f"HTTP {r.status_code}"
            except (httpx.HTTPError, ValueError) as e:
                last = f"{type(e).__name__}: {e}"
            time.sleep(delay)
            delay = min(delay * 2, 30)
        raise ForwardError(f"request failed after {self.retries} tries: {url} ({last})")

    def get_json(self, url: str, params: dict, cache_key: str | None = None):
        status, body = self.get_status_json(url, params)
        if status != 200:
            raise ForwardError(f"HTTP {status} from {url} {params}: {str(body)[:200]}")
        return body


# ---------------------------------------------------------------- freeze


_REF_ROW = re.compile(r"^\|\s*7\s*\|\s*1c spread \+ 2% fee\s*\|\s*0\.00\s*\|(.*)$", re.M)


def study_reference(results_md: str) -> dict:
    """Threshold-0, 7-day row of the study's out-of-sample strategy table."""
    m = _REF_ROW.search(results_md)
    if not m:
        raise ForwardError("7-day threshold-0 strategy row not found in results.md")
    cells = [c.strip() for c in m.group(1).strip().strip("|").split("|")]
    # columns after threshold: n_test, n_bets, hit_rate, mean_pnl, ci_lo, ci_hi, roi, total_pnl,
    # fit_slope
    if len(cells) != 9:
        raise ForwardError(f"unexpected strategy row in results.md: {m.group(0)}")
    n_test, n_bets, hit, mean, lo, hi, roi, total, _slope = cells
    return {
        "source": "docs/results.md, section 4, horizon 7, 1c spread + 2% fee, threshold 0.00",
        "n_test_markets": int(n_test.replace(",", "")),
        "n_bets": int(n_bets.replace(",", "")),
        "hit_rate": float(hit),
        "mean_pnl": float(mean),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "roi": float(roi),
        "total_pnl": float(total),
    }


def check_reference(ref: dict, df7: pd.DataFrame) -> None:
    """Recompute the study's threshold-0 result from the data and fail if results.md disagrees."""
    train, test, _ = time_split(df7)
    r = run_strategy(train, test, 0.0, Costs())
    got = {
        "n_test_markets": len(test),
        "n_bets": r["n_bets"],
        "hit_rate": round(r["hit_rate"], 3),
        "mean_pnl": round(r["mean_pnl"], 4),
        "ci_lo": round(r["ci_lo"], 4),
        "ci_hi": round(r["ci_hi"], 4),
        "roi": round(r["roi"], 3),
        "total_pnl": round(r["total_pnl"], 2),
    }
    bad = {k: (ref[k], v) for k, v in got.items() if not np.isclose(ref[k], v, atol=1e-9)}
    if bad:
        raise ForwardError(f"results.md differs from a recomputation on the data: {bad}")


def rule_terms() -> dict:
    """Every rule.json section this code executes, as the code executes it. The mapping, the
    study reference and the freeze date come from the data; everything else must equal this."""
    c = Costs()
    terms = {
        "version": RULE_VERSION,
        "description": (
            "Paper-trading forward test of the study's 7-day logistic recalibration rule on live "
            "Polymarket markets. Not trading advice. Any change is a new version with its own "
            "track record."
        ),
        "decision": {
            "side": "Yes or No, whichever has the higher model expected profit per contract after "
            "costs (pmcal.strategy.expected_and_realised_pnl; ties go to Yes)",
            "primary_threshold": PRIMARY_THRESHOLD,
            "bet_when": "ev > primary_threshold",
            "report_thresholds": list(REPORT_THRESHOLDS),
            "report_thresholds_note": "subsets of the same picks filtered on the stored ev, "
            "never separate picks",
            "stake": "one contract per pick",
        },
        "costs": {
            "half_spread": c.half_spread,
            "fee_on_profit": c.fee_on_profit,
            "note": "primary track: entry at price + half_spread, fee on winnings only",
        },
        "universe": {
            "source": "Gamma /markets/keyset, active=true, closed=false",
            "outcomes": ["Yes", "No"],
            "min_volume_usd": MIN_VOLUME,
            "volume_field": "volumeNum (fallback volume), lifetime volume to date",
            "min_lifetime_days": MIN_LIFETIME_DAYS,
            "lifetime": "endDate - startDate (fallback createdAt)",
            "end_date_window_days": [float(HORIZON_DAYS), HORIZON_DAYS + WINDOW_DAYS],
            "window": "endDate in [run_time + 7 days, run_time + 8 days)",
            "once_per_market": "a market is decided once, on the first run that sees it eligible",
        },
        "price": {
            "primary": "Yes price from CLOB /prices-history (interval=max, fidelity 720, "
            "fallback 60), last point at or before pick time",
            "fidelities": list(FIDELITIES),
            "max_stale_days": MAX_STALE_DAYS,
            "stale": "no pick if the last point is older than max_stale_days",
            "secondary": "CLOB /book best bid and best ask for the Yes and No tokens at pick time, "
            "and the last trade price",
            "at_ask_track": "buy the chosen side at its best ask, fee on winnings, no extra "
            "half-spread; missing ask -> n/a",
        },
        "outcome": {
            "rule": "market closed and final Yes price within clean_tol of 1 -> outcome 1, of 0 "
            "-> outcome 0; closed otherwise -> void (excluded from scores, listed); not closed "
            "-> open. Final means after UMA resolution or 7 days after close, as in the study's "
            "use of final prices: a closed market with a clean price settles at once; one with "
            "an unclean price stays open until umaResolutionStatus == resolved or 7 days after "
            "close, then it is void",
            "clean_tol": CLEAN_TOL,
            "void_when": "closed, unclean price, and umaResolutionStatus == resolved or closed "
            f"for at least {VOID_GRACE_DAYS:g} days",
        },
        "evaluation": {
            "first_verdict_after_resolved_picks": VERDICT_AFTER,
            "counted_at_threshold": PRIMARY_THRESHOLD,
            "before": "status interim",
            "early_stop": False,
            "rule_changes": "none; a change is a new rule version with its own track record",
            "ci": "percentile bootstrap of mean pnl per contract (pmcal.metrics.bootstrap_ci, "
            "2000 draws, seed 0)",
        },
    }
    return json.loads(json.dumps(terms))  # the form it has after a round trip through the file


def mapping_terms() -> dict:
    """The non-numeric part of the mapping, as predict() implements it."""
    return {
        "form": "p_hat = expit(intercept + slope * logit(clip(price, 0.01, 0.99)))",
        "fitted_on": (
            f"{STUDY_DATA}, all markets, horizon_days == {HORIZON_DAYS} "
            "(pmcal.metrics.fit_recalibration)"
        ),
    }


def build_rule(data: Path, results_md: Path, today: str | None = None) -> dict:
    if Path(data).as_posix() != STUDY_DATA:
        raise ForwardError(f"the version-1 rule is fitted on {STUDY_DATA}, not {data}")
    df = pd.read_parquet(data)
    d7 = df[df["horizon_days"] == HORIZON_DAYS]
    if d7["market_id"].duplicated().any():
        raise ForwardError("expected one 7-day row per market")
    fit = fit_recalibration(d7["price"], d7["outcome"], groups=d7["market_id"])
    ref = study_reference(Path(results_md).read_text())
    check_reference(ref, d7)
    terms = rule_terms()
    rule = {
        "version": terms.pop("version"),
        "frozen_at": today or datetime.now(UTC).strftime("%Y-%m-%d"),
        "description": terms.pop("description"),
        "mapping": {
            "form": mapping_terms()["form"],
            "intercept": fit.intercept,
            "slope": fit.slope,
            "n": int(fit.n),
            "fitted_on": mapping_terms()["fitted_on"],
            "data_sha256": sha256_file(data),
        },
    }
    return rule | terms | {"study_reference": ref}


def freeze(out: Path, data: Path, results_md: Path, today: str | None = None) -> dict:
    out = Path(out)
    if out.exists():
        raise ForwardError(f"{out} exists; the rule is frozen. A change needs a new version.")
    rule = build_rule(data, results_md, today)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x") as f:  # exclusive create: never overwrite
        f.write(json.dumps(rule, indent=2) + "\n")
    return rule


def load_rule(path: Path) -> dict:
    """The rule file, refused unless every executable section equals what this code runs."""
    rule = json.loads(Path(path).read_text())
    if not isinstance(rule, dict) or rule.get("version") != RULE_VERSION:
        raise ForwardError(f"this code implements rule version {RULE_VERSION}")
    terms = rule_terms()
    extra = set(rule) - set(terms) - {"frozen_at", "mapping", "study_reference"}
    if extra:
        raise ForwardError(f"rule file has sections this code does not know: {sorted(extra)}")
    for key, want in terms.items():
        if rule.get(key) != want:
            raise ForwardError(
                f"rule file section {key!r} differs from what this code executes; "
                "a changed rule needs a new version and its own log"
            )
    m = rule.get("mapping")
    fitted = {"intercept", "slope", "n", "data_sha256"}
    if not isinstance(m, dict) or set(m) != set(mapping_terms()) | fitted:
        raise ForwardError("rule file mapping does not have the version-1 fields")
    for key, want in mapping_terms().items():
        if m[key] != want:
            raise ForwardError(
                f"rule file mapping {key!r} differs from what this code executes; "
                "only the fitted numbers come from the file"
            )
    coef_ok = all(
        isinstance(m[k], float | int) and not isinstance(m[k], bool) and _num(m[k]) is not None
        for k in ("intercept", "slope")
    )
    if not coef_ok or not isinstance(m["n"], int) or isinstance(m["n"], bool) or m["n"] <= 0:
        raise ForwardError("rule file has no finite mapping intercept, slope and n")
    if not (isinstance(m["data_sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", m["data_sha256"])):
        raise ForwardError("rule file mapping data_sha256 is not a sha256")
    return rule


# ---------------------------------------------------------------- decision


def predict(rule: dict, price):
    m = rule["mapping"]
    return expit(m["intercept"] + m["slope"] * logit(price))


def decide(rule: dict, price: float) -> tuple[float, str, float]:
    """(p_hat, side, ev) for one Yes price, using the study's formula."""
    c = rule["costs"]
    costs = Costs(c["half_spread"], c["fee_on_profit"])
    p_hat = float(predict(rule, price))
    ev_y, ev_n, _, _ = expected_and_realised_pnl([price], [0], p_hat, costs)
    if ev_y[0] >= ev_n[0]:
        return p_hat, "Yes", float(ev_y[0])
    return p_hat, "No", float(ev_n[0])


# ---------------------------------------------------------------- universe


@dataclass(frozen=True)
class LiveMarket:
    market_id: str
    slug: str
    question: str
    end_ts: int
    end_date: str
    volume: float
    yes_token: str
    no_token: str
    category_raw: str | None


def parse_live_market(raw: dict, run_ts: float) -> LiveMarket | None:
    """Return the market if it passes the frozen universe filter at run_ts, None if it is a
    well-formed market outside the universe. Malformed data raises instead of being skipped."""
    if not isinstance(raw, dict):
        raise ForwardError(f"Gamma listing row is not an object: {str(raw)[:200]}")
    mid = raw.get("id")
    if isinstance(mid, bool) or not isinstance(mid, str | int) or str(mid).strip() == "":
        raise ForwardError(f"Gamma listing row without a market id: {str(raw)[:200]}")
    where = f"Gamma market {mid}"
    active = _bool(raw, "active", where)
    closed = _bool(raw, "closed", where)
    outcomes = _json_list(raw, "outcomes", where)
    if not all(isinstance(o, str) for o in outcomes):
        raise ForwardError(f"{where}: outcome labels are not all strings: {outcomes!r}")
    end = _ts(raw, "endDate")
    if end is None:
        raise ForwardError(f"{where}: endDate missing or unparseable: {raw.get('endDate')!r}")
    start = _ts(raw, "startDate") or _ts(raw, "createdAt")
    if start is None:
        raise ForwardError(f"{where}: neither startDate nor createdAt is a timestamp")
    vkey = "volumeNum" if raw.get("volumeNum") is not None else "volume"
    vraw = raw.get(vkey)
    volume = (
        None if isinstance(vraw, bool) or not isinstance(vraw, str | int | float) else _num(vraw)
    )
    if volume is None:
        raise ForwardError(f"{where}: {vkey} is not a number: {vraw!r}")
    if closed or not active:
        return None
    if outcomes != ["Yes", "No"]:  # exactly as frozen, no normalising
        return None
    tokens = _json_list(raw, "clobTokenIds", where)
    if len(tokens) != 2 or not all(isinstance(t, str) and t.strip() for t in tokens):
        raise ForwardError(f"{where}: a Yes/No market needs two token ids, got {tokens!r}")
    if volume < MIN_VOLUME:
        return None
    if end - start < MIN_LIFETIME_DAYS * DAY:
        return None
    lo = run_ts + HORIZON_DAYS * DAY
    if not (lo <= end < lo + WINDOW_DAYS * DAY):
        return None
    return LiveMarket(
        market_id=str(mid),
        slug=str(raw.get("slug") or ""),
        question=str(raw.get("question") or ""),
        end_ts=end,
        end_date=iso(end),
        volume=volume,
        yes_token=tokens[0],
        no_token=tokens[1],
        category_raw=raw.get("category"),
    )


def list_live_markets(client, run_ts: float) -> list[dict]:
    """Raw Gamma markets ending in the window (server-side prefilter; filtered again locally)."""
    lo = run_ts + HORIZON_DAYS * DAY
    params = {
        "active": "true",
        "closed": "false",
        "limit": 100,
        "volume_num_min": int(MIN_VOLUME),
        "end_date_min": iso(lo),
        "end_date_max": iso(lo + WINDOW_DAYS * DAY),
    }
    out: list[dict] = []
    cursor = None
    for _ in range(MAX_PAGES):
        p = dict(params, after_cursor=cursor) if cursor else params
        data = client.get_json(f"{GAMMA}/markets/keyset", p)
        if not isinstance(data, dict) or not isinstance(data.get("markets"), list):
            raise ForwardError(f"Gamma listing returned garbage: {str(data)[:200]}")
        out += data["markets"]
        cursor = data.get("next_cursor")
        if not cursor or not data["markets"]:
            return out
    raise ForwardError(f"Gamma listing exceeded {MAX_PAGES} pages")


def _history_pages(client, token: str, fid: int) -> list:
    """All points of the v2 prices-history for one token at fidelity `fid` minutes, as the old
    CLOB shape [{"t", "p"}]. The endpoint takes bucket_seconds (no `fidelity`, which it ignores),
    answers 200 with an empty list for an unknown token and pages by cursor."""
    out: list = []
    cursor = None
    for _ in range(MAX_PAGES):
        params = {"token_id": token, "interval": "max", "bucket_seconds": fid * 60}
        if cursor:
            params["cursor"] = cursor
        payload = client.get_json(f"{DATA}/v2/prices-history", params)
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise ForwardError(f"CLOB history for {token} is not a history: {str(payload)[:200]}")
        out += [
            {"t": x.get("timestamp"), "p": x.get("price")} if isinstance(x, dict) else x
            for x in payload["data"]
        ]
        page = payload.get("pagination")
        cursor = page.get("next_cursor") if isinstance(page, dict) else None
        if not (isinstance(page, dict) and page.get("has_more") is True and cursor):
            return out
    raise ForwardError(f"CLOB history for {token} exceeded {MAX_PAGES} pages")


def fetch_live_history(client, token: str):
    """Yes price history. A valid empty history is no history; anything else that is not a
    history (missing token, error object, bad points) fails the run before anything is written."""
    t = p = np.array([])
    for fid in FIDELITIES:
        history = _history_pages(client, token, fid)
        for x in history:
            ok = (
                isinstance(x, dict) and isinstance(x.get("t"), int) and not isinstance(x["t"], bool)
            )
            if not ok or x["t"] <= 0 or _price(x.get("p")) is None or isinstance(x["p"], str):
                raise ForwardError(f"CLOB history for {token} has a bad point: {str(x)[:200]}")
        t, p = parse_history({"history": history})
        if len(t):
            break
    return t, p


def _book_prices(book: dict, side: str, token: str) -> list[float]:
    levels = book.get(side)
    if not isinstance(levels, list):
        raise ForwardError(f"CLOB book for {token}: {side} is not a list")
    out = []
    for x in levels:
        v = _price(x.get("price")) if isinstance(x, dict) else None
        if v is None:
            raise ForwardError(f"CLOB book for {token}: bad {side} level {str(x)[:100]}")
        out.append(v)
    return [v for v in out if 0 < v < 1]


def fetch_book(client, token: str) -> dict:
    """Best bid / best ask / last trade and the book's own timestamp for one token. A token
    without an order book (exactly NO_BOOK) gives all None; any other non-200 answer and any
    malformed book (including a JSON null) fail the run."""
    status, book = client.get_status_json(f"{CLOB}/book", {"token_id": token})
    if (status, book) == NO_BOOK:
        return {"bid": None, "ask": None, "last": None, "ts": None}
    if status != 200:
        raise ForwardError(f"CLOB book for {token}: HTTP {status} {str(book)[:200]}")
    if not isinstance(book, dict):
        raise ForwardError(f"CLOB book returned garbage for {token}: {str(book)[:200]}")
    if str(book.get("asset_id")) != token:
        raise ForwardError(f"CLOB book for {token} is for {book.get('asset_id')!r}")
    ms = _num(book.get("timestamp"))
    if ms is None or ms <= 0:
        raise ForwardError(f"CLOB book for {token} has no timestamp: {book.get('timestamp')!r}")
    bids, asks = _book_prices(book, "bids", token), _book_prices(book, "asks", token)
    last = book.get("last_trade_price")
    if last in (None, ""):
        last = None
    elif _price(last) is None:
        raise ForwardError(f"CLOB book for {token}: bad last_trade_price {last!r}")
    else:
        last = _price(last)
    return {
        "bid": max(bids) if bids else None,
        "ask": min(asks) if asks else None,
        "last": last,
        "ts": ms / 1000.0,
    }


def fetch_market(client, market_id: str, params: dict | None = None) -> dict:
    """Gamma market detail, checked to be the requested market with a boolean closed flag."""
    raw = client.get_json(f"{GAMMA}/markets/{market_id}", params or {})
    if not isinstance(raw, dict):
        raise ForwardError(f"Gamma market {market_id} payload is garbage: {str(raw)[:200]}")
    if str(raw.get("id")) != market_id:
        raise ForwardError(f"asked Gamma for market {market_id}, got {raw.get('id')!r}")
    _bool(raw, "closed", f"Gamma market {market_id}")
    return raw


def market_category(raw: dict, m: LiveMarket) -> str:
    labels = [t.get("label") for t in (raw.get("tags") or []) if isinstance(t, dict)]
    return normalise_category([m.category_raw, *labels])


# ---------------------------------------------------------------- log files


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def render_csv(cols: list[str], rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n", extrasaction="raise")
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in cols})
    return buf.getvalue()


def append_only_text(path: Path, cols: list[str], new_rows: list[dict]) -> str:
    """Full new content of an append-only CSV. Aborts if the existing file is not an
    unchanged prefix of what would be written (edited, reordered, re-quoted, other columns)."""
    old = path.read_bytes().decode() if path.exists() else ""
    rows = read_rows(path) + new_rows
    text = render_csv(cols, rows)
    if not text.startswith(old):
        raise ForwardError(f"append-only guard: {path} is not a prefix of its next version")
    return text


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(text.encode())
    tmp.replace(path)


def check_chain(log_dir: Path, rule_sha: str) -> None:
    """Before any network call: a log with no recorded run must be empty, and an established
    log must have all its files, hashing to what the last run recorded, under the same rule."""
    files = {k: log_dir / f"{k}.csv" for k in (*HASHED, "runs")}
    runs = read_rows(files["runs"])
    if not runs:
        present = [p.name for p in (*files.values(), log_dir / "summary.json") if p.exists()]
        if present:
            raise ForwardError(
                f"{log_dir} has {present} but no recorded run; refusing to start over"
            )
        return
    for name in HASHED:
        path = files[name]
        if not path.exists():
            raise ForwardError(f"{name}.csv is missing from an established log")
    if not (log_dir / "summary.json").exists():
        raise ForwardError("summary.json is missing from an established log")
    for name in HASHED:
        path = files[name]
        if runs[-1].get(f"{name}_sha256") != sha256_file(path):
            raise ForwardError(f"{name}.csv changed since the last recorded run (sha256 mismatch)")
    bad = {r.get("rule_sha256") for r in runs} - {rule_sha}
    if bad:
        raise ForwardError(
            f"this log was written under rule sha256 {sorted(map(str, bad))}, not {rule_sha}; "
            "a different rule file needs its own log"
        )


# ---------------------------------------------------------------- pick


def make_picks(client, rule: dict, run_ts: float, seen_ids: set[str], log=print, clock=None):
    """Scan, filter and decide. Returns (stats, pick_rows, seen_rows).

    run_ts fixes the eligibility window. Each market gets its own decision time from clock():
    its price is the last history point at or before that time, and the book snapshots and
    the still-open check come after it. Without a clock every decision time is run_ts."""
    clock = clock or (lambda: run_ts)
    raw = list_live_markets(client, run_ts)
    eligible = [m for m in (parse_live_market(r, run_ts) for r in raw) if m]
    uniq = {m.market_id: m for m in eligible}
    new = [m for mid, m in uniq.items() if mid not in seen_ids]
    picks, seen = [], []
    stamp = iso(run_ts)
    for m in new:
        decision_ts = clock()
        t, p = fetch_live_history(client, m.yes_token)
        got = price_at_horizon(t, p, int(decision_ts), 0) if len(t) else None
        if got is None:
            seen.append({"first_seen_utc": stamp, "market_id": m.market_id, "decision": "no_price"})
            continue
        price, price_ts = got
        p_hat, side, ev = decide(rule, price)
        if not ev > rule["decision"]["primary_threshold"]:
            seen.append({"first_seen_utc": stamp, "market_id": m.market_id, "decision": "no_bet"})
            continue
        yes, no = fetch_book(client, m.yes_token), fetch_book(client, m.no_token)
        detail = fetch_market(client, m.market_id, {"include_tag": "true"})
        active = _bool(detail, "active", f"Gamma market {m.market_id}")
        if detail["closed"] or not active:
            seen.append({"first_seen_utc": stamp, "market_id": m.market_id, "decision": "closed"})
            continue
        picks.append(
            {
                "pick_time_utc": iso(decision_ts),
                "run_time_utc": stamp,
                "market_id": m.market_id,
                "slug": m.slug,
                "question": m.question,
                "category": market_category(detail, m),
                "end_date": m.end_date,
                "volume_at_pick": _fmt(m.volume, 2),
                "price": _fmt(price),
                "price_ts": iso(price_ts),
                "yes_bid": _fmt(yes["bid"]),
                "yes_ask": _fmt(yes["ask"]),
                "no_bid": _fmt(no["bid"]),
                "no_ask": _fmt(no["ask"]),
                "last_trade": _fmt(yes["last"]),
                "yes_book_ts": iso(yes["ts"]) if yes["ts"] else "",
                "no_book_ts": iso(no["ts"]) if no["ts"] else "",
                "p_hat": _fmt(p_hat),
                "side": side,
                "ev": repr(float(ev)),  # full precision: thresholds are re-applied to this
                "rule_version": rule["version"],
            }
        )
        seen.append({"first_seen_utc": stamp, "market_id": m.market_id, "decision": "pick"})
    stats = {"markets_scanned": len(raw), "eligible": len(uniq), "new_picks": len(picks)}
    log(
        f"scanned={len(raw)} eligible={len(uniq)} already_seen={len(uniq) - len(new)} "
        f"new_picks={len(picks)} no_bet={sum(s['decision'] == 'no_bet' for s in seen)} "
        f"no_price={sum(s['decision'] == 'no_price' for s in seen)} "
        f"closed={sum(s['decision'] == 'closed' for s in seen)}"
    )
    return stats, picks, seen


# ---------------------------------------------------------------- score


def settle(raw: dict | None, now_ts: float) -> tuple[str, int | None, str, str]:
    """(status, outcome, resolved_time, resolved_time_source) for one market payload.

    resolved_time is Gamma's closedTime; without one it is the time of the run that first
    observed the settlement, marked "observed". Malformed payloads fail the run."""
    if not isinstance(raw, dict):
        raise ForwardError(f"Gamma market payload is garbage: {str(raw)[:200]}")
    where = f"Gamma market {raw.get('id')}"
    if not _bool(raw, "closed", where):
        return "open", None, "", ""
    if _json_list(raw, "outcomes", where) != ["Yes", "No"]:
        raise ForwardError(f"{where}: outcomes are no longer exactly Yes/No")
    prices = [_price(x) for x in _json_list(raw, "outcomePrices", where)]
    if len(prices) != 2 or None in prices:
        raise ForwardError(f"{where}: outcomePrices is not two prices in [0, 1]")
    closed_ts = None
    if raw.get("closedTime") not in (None, ""):
        closed_ts = _ts(raw, "closedTime")
        if closed_ts is None or closed_ts > now_ts + CLOCK_SLACK_S:
            raise ForwardError(f"{where}: bad closedTime {raw.get('closedTime')!r}")
    when, source = (iso(closed_ts), "closedTime") if closed_ts else (iso(now_ts), "observed")
    y, n = prices
    if y >= 1 - CLEAN_TOL and n <= CLEAN_TOL:
        return "resolved", 1, when, source
    if y <= CLEAN_TOL and n >= 1 - CLEAN_TOL:
        return "resolved", 0, when, source
    settled = str(raw.get("umaResolutionStatus") or "").lower() == "resolved"
    closed_since = closed_ts or _ts(raw, "endDate")  # grace only; never used as resolved_time
    aged = closed_since is not None and now_ts - closed_since >= VOID_GRACE_DAYS * DAY
    if settled or aged:
        return "void", None, when, source
    return "open", None, "", ""  # closed but not final yet: check again next run


def pick_pnl(pick: dict, outcome: int, rule: dict) -> tuple[float, float | None]:
    """Realised P&L per contract: primary (study convention) and at the ask."""
    c = rule["costs"]
    costs = Costs(c["half_spread"], c["fee_on_profit"])
    price = float(pick["price"])
    _, _, pnl_y, pnl_n = expected_and_realised_pnl([price], [outcome], 0.5, costs)
    yes = pick["side"] == "Yes"
    primary = float(pnl_y[0] if yes else pnl_n[0])
    ask = _num(pick["yes_ask"] if yes else pick["no_ask"])
    if ask is None:
        return primary, None
    win = outcome == (1 if yes else 0)
    f = c["fee_on_profit"]
    return primary, ((1 - ask) * (1 - f) if win else -ask)


def score_picks(
    client, rule: dict, picks: list[dict], done_ids: set[str], now_ts: float, clock=None
):
    """Settle open picks. Each market is judged at its own observation time, read from clock()
    right after its detail arrives (closedTime check, "observed" fallback, void grace)."""
    clock = clock or (lambda: now_ts)
    rows = []
    for pk in picks:
        if pk["market_id"] in done_ids:
            continue
        raw = fetch_market(client, pk["market_id"])
        status, outcome, when, source = settle(raw, clock())
        if status == "open":
            continue
        row = {"market_id": pk["market_id"], "resolved_time": when}
        row["resolved_time_source"] = source
        if status == "void":
            rows.append(
                row | {"status": "void", "outcome": "", "pnl_primary": "", "pnl_at_ask": ""}
            )
            continue
        prim, at_ask = pick_pnl(pk, outcome, rule)
        rows.append(
            row
            | {
                "outcome": outcome,
                "status": "resolved",
                "pnl_primary": _fmt(prim),
                "pnl_at_ask": _fmt(at_ask),
            }
        )
    return rows


# ---------------------------------------------------------------- summary


def _stake(pick: dict, track: str, rule: dict) -> float | None:
    yes = pick["side"] == "Yes"
    if track == "at_ask":
        return _num(pick["yes_ask"] if yes else pick["no_ask"])
    hs = rule["costs"]["half_spread"]
    price = float(pick["price"])
    return float(np.clip((price if yes else 1 - price) + hs, 0.001, 0.999))


def track_stats(picks: list[dict], results: dict[str, dict], rule: dict, track: str, thr: float):
    col = "pnl_primary" if track == "primary" else "pnl_at_ask"
    sel = [p for p in picks if float(p["ev"]) > thr]
    n_void = n_open = n_na = 0
    pnl, stake, dates = [], [], []
    for p in sel:
        r = results.get(p["market_id"])
        if r is None:
            n_open += 1
        elif r["status"] == "void":
            n_void += 1
        elif r[col] == "":
            n_na += 1
        else:
            pnl.append(float(r[col]))
            stake.append(_stake(p, track, rule))
            dates.append(r["resolved_time"][:10])
    out = {
        "threshold": thr,
        "n_picks": len(sel),
        "n_open": n_open,
        "n_resolved": len(pnl),
        "n_void": n_void,
        "n_na": n_na,
        "mean_pnl": None,
        "ci_lo": None,
        "ci_hi": None,
        "hit_rate": None,
        "roi": None,
        "total_pnl": 0.0,
        "cumulative": [],
    }
    if not pnl:
        return out
    v = np.array(pnl)
    out["mean_pnl"] = float(v.mean())
    if len(v) >= 2:
        out["ci_lo"], out["ci_hi"] = bootstrap_ci(v, seed=0)
    out["hit_rate"] = float((v > 0).mean())
    out["roi"] = float(v.sum() / np.sum(stake))
    out["total_pnl"] = float(v.sum())
    s = pd.DataFrame({"date": dates, "pnl": v}).groupby("date")["pnl"].agg(["sum", "count"])
    s = s.sort_index()
    out["cumulative"] = [
        {"date": d, "cum_pnl": float(c), "n": int(n)}
        for d, c, n in zip(s.index, s["sum"].cumsum(), s["count"].cumsum(), strict=True)
    ]
    return out


def summarise(picks, results_rows, rule: dict, rule_sha: str, now_ts: float) -> dict:
    results = {r["market_id"]: r for r in results_rows}
    tracks = {
        track: {
            f"{thr:.2f}": track_stats(picks, results, rule, track, thr)
            for thr in rule["decision"]["report_thresholds"]
        }
        for track in ("primary", "at_ask")
    }
    n0 = tracks["primary"][f"{rule['decision']['primary_threshold']:.2f}"]["n_resolved"]
    need = rule["evaluation"]["first_verdict_after_resolved_picks"]
    return {
        "status": "verdict" if n0 >= need else "interim",
        "resolved_toward_verdict": n0,
        "verdict_after": need,
        "last_run_utc": iso(now_ts),
        "rule_version": rule["version"],
        "rule_sha256": rule_sha,
        "frozen_at": rule["frozen_at"],
        "paper_trading_only": True,
        "tracks": tracks,
        "study_reference": rule["study_reference"],
    }


# ---------------------------------------------------------------- entry points


def run(
    log_dir: Path,
    rule_path: Path,
    do_score: bool = True,
    do_pick: bool = True,
    dry_run: bool = False,
    client=None,
    now_ts: float | None = None,
    log=print,
    clock=None,
) -> dict:
    """Score, then pick; write all log files at the end (or nothing on --dry-run).

    now_ts is the run time (eligibility window, run record); clock gives each market's decision
    and observation time (the real clock live; fixed at now_ts when a test passes now_ts
    without a clock)."""
    log_dir = Path(log_dir)
    rule = load_rule(rule_path)
    rule_sha = sha256_file(rule_path)
    client = client or LiveClient()
    if now_ts is None:
        now_ts = time.time()
        clock = clock or time.time
    elif clock is None:
        fixed = now_ts
        clock = lambda: fixed  # noqa: E731
    paths = {k: log_dir / f"{k}.csv" for k in (*HASHED, "runs")}
    # verify the whole log against the last run and this rule before any network call
    check_chain(log_dir, rule_sha)
    picks = read_rows(paths["picks"])
    results = read_rows(paths["results"])
    seen_rows = read_rows(paths["seen"])
    for k, cols in (("picks", PICK_COLS), ("results", RESULT_COLS), ("seen", SEEN_COLS)):
        append_only_text(paths[k], cols, [])

    new_results: list[dict] = []
    if do_score:
        done = {r["market_id"] for r in results}
        new_results = score_picks(client, rule, picks, done, now_ts, clock)
        log(f"scored: {len(new_results)} newly resolved or void")
    stats = {"markets_scanned": 0, "eligible": 0, "new_picks": 0}
    new_picks: list[dict] = []
    new_seen: list[dict] = []
    if do_pick:
        seen_ids = {r["market_id"] for r in seen_rows} | {p["market_id"] for p in picks}
        stats, new_picks, new_seen = make_picks(client, rule, now_ts, seen_ids, log, clock)
    stats["newly_resolved"] = sum(r["status"] == "resolved" for r in new_results)
    stats["newly_void"] = sum(r["status"] == "void" for r in new_results)
    out = {"stats": stats, "new_picks": new_picks, "new_results": new_results}
    if dry_run:
        return out

    log_dir.mkdir(parents=True, exist_ok=True)
    texts = {
        "picks": append_only_text(paths["picks"], PICK_COLS, new_picks),
        "results": append_only_text(paths["results"], RESULT_COLS, new_results),
        "seen": append_only_text(paths["seen"], SEEN_COLS, new_seen),
    }
    run_row = {"run_time_utc": iso(now_ts), **stats, "rule_sha256": rule_sha}
    for name in HASHED:
        run_row[f"{name}_sha256"] = hashlib.sha256(texts[name].encode()).hexdigest()
    texts["runs"] = append_only_text(paths["runs"], RUN_COLS, [run_row])
    summary = summarise(picks + new_picks, results + new_results, rule, rule_sha, now_ts)
    for k, text in texts.items():
        write_atomic(paths[k], text)
    write_atomic(log_dir / "summary.json", json.dumps(summary, indent=2) + "\n")
    out["summary"] = summary
    return out

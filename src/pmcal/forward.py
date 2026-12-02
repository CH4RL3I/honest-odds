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

from .api import CLOB, GAMMA, Client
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

PICK_COLS = [
    "pick_time_utc",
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
    "p_hat",
    "side",
    "ev",
    "rule_version",
]
RESULT_COLS = ["market_id", "resolved_time", "outcome", "status", "pnl_primary", "pnl_at_ask"]
SEEN_COLS = ["first_seen_utc", "market_id", "decision"]
RUN_COLS = [
    "run_time_utc",
    "markets_scanned",
    "eligible",
    "new_picks",
    "newly_resolved",
    "picks_sha256",
    "results_sha256",
]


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


def _fmt(x, nd: int = 6) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return ""
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


# ---------------------------------------------------------------- live client


class LiveClient(Client):
    """api.Client without the disk cache, and loud: a request that still fails after all
    retries raises instead of returning None. 400/404 return None (no such resource)."""

    def __init__(self, min_interval: float = 0.15, retries: int = 6):
        super().__init__(raw_dir=Path("."), min_interval=min_interval, retries=retries)

    def get_json(self, url: str, params: dict, cache_key: str | None = None):
        delay = 1.0
        last = "no attempt"
        for _ in range(self.retries):
            self._sleep_for_throttle()
            try:
                r = self._http.get(url, params=params)
                if r.status_code == 200:
                    return r.json()
                if r.status_code in (400, 404):
                    return None
                last = f"HTTP {r.status_code}"
            except (httpx.HTTPError, ValueError) as e:
                last = f"{type(e).__name__}: {e}"
            time.sleep(delay)
            delay = min(delay * 2, 30)
        raise ForwardError(f"request failed after {self.retries} tries: {url} ({last})")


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


def build_rule(data: Path, results_md: Path, today: str | None = None) -> dict:
    df = pd.read_parquet(data)
    d7 = df[df["horizon_days"] == HORIZON_DAYS]
    if d7["market_id"].duplicated().any():
        raise ForwardError("expected one 7-day row per market")
    fit = fit_recalibration(d7["price"], d7["outcome"], groups=d7["market_id"])
    ref = study_reference(Path(results_md).read_text())
    check_reference(ref, d7)
    c = Costs()
    return {
        "version": RULE_VERSION,
        "frozen_at": today or datetime.now(UTC).strftime("%Y-%m-%d"),
        "description": (
            "Paper-trading forward test of the study's 7-day logistic recalibration rule on live "
            "Polymarket markets. Not trading advice. Any change is a new version with its own "
            "track record."
        ),
        "mapping": {
            "form": "p_hat = expit(intercept + slope * logit(clip(price, 0.01, 0.99)))",
            "intercept": fit.intercept,
            "slope": fit.slope,
            "n": int(fit.n),
            "fitted_on": (
                f"{Path(data).as_posix()}, all markets, horizon_days == {HORIZON_DAYS} "
                "(pmcal.metrics.fit_recalibration)"
            ),
            "data_sha256": sha256_file(data),
        },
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
            "-> open",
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
        "study_reference": ref,
    }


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
    rule = json.loads(Path(path).read_text())
    if rule.get("version") != RULE_VERSION:
        raise ForwardError(f"this code implements rule version {RULE_VERSION}")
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
    """Return the market if it passes the frozen universe filter at run_ts, else None."""
    if not isinstance(raw, dict) or raw.get("closed") is True or raw.get("active") is False:
        return None
    try:
        outcomes = _loads(raw.get("outcomes"))
        tokens = _loads(raw.get("clobTokenIds"))
    except (TypeError, ValueError):
        return None
    if not outcomes or [str(o).strip() for o in outcomes] != ["Yes", "No"]:
        return None
    if not tokens or len(tokens) != 2:
        return None
    volume = _num(raw.get("volumeNum"))
    if volume is None:
        volume = _num(raw.get("volume")) or 0.0
    if volume < MIN_VOLUME:
        return None
    end = parse_ts(raw.get("endDate"))
    start = parse_ts(raw.get("startDate")) or parse_ts(raw.get("createdAt"))
    if end is None or start is None or end - start < MIN_LIFETIME_DAYS * DAY:
        return None
    lo = run_ts + HORIZON_DAYS * DAY
    if not (lo <= end < lo + WINDOW_DAYS * DAY):
        return None
    return LiveMarket(
        market_id=str(raw["id"]),
        slug=str(raw.get("slug") or ""),
        question=str(raw.get("question") or ""),
        end_ts=end,
        end_date=iso(end),
        volume=volume,
        yes_token=str(tokens[0]),
        no_token=str(tokens[1]),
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


def fetch_live_history(client, token: str):
    t = p = np.array([])
    for fid in FIDELITIES:
        payload = client.get_json(
            f"{CLOB}/prices-history", {"market": token, "interval": "max", "fidelity": fid}
        )
        if payload is None:
            payload = {}
        if not isinstance(payload, dict) or not isinstance(payload.get("history", []), list):
            raise ForwardError(f"CLOB history returned garbage for {token}")
        try:
            t, p = parse_history(payload)
        except (KeyError, TypeError, ValueError) as e:
            raise ForwardError(f"CLOB history unparseable for {token}: {e}") from e
        if len(t):
            break
    return t, p


def fetch_book(client, token: str) -> dict:
    """Best bid / best ask / last trade for one token; missing values are None."""
    book = client.get_json(f"{CLOB}/book", {"token_id": token})
    if book is None:
        return {"bid": None, "ask": None, "last": None}
    if not isinstance(book, dict):
        raise ForwardError(f"CLOB book returned garbage for {token}")
    bids = [_num(x.get("price")) for x in book.get("bids") or [] if isinstance(x, dict)]
    asks = [_num(x.get("price")) for x in book.get("asks") or [] if isinstance(x, dict)]
    bids = [b for b in bids if b is not None and 0 < b < 1]
    asks = [a for a in asks if a is not None and 0 < a < 1]
    return {
        "bid": max(bids) if bids else None,
        "ask": min(asks) if asks else None,
        "last": _num(book.get("last_trade_price")),
    }


def fetch_category(client, m: LiveMarket) -> str:
    raw = client.get_json(f"{GAMMA}/markets/{m.market_id}", {"include_tag": "true"}) or {}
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


def check_chain(log_dir: Path) -> None:
    """picks.csv and results.csv must still hash to what the last run recorded."""
    runs = read_rows(log_dir / "runs.csv")
    if not runs:
        return
    for name in ("picks", "results"):
        path = log_dir / f"{name}.csv"
        cur = sha256_file(path) if path.exists() else ""
        if runs[-1][f"{name}_sha256"] != cur:
            raise ForwardError(f"{name}.csv changed since the last recorded run (sha256 mismatch)")


# ---------------------------------------------------------------- pick


def make_picks(client, rule: dict, run_ts: float, seen_ids: set[str], log=print):
    """Scan, filter and decide. Returns (stats, pick_rows, seen_rows)."""
    raw = list_live_markets(client, run_ts)
    eligible = [m for m in (parse_live_market(r, run_ts) for r in raw) if m]
    uniq = {m.market_id: m for m in eligible}
    new = [m for mid, m in uniq.items() if mid not in seen_ids]
    picks, seen = [], []
    stamp = iso(run_ts)
    for m in new:
        t, p = fetch_live_history(client, m.yes_token)
        got = price_at_horizon(t, p, int(run_ts), 0) if len(t) else None
        if got is None:
            seen.append({"first_seen_utc": stamp, "market_id": m.market_id, "decision": "no_price"})
            continue
        price, price_ts = got
        p_hat, side, ev = decide(rule, price)
        if not ev > rule["decision"]["primary_threshold"]:
            seen.append({"first_seen_utc": stamp, "market_id": m.market_id, "decision": "no_bet"})
            continue
        yes, no = fetch_book(client, m.yes_token), fetch_book(client, m.no_token)
        picks.append(
            {
                "pick_time_utc": stamp,
                "market_id": m.market_id,
                "slug": m.slug,
                "question": m.question,
                "category": fetch_category(client, m),
                "end_date": m.end_date,
                "volume_at_pick": _fmt(m.volume, 2),
                "price": _fmt(price),
                "price_ts": iso(price_ts),
                "yes_bid": _fmt(yes["bid"]),
                "yes_ask": _fmt(yes["ask"]),
                "no_bid": _fmt(no["bid"]),
                "no_ask": _fmt(no["ask"]),
                "last_trade": _fmt(yes["last"]),
                "p_hat": _fmt(p_hat),
                "side": side,
                "ev": _fmt(ev),
                "rule_version": rule["version"],
            }
        )
        seen.append({"first_seen_utc": stamp, "market_id": m.market_id, "decision": "pick"})
    stats = {"markets_scanned": len(raw), "eligible": len(uniq), "new_picks": len(picks)}
    log(
        f"scanned={len(raw)} eligible={len(uniq)} already_seen={len(uniq) - len(new)} "
        f"new_picks={len(picks)} no_bet={sum(s['decision'] == 'no_bet' for s in seen)} "
        f"no_price={sum(s['decision'] == 'no_price' for s in seen)}"
    )
    return stats, picks, seen


# ---------------------------------------------------------------- score


def settle(raw: dict | None, now_ts: float) -> tuple[str, int | None, str]:
    """(status, outcome, resolved_time) for one market payload."""
    if not isinstance(raw, dict) or "closed" not in raw:
        raise ForwardError(f"Gamma market payload is garbage: {str(raw)[:200]}")
    if raw.get("closed") is not True:
        return "open", None, ""
    closed_ts = parse_ts(raw.get("closedTime")) or parse_ts(raw.get("endDate"))
    when = iso(closed_ts) if closed_ts else iso(now_ts)
    try:
        prices = [float(x) for x in _loads(raw.get("outcomePrices"))]
    except (TypeError, ValueError):
        prices = []
    if len(prices) == 2:
        y, n = prices
        if y >= 1 - CLEAN_TOL and n <= CLEAN_TOL:
            return "resolved", 1, when
        if y <= CLEAN_TOL and n >= 1 - CLEAN_TOL:
            return "resolved", 0, when
    settled = str(raw.get("umaResolutionStatus") or "").lower() == "resolved"
    aged = closed_ts is not None and now_ts - closed_ts >= VOID_GRACE_DAYS * DAY
    if settled or aged:
        return "void", None, when
    return "open", None, ""  # closed but not final yet: check again next run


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


def score_picks(client, rule: dict, picks: list[dict], done_ids: set[str], now_ts: float):
    rows = []
    for pk in picks:
        if pk["market_id"] in done_ids:
            continue
        raw = client.get_json(f"{GAMMA}/markets/{pk['market_id']}", {})
        if raw is None:
            raise ForwardError(f"Gamma has no market {pk['market_id']}")
        status, outcome, when = settle(raw, now_ts)
        if status == "open":
            continue
        if status == "void":
            rows.append(
                {"market_id": pk["market_id"], "resolved_time": when, "status": "void"}
                | {"outcome": "", "pnl_primary": "", "pnl_at_ask": ""}
            )
            continue
        prim, at_ask = pick_pnl(pk, outcome, rule)
        rows.append(
            {
                "market_id": pk["market_id"],
                "resolved_time": when,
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
) -> dict:
    """Score, then pick; write all log files at the end (or nothing on --dry-run)."""
    log_dir = Path(log_dir)
    rule = load_rule(rule_path)
    rule_sha = sha256_file(rule_path)
    client = client or LiveClient()
    now_ts = time.time() if now_ts is None else now_ts
    paths = {k: log_dir / f"{k}.csv" for k in ("picks", "results", "seen", "runs")}
    check_chain(log_dir)
    picks = read_rows(paths["picks"])
    results = read_rows(paths["results"])
    seen_rows = read_rows(paths["seen"])
    # verify the guard on the current files before any network call
    for k, cols in (("picks", PICK_COLS), ("results", RESULT_COLS), ("seen", SEEN_COLS)):
        append_only_text(paths[k], cols, [])

    new_results: list[dict] = []
    if do_score:
        done = {r["market_id"] for r in results}
        new_results = score_picks(client, rule, picks, done, now_ts)
        log(f"scored: {len(new_results)} newly resolved or void")
    stats = {"markets_scanned": 0, "eligible": 0, "new_picks": 0}
    new_picks: list[dict] = []
    new_seen: list[dict] = []
    if do_pick:
        seen_ids = {r["market_id"] for r in seen_rows} | {p["market_id"] for p in picks}
        stats, new_picks, new_seen = make_picks(client, rule, now_ts, seen_ids, log)
    stats["newly_resolved"] = len(new_results)
    out = {"stats": stats, "new_picks": new_picks, "new_results": new_results}
    if dry_run:
        return out

    log_dir.mkdir(parents=True, exist_ok=True)
    texts = {
        "picks": append_only_text(paths["picks"], PICK_COLS, new_picks),
        "results": append_only_text(paths["results"], RESULT_COLS, new_results),
        "seen": append_only_text(paths["seen"], SEEN_COLS, new_seen),
    }
    run_row = {"run_time_utc": iso(now_ts), **stats}
    for name in ("picks", "results"):
        run_row[f"{name}_sha256"] = hashlib.sha256(texts[name].encode()).hexdigest()
    texts["runs"] = append_only_text(paths["runs"], RUN_COLS, [run_row])
    summary = summarise(picks + new_picks, results + new_results, rule, rule_sha, now_ts)
    for k, text in texts.items():
        write_atomic(paths[k], text)
    write_atomic(log_dir / "summary.json", json.dumps(summary, indent=2) + "\n")
    out["summary"] = summary
    return out

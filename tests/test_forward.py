import json
import os
import shutil
import subprocess
import textwrap
from pathlib import Path

import httpx
import numpy as np
import pytest

from pmcal import forward as fw
from pmcal.strategy import Costs, expected_and_realised_pnl

ROOT = Path(__file__).resolve().parents[1]
DAY = 86400
NOW = 1_800_000_000  # fixed run time (2027-01-15)


@pytest.fixture(scope="module")
def rule():
    cwd = os.getcwd()
    os.chdir(ROOT)  # the rule records the data path as given (relative to the repo)
    try:
        return fw.build_rule(Path("data/sample.parquet"), Path("docs/results.md"), "2026-12-02")
    finally:
        os.chdir(cwd)


def iso(ts):
    return fw.iso(ts)


def raw_market(mid, end, start=None, volume=50_000.0, outcomes=("Yes", "No"), **kw):
    m = {
        "id": str(mid),
        "slug": f"m-{mid}",
        "question": f"Question {mid}?",
        "outcomes": json.dumps(list(outcomes)),
        "clobTokenIds": json.dumps([f"y{mid}", f"n{mid}"]),
        "volumeNum": volume,
        "endDate": iso(end),
        "startDate": iso(start if start is not None else end - 60 * DAY),
        "active": True,
        "closed": False,
    }
    m.update(kw)
    return m


class FakeClient:
    """Answers like Gamma/CLOB from dicts. Unknown URLs fail the test."""

    def __init__(self, listing, history=None, books=None, markets=None):
        self.listing = listing
        self.history = history or {}
        self.books = books or {}
        self.markets = markets or {}
        self.calls = []

    def get_status_json(self, url, params):
        if url.endswith("/book"):
            self.calls.append((url, params))
            tok = params["token_id"]
            b = self.books.get(tok)
            if b is None:
                return fw.NO_BOOK  # what the live CLOB answers for a token without a book
            return 200, {"asset_id": tok, "timestamp": str((NOW - 30) * 1000)} | b
        return 200, self.get_json(url, params)

    def get_json(self, url, params, cache_key=None):
        self.calls.append((url, params))
        if url.endswith("/markets/keyset"):
            return {"markets": self.listing}
        if url.endswith("/v2/prices-history"):
            h = self.history.get(params["token_id"], [])
            return {
                "data": [{"timestamp": x["t"], "price": x["p"]} for x in h],
                "pagination": {"limit": 10000, "offset": 0, "has_more": False, "next_cursor": None},
            }
        if "/markets/" in url:
            mid = url.rsplit("/", 1)[1]
            return self.markets.get(
                mid, {"id": mid, "active": True, "closed": False, "tags": [{"label": "Politics"}]}
            )
        raise AssertionError(url)


def hist(price, age_s=3600):
    return [{"t": NOW - 5 * DAY, "p": 0.5}, {"t": NOW - age_s, "p": price}]


def book(bid, ask, last=None):
    return {
        "bids": [{"price": str(bid), "size": "10"}] if bid else [],
        "asks": [{"price": str(ask), "size": "10"}, {"price": "0.99", "size": "1"}] if ask else [],
        "last_trade_price": str(last) if last else "",
    }


# ---------------------------------------------------------------- freeze


def test_freeze_mapping_and_reference(rule):
    m = rule["mapping"]
    assert m["n"] == 2863
    assert m["intercept"] == pytest.approx(0.302, abs=5e-4)  # results.md, 7-day row
    assert m["slope"] == pytest.approx(1.091, abs=5e-4)
    ref = rule["study_reference"]
    # the numbers the forward test is compared against (README / results.md, rounded)
    assert ref["n_bets"] == 283
    assert round(ref["mean_pnl"], 3) == 0.047
    assert round(ref["ci_lo"], 3) == -0.002 and round(ref["ci_hi"], 3) == 0.099
    assert round(ref["hit_rate"], 2) == 0.59


def test_freeze_refuses_to_overwrite(tmp_path):
    out = tmp_path / "rule.json"
    out.write_text("{}")
    with pytest.raises(fw.ForwardError, match="frozen"):
        fw.freeze(out, ROOT / "data/sample.parquet", ROOT / "docs/results.md")
    assert out.read_text() == "{}"


def test_reference_mismatch_fails():
    text = (ROOT / "docs/results.md").read_text()
    bad = text.replace(
        "| 7 | 1c spread + 2% fee | 0.00 | 1,117 | 283 |",
        "| 7 | 1c spread + 2% fee | 0.00 | 1,117 | 284 |",
    )
    assert bad != text
    import pandas as pd

    df = pd.read_parquet(ROOT / "data/sample.parquet")
    with pytest.raises(fw.ForwardError, match="differs"):
        fw.check_reference(fw.study_reference(bad), df[df.horizon_days == 7])


def test_committed_rule_matches_freeze(rule):
    committed = json.loads((ROOT / "forward/rule.json").read_text())
    rule = json.loads(json.dumps(dict(rule, frozen_at=committed["frozen_at"])))
    for k in ("intercept", "slope"):  # last-bit BLAS differences across platforms
        assert committed["mapping"].pop(k) == pytest.approx(rule["mapping"].pop(k), rel=1e-12)
    assert committed == rule


# ---------------------------------------------------------------- universe


def test_window_edges():
    lo = NOW + 7 * DAY
    assert fw.parse_live_market(raw_market(1, lo), NOW) is not None  # inclusive
    assert fw.parse_live_market(raw_market(2, lo - 1), NOW) is None
    assert fw.parse_live_market(raw_market(3, lo + DAY - 1), NOW) is not None
    assert fw.parse_live_market(raw_market(4, lo + DAY), NOW) is None  # exclusive


def test_universe_filters():
    end = NOW + 7 * DAY + 3600
    ok = fw.parse_live_market(raw_market(1, end), NOW)
    assert ok.yes_token == "y1" and ok.no_token == "n1"
    assert fw.parse_live_market(raw_market(2, end, volume=19_999.0), NOW) is None
    assert fw.parse_live_market(raw_market(3, end, volume=20_000.0), NOW) is not None
    assert fw.parse_live_market(raw_market(4, end, start=end - 31 * DAY + 1), NOW) is None
    assert fw.parse_live_market(raw_market(5, end, start=end - 31 * DAY), NOW) is not None
    assert fw.parse_live_market(raw_market(6, end, outcomes=("Over", "Under")), NOW) is None
    assert fw.parse_live_market(raw_market(7, end, outcomes=("Yes", "No", "Maybe")), NOW) is None
    assert fw.parse_live_market(raw_market(8, end, closed=True), NOW) is None
    assert fw.parse_live_market(raw_market(9, end, active=False), NOW) is None
    no_start = raw_market(10, end)
    del no_start["startDate"]
    no_start["createdAt"] = iso(end - 40 * DAY)
    assert fw.parse_live_market(no_start, NOW) is not None


# ---------------------------------------------------------------- decision


def test_side_and_ev_equal_strategy_formula(rule):
    costs = Costs()
    for price in (0.03, 0.2, 0.45, 0.62, 0.9, 0.98):
        p_hat, side, ev = fw.decide(rule, price)
        m = rule["mapping"]
        expect_p = 1 / (1 + np.exp(-(m["intercept"] + m["slope"] * np.log(price / (1 - price)))))
        assert p_hat == pytest.approx(expect_p)
        ev_y, ev_n, _, _ = expected_and_realised_pnl([price], [0], p_hat, costs)
        assert side == ("Yes" if ev_y[0] >= ev_n[0] else "No")
        assert ev == pytest.approx(max(ev_y[0], ev_n[0]))


def _client(rule, prices, end_offset=7 * DAY + 3600):
    listing = [raw_market(i, NOW + end_offset) for i in prices]
    history = {f"y{i}": hist(p) for i, p in prices.items()}
    books = {f"y{i}": book(0.4, 0.45, 0.42) for i in prices} | {
        f"n{i}": book(0.55, 0.6) for i in prices
    }
    return FakeClient(listing, history, books)


def test_pick_only_positive_ev_and_once(rule, tmp_path):
    prices = {1: 0.40, 2: 0.03, 3: 0.60}
    expected = {i for i, p in prices.items() if fw.decide(rule, p)[2] > 0}
    assert expected and expected != set(prices)  # the fixture has both bets and non-bets
    c = _client(rule, prices)
    out = fw.run(tmp_path, ROOT / "forward/rule.json", client=c, now_ts=NOW, log=lambda *a: None)
    assert {int(p["market_id"]) for p in out["new_picks"]} == expected
    assert out["stats"] == {
        "markets_scanned": 3,
        "eligible": 3,
        "new_picks": len(expected),
        "newly_resolved": 0,
        "newly_void": 0,
    }
    # next run sees the same markets (still in the window): nothing is decided twice
    out2 = fw.run(
        tmp_path, ROOT / "forward/rule.json", client=c, now_ts=NOW + 600, log=lambda *a: None
    )
    assert out2["new_picks"] == []
    assert len(fw.read_rows(tmp_path / "picks.csv")) == len(expected)
    assert len(fw.read_rows(tmp_path / "seen.csv")) == 3
    assert len(fw.read_rows(tmp_path / "runs.csv")) == 2


def test_duplicate_listing_rows_pick_once(rule, tmp_path):
    c = _client(rule, {1: 0.40})
    c.listing = c.listing * 2
    out = fw.run(tmp_path, ROOT / "forward/rule.json", client=c, now_ts=NOW, dry_run=True)
    assert len(out["new_picks"]) == 1


def test_stale_price_discarded(rule):
    m = raw_market(1, NOW + 7 * DAY + 3600)
    fresh = FakeClient([m], {"y1": hist(0.4, age_s=2 * DAY)}, {"y1": book(0.4, 0.45)})
    stale = FakeClient([m], {"y1": hist(0.4, age_s=2 * DAY + 1)})
    _, picks, seen = fw.make_picks(fresh, rule, NOW, set(), log=lambda *a: None)
    assert len(picks) == 1
    _, picks, seen = fw.make_picks(stale, rule, NOW, set(), log=lambda *a: None)
    assert picks == [] and seen[0]["decision"] == "no_price"


def test_no_lookahead_in_price(rule):
    m = raw_market(1, NOW + 7 * DAY + 3600)
    h = hist(0.4) + [{"t": NOW + 60, "p": 0.99}]
    c = FakeClient([m], {"y1": h}, {"y1": book(0.4, 0.45)})
    _, picks, _ = fw.make_picks(c, rule, NOW, set(), log=lambda *a: None)
    assert float(picks[0]["price"]) == 0.4


def test_api_garbage_fails_loudly(rule):
    class Bad(FakeClient):
        def get_json(self, url, params, cache_key=None):
            return "<html>oops</html>"

    with pytest.raises(fw.ForwardError):
        fw.make_picks(Bad([]), rule, NOW, set(), log=lambda *a: None)


# ---------------------------------------------------------------- scoring


def _pick(side="Yes", price="0.400000", yes_ask="0.450000", no_ask="0.600000", ev="0.030000"):
    return {
        "market_id": "1",
        "side": side,
        "price": price,
        "yes_ask": yes_ask,
        "no_ask": no_ask,
        "ev": ev,
    }


def closed(prices, uma="resolved", closed_time=NOW - DAY):
    return {
        "id": "1",
        "closed": True,
        "outcomes": json.dumps(["Yes", "No"]),
        "outcomePrices": json.dumps([str(p) for p in prices]),
        "closedTime": iso(closed_time),
        "umaResolutionStatus": uma,
    }


def test_settle_statuses():
    assert fw.settle({"closed": False}, NOW)[0] == "open"
    assert fw.settle(closed([1, 0]), NOW)[:2] == ("resolved", 1)
    assert fw.settle(closed([0.005, 0.995]), NOW)[:2] == ("resolved", 0)
    assert fw.settle(closed([0.5, 0.5]), NOW)[0] == "void"
    # closed, price not final, UMA not done, closed recently -> wait
    assert fw.settle(closed([0.7, 0.3], uma="proposed"), NOW)[0] == "open"
    assert fw.settle(closed([0.7, 0.3], uma="proposed", closed_time=NOW - 8 * DAY), NOW)[0] == (
        "void"
    )
    with pytest.raises(fw.ForwardError):
        fw.settle({"error": "x"}, NOW)


def test_pnl_both_tracks(rule):
    f = 0.02
    win, ask = fw.pick_pnl(_pick("Yes"), 1, rule)
    assert win == pytest.approx((1 - 0.41) * (1 - f))
    assert ask == pytest.approx((1 - 0.45) * (1 - f))
    loss, ask = fw.pick_pnl(_pick("Yes"), 0, rule)
    assert loss == pytest.approx(-0.41) and ask == pytest.approx(-0.45)
    win, ask = fw.pick_pnl(_pick("No"), 0, rule)
    assert win == pytest.approx((1 - 0.61) * (1 - f))
    assert ask == pytest.approx((1 - 0.60) * (1 - f))
    _, ask = fw.pick_pnl(_pick("No", no_ask=""), 0, rule)
    assert ask is None


def test_score_void_and_open(rule):
    picks = [_pick() | {"market_id": str(i)} for i in (1, 2, 3)]
    c = FakeClient(
        [],
        markets={
            "1": closed([1, 0]) | {"id": "1"},
            "2": closed([0.5, 0.5]) | {"id": "2"},
            "3": {"id": "3", "closed": False},
        },
    )
    rows = fw.score_picks(c, rule, picks, set(), NOW)
    by = {r["market_id"]: r for r in rows}
    assert by["1"]["status"] == "resolved" and by["1"]["outcome"] == 1
    assert by["2"]["status"] == "void" and by["2"]["pnl_primary"] == ""
    assert "3" not in by
    assert fw.score_picks(c, rule, picks, {"1", "2"}, NOW) == []


# ---------------------------------------------------------------- log files


def test_append_only_guard(tmp_path):
    p = tmp_path / "results.csv"
    row = {"market_id": "1", "resolved_time": "2027-01-01T00:00:00Z", "outcome": 1}
    p.write_text(fw.append_only_text(p, fw.RESULT_COLS, [row | {"status": "resolved"}]))
    fw.append_only_text(p, fw.RESULT_COLS, [])  # unchanged: fine
    p.write_text(p.read_text().replace(",1,resolved", ",0,resolved"))  # edited in place
    fw.append_only_text(p, fw.RESULT_COLS, [])  # still a canonical prefix of itself
    p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))  # re-encoded
    with pytest.raises(fw.ForwardError, match="append-only"):
        fw.append_only_text(p, fw.RESULT_COLS, [])
    q = tmp_path / "picks.csv"
    q.write_text("market_id,price\n1,0.4\n")  # other columns
    with pytest.raises(fw.ForwardError, match="append-only"):
        fw.append_only_text(q, fw.PICK_COLS, [])


def test_tampered_picks_detected(rule, tmp_path):
    c = _client(rule, {1: 0.40})
    fw.run(tmp_path, ROOT / "forward/rule.json", client=c, now_ts=NOW, log=lambda *a: None)
    picks = tmp_path / "picks.csv"
    picks.write_text(picks.read_text().replace("0.400000", "0.300000"))
    with pytest.raises(fw.ForwardError, match="sha256"):
        fw.run(tmp_path, ROOT / "forward/rule.json", client=c, now_ts=NOW + 60)


def test_dry_run_writes_nothing(rule, tmp_path):
    c = _client(rule, {1: 0.40})
    fw.run(tmp_path / "log", ROOT / "forward/rule.json", client=c, now_ts=NOW, dry_run=True)
    assert not (tmp_path / "log").exists()


def test_summary_on_fixture(rule):
    picks = [
        _pick(ev="0.010000") | {"market_id": "1"},  # win
        _pick(ev="0.030000") | {"market_id": "2"},  # loss
        _pick(ev="0.060000", yes_ask="") | {"market_id": "3"},  # win, no ask
        _pick(ev="0.060000") | {"market_id": "4"},  # void
        _pick(ev="0.010000") | {"market_id": "5"},  # open
    ]
    results = [
        {"market_id": "1", "resolved_time": "2027-01-02T10:00:00Z", "status": "resolved"}
        | {"outcome": "1", "pnl_primary": "0.578200", "pnl_at_ask": "0.539000"},
        {"market_id": "2", "resolved_time": "2027-01-02T12:00:00Z", "status": "resolved"}
        | {"outcome": "0", "pnl_primary": "-0.410000", "pnl_at_ask": "-0.450000"},
        {"market_id": "3", "resolved_time": "2027-01-03T09:00:00Z", "status": "resolved"}
        | {"outcome": "1", "pnl_primary": "0.578200", "pnl_at_ask": ""},
        {"market_id": "4", "resolved_time": "2027-01-03T09:00:00Z", "status": "void"}
        | {"outcome": "", "pnl_primary": "", "pnl_at_ask": ""},
    ]
    s = fw.summarise(picks, results, rule, "abc", NOW)
    assert s["status"] == "interim" and s["rule_sha256"] == "abc"
    p0 = s["tracks"]["primary"]["0.00"]
    assert (p0["n_picks"], p0["n_open"], p0["n_resolved"], p0["n_void"]) == (5, 1, 3, 1)
    assert p0["total_pnl"] == pytest.approx(0.7464)
    assert p0["mean_pnl"] == pytest.approx(0.7464 / 3)
    assert p0["hit_rate"] == pytest.approx(2 / 3)
    assert p0["roi"] == pytest.approx(0.7464 / (3 * 0.41))
    assert p0["ci_lo"] <= p0["mean_pnl"] <= p0["ci_hi"]
    assert p0["cumulative"] == [
        {"date": "2027-01-02", "cum_pnl": pytest.approx(0.1682), "n": 2},
        {"date": "2027-01-03", "cum_pnl": pytest.approx(0.7464), "n": 3},
    ]
    a0 = s["tracks"]["at_ask"]["0.00"]
    assert (a0["n_resolved"], a0["n_na"]) == (2, 1)
    assert a0["roi"] == pytest.approx(0.089 / 0.9)
    p5 = s["tracks"]["primary"]["0.05"]
    assert (p5["n_picks"], p5["n_resolved"], p5["n_void"]) == (2, 1, 1)
    assert s["tracks"]["primary"]["0.02"]["n_picks"] == 3
    assert s["study_reference"]["n_bets"] == 283


def test_verdict_after_300(rule):
    picks = [_pick() | {"market_id": str(i)} for i in range(300)]
    res = [
        {"market_id": str(i), "resolved_time": "2027-01-02T00:00:00Z", "status": "resolved"}
        | {"outcome": "1", "pnl_primary": "0.5", "pnl_at_ask": "0.5"}
        for i in range(300)
    ]
    assert fw.summarise(picks, res[:299], rule, "x", NOW)["status"] == "interim"
    assert fw.summarise(picks, res, rule, "x", NOW)["status"] == "verdict"


def test_full_cycle_pick_then_score(rule, tmp_path):
    rp = ROOT / "forward/rule.json"
    c = _client(rule, {1: 0.40})
    fw.run(tmp_path, rp, client=c, now_ts=NOW, log=lambda *a: None)
    c.listing = []
    c.markets = {"1": closed([1, 0], closed_time=NOW + 8 * DAY) | {"id": "1"}}
    out = fw.run(tmp_path, rp, client=c, now_ts=NOW + 9 * DAY, log=lambda *a: None)
    assert out["stats"]["newly_resolved"] == 1
    r = fw.read_rows(tmp_path / "results.csv")
    assert r[0]["status"] == "resolved" and float(r[0]["pnl_primary"]) > 0
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["tracks"]["primary"]["0.00"]["n_resolved"] == 1
    runs = fw.read_rows(tmp_path / "runs.csv")
    assert runs[-1]["picks_sha256"] == fw.sha256_file(tmp_path / "picks.csv")
    # a third run settles nothing new
    out = fw.run(tmp_path, rp, client=c, now_ts=NOW + 10 * DAY, log=lambda *a: None)
    assert out["stats"]["newly_resolved"] == 0


# ---------------------------------------------------------------- review round 1

RULE = ROOT / "forward/rule.json"
QUIET = {"log": lambda *a: None}


def test_rule_outcome_text_defines_final(rule):  # F01: the grace is stated in the rule
    text = rule["outcome"]["rule"]
    assert "Final means after UMA resolution or 7 days after close" in text
    assert json.loads(RULE.read_text())["outcome"]["rule"] == text


def _live_client(handler):
    c = fw.LiveClient(min_interval=0, retries=2)
    c._http = httpx.Client(transport=httpx.MockTransport(handler))
    return c


def test_live_client_status_handling(monkeypatch):  # F02
    monkeypatch.setattr(fw.time, "sleep", lambda s: None)
    calls = []

    def handler(req):
        calls.append(req.url.path)
        code = {"/missing": 404, "/bad": 400, "/down": 503}.get(req.url.path, 200)
        return httpx.Response(code, json={"error": "x"} if code != 200 else {"ok": 1})

    c = _live_client(handler)
    assert c.get_json("https://h/ok", {}) == {"ok": 1}
    assert c.get_status_json("https://h/missing", {}) == (404, {"error": "x"})
    with pytest.raises(fw.ForwardError, match="404"):
        c.get_json("https://h/missing", {})
    assert c.get_status_json("https://h/bad", {}) == (400, {"error": "x"})
    with pytest.raises(fw.ForwardError, match="400"):
        c.get_json("https://h/bad", {})
    assert calls.count("/bad") == 2  # a bad request is answered at once, never retried
    with pytest.raises(fw.ForwardError, match="503"):
        c.get_json("https://h/down", {})
    assert calls.count("/down") == 2


@pytest.mark.parametrize(
    "payload",
    [
        None,  # 404 on prices-history
        {"error": "invalid token"},  # 200 error object without a data key
        {"history": [{"t": NOW - 60, "p": 1.5}]},  # the retired CLOB shape is not a history
        {"data": [{"timestamp": NOW - 60, "price": 1.5}]},
        {"data": [{"timestamp": "x", "price": 0.4}]},
        {"data": [{"timestamp": NOW - 60}]},
    ],
)
def test_history_errors_abort_before_writing(rule, tmp_path, payload):  # F02
    c = _client(rule, {1: 0.40})
    real = c.get_json

    def get_json(url, params, cache_key=None):
        return payload if url.endswith("/v2/prices-history") else real(url, params)

    c.get_json = get_json
    with pytest.raises(fw.ForwardError, match="history"):
        fw.run(tmp_path, RULE, client=c, now_ts=NOW, **QUIET)
    assert list(tmp_path.iterdir()) == []  # no seen.csv, nothing at all


def test_history_request_and_paging(rule):
    """v2 prices-history: token_id + bucket_seconds (fidelity minutes * 60), cursor paging."""
    pages = {
        None: {
            "data": [{"timestamp": NOW - 5 * DAY, "price": 0.5}],
            "pagination": {"has_more": True, "next_cursor": "c1"},
        },
        "c1": {
            "data": [{"timestamp": NOW - 3600, "price": 0.4}],
            "pagination": {"has_more": False, "next_cursor": None},
        },
    }
    seen = []

    class C:
        def get_json(self, url, params, cache_key=None):
            seen.append((url, dict(params)))
            return pages[params.get("cursor")]

    t, p = fw.fetch_live_history(C(), "tok")
    assert list(p) == [0.5, 0.4] and list(t) == [NOW - 5 * DAY, NOW - 3600]
    assert all(u == "https://data-api.polymarket.com/v2/prices-history" for u, _ in seen)
    assert seen[0][1] == {"token_id": "tok", "interval": "max", "bucket_seconds": 720 * 60}
    assert seen[1][1]["cursor"] == "c1" and len(seen) == 2


def test_valid_empty_history_is_no_price(rule):  # F02
    c = FakeClient([raw_market(1, NOW + 7 * DAY + 3600)], {"y1": []})
    _, picks, seen = fw.make_picks(c, rule, NOW, set(), **QUIET)
    assert picks == [] and seen[0]["decision"] == "no_price"


def test_book_missing_vs_malformed():  # F02, R2-02
    ok = {"asset_id": "t", "timestamp": "1800000000000", "bids": [], "asks": []}

    class C:
        def __init__(self, book, status=200):
            self.answer = (status, book)

        def get_status_json(self, url, params):
            return self.answer

    missing = {"bid": None, "ask": None, "last": None, "ts": None}
    assert fw.fetch_book(C(fw.NO_BOOK[1], 404), "t") == missing
    assert fw.fetch_book(C(ok), "t")["ts"] == NOW
    for bad in (
        None,  # 200 with a JSON null body
        [],
        {"error": "x"},
        ok | {"asset_id": "other"},
        ok | {"timestamp": None},
        ok | {"asks": None},
        ok | {"bids": [{"price": "abc"}]},
        ok | {"asks": [{"price": "1.2"}]},
        ok | {"last_trade_price": "-0.1"},
    ):
        with pytest.raises(fw.ForwardError):
            fw.fetch_book(C(bad), "t")
    for status, body in ((404, {"error": "other"}), (404, "Not Found"), (400, fw.NO_BOOK[1])):
        with pytest.raises(fw.ForwardError, match=f"HTTP {status}"):
            fw.fetch_book(C(body, status), "t")


@pytest.mark.parametrize(
    "status,body,missing",
    [
        (404, {"error": "No orderbook exists for the requested token id"}, True),
        (404, {"error": "not found"}, False),
        (400, {"error": "Invalid token id"}, False),
        (200, "null", False),
        (200, "[]", False),
    ],
)
def test_book_through_live_client(status, body, missing):  # R2-02
    def handler(req):
        if isinstance(body, str):
            return httpx.Response(status, text=body)
        return httpx.Response(status, json=body)

    c = _live_client(handler)
    if missing:
        assert fw.fetch_book(c, "t") == {"bid": None, "ask": None, "last": None, "ts": None}
    else:
        with pytest.raises(fw.ForwardError, match="CLOB book"):
            fw.fetch_book(c, "t")


def test_malformed_listing_fails_the_run(tmp_path):  # F03
    end = NOW + 7 * DAY + 3600
    no_active = raw_market(2, end)
    del no_active["active"]
    no_tokens = raw_market(5, end, clobTokenIds=json.dumps(["y5"]))
    for row in (
        {},
        no_active,
        raw_market(3, end, closed="false"),
        raw_market(4, end, endDate=""),
        no_tokens,
    ):
        c = FakeClient([row])
        with pytest.raises(fw.ForwardError):
            fw.run(tmp_path, RULE, client=c, now_ts=NOW, **QUIET)
        assert list(tmp_path.iterdir()) == []


def test_outcome_labels_exact():  # F03
    end = NOW + 7 * DAY + 3600
    assert fw.parse_live_market(raw_market(1, end, outcomes=(" Yes", "No")), NOW) is None
    assert fw.parse_live_market(raw_market(2, end, outcomes=("yes", "no")), NOW) is None


def test_malformed_settlement_fails(rule):  # F03
    pk = [_pick()]
    for bad in (
        closed([1, 0]) | {"id": "2"},  # another market's detail
        {k: v for k, v in closed([1, 0]).items() if k != "outcomePrices"},
        closed([2, -1]),
        closed([1, 0]) | {"closed": "true"},
        closed([1, 0]) | {"outcomes": json.dumps(["No", "Yes"])},
    ):
        with pytest.raises(fw.ForwardError):
            fw.score_picks(FakeClient([], markets={"1": bad}), rule, pk, set(), NOW)
    with pytest.raises(fw.ForwardError, match="garbage"):  # a 200 with a JSON null body
        fw.score_picks(FakeClient([], markets={"1": None}), rule, pk, set(), NOW)


def test_rule_bound_to_log(rule, tmp_path):  # F04
    log_dir = tmp_path / "log"
    fw.run(log_dir, RULE, client=_client(rule, {1: 0.40}), now_ts=NOW, **QUIET)
    # same parameters, different file: refused against the existing log
    same = tmp_path / "same.json"
    same.write_text(json.dumps(json.loads(RULE.read_text())) + "\n")
    fw.load_rule(same)
    c = _client(rule, {})
    with pytest.raises(fw.ForwardError, match="rule sha256"):
        fw.run(log_dir, same, client=c, now_ts=NOW + 600, **QUIET)
    assert c.calls == []
    # a version-1 file whose executable parameters differ from the code: refused outright
    for section, key, value in (
        ("costs", "half_spread", 0.0),
        ("universe", "min_volume_usd", 1000.0),
        ("price", "max_stale_days", 5.0),
        ("outcome", "clean_tol", 0.05),
        ("evaluation", "first_verdict_after_resolved_picks", 100),
    ):
        r = json.loads(RULE.read_text())
        r[section][key] = value
        other = tmp_path / f"{section}.json"
        other.write_text(json.dumps(r))
        with pytest.raises(fw.ForwardError, match=section):
            fw.load_rule(other)


def test_decision_time_and_book_time(rule):  # F05
    m = raw_market(1, NOW + 7 * DAY + 3600)
    h = [
        {"t": NOW - 3600, "p": 0.6},
        {"t": NOW + 300, "p": 0.4},  # after the run started, before the decision
        {"t": NOW + 900, "p": 0.9},  # after the decision: never used
    ]
    c = FakeClient([m], {"y1": h}, {"y1": book(0.4, 0.45), "n1": book(0.55, 0.6)})
    _, picks, _ = fw.make_picks(c, rule, NOW, set(), clock=lambda: NOW + 600, **QUIET)
    p = picks[0]
    assert float(p["price"]) == 0.4 and p["price_ts"] == iso(NOW + 300)
    assert p["run_time_utc"] == iso(NOW) and p["pick_time_utc"] == iso(NOW + 600)
    assert p["yes_book_ts"] == iso(NOW - 30) and p["no_book_ts"] == iso(NOW - 30)
    # closed between listing and recording: no pick, decided once
    c.markets = {"1": {"id": "1", "active": True, "closed": True}}
    _, picks, seen = fw.make_picks(c, rule, NOW, set(), clock=lambda: NOW + 600, **QUIET)
    assert picks == [] and seen[0]["decision"] == "closed"


def test_seen_and_missing_files_checked_before_network(rule, tmp_path):  # F06
    prices = {1: 0.40, 2: 0.03}
    fw.run(tmp_path, RULE, client=_client(rule, prices), now_ts=NOW, **QUIET)
    seen = tmp_path / "seen.csv"
    original = seen.read_text()
    assert "no_bet" in original
    seen.write_text("".join(line for line in original.splitlines(True) if "no_bet" not in line))
    c = _client(rule, prices)
    with pytest.raises(fw.ForwardError, match="seen.csv changed"):
        fw.run(tmp_path, RULE, client=c, now_ts=NOW + 600, **QUIET)
    seen.unlink()
    with pytest.raises(fw.ForwardError, match="seen.csv is missing"):
        fw.run(tmp_path, RULE, client=c, now_ts=NOW + 600, **QUIET)
    seen.write_text(original)
    (tmp_path / "runs.csv").unlink()
    with pytest.raises(fw.ForwardError, match="no recorded run"):
        fw.run(tmp_path, RULE, client=c, now_ts=NOW + 600, **QUIET)
    assert c.calls == []


@pytest.mark.parametrize("thr", [0.0, 0.02, 0.05])
def test_threshold_boundaries_survive_the_csv(rule, tmp_path, monkeypatch, thr):  # F08
    above = thr + 4e-7  # rounds to the threshold at six decimals
    evs = {1: thr, 2: above, 3: 0.2}
    prices = {1: 0.11, 2: 0.22, 3: 0.33}
    by_price = {prices[i]: ev for i, ev in evs.items()}
    monkeypatch.setattr(fw, "decide", lambda rule, price: (0.5, "Yes", by_price[price]))
    fw.run(tmp_path, RULE, client=_client(rule, prices), now_ts=NOW, **QUIET)
    picks = fw.read_rows(tmp_path / "picks.csv")
    stored = {p["market_id"]: float(p["ev"]) for p in picks}
    assert stored["2"] == above and ("1" in stored) == (thr > 0)
    s = fw.summarise(picks, [], rule, "x", NOW)["tracks"]["primary"]
    above_thr = {k: v["n_picks"] for k, v in s.items()}
    assert above_thr[f"{thr:.2f}"] == 2  # the pick just above thr, and the 0.2 one
    assert above_thr["0.00"] == (3 if thr > 0 else 2)


def test_resolved_time_source():  # F09
    early = closed([1, 0], closed_time=NOW - 3 * DAY)
    assert fw.settle(early, NOW) == ("resolved", 1, iso(NOW - 3 * DAY), "closedTime")
    no_ct = {k: v for k, v in early.items() if k != "closedTime"} | {"endDate": iso(NOW + 5 * DAY)}
    assert fw.settle(no_ct, NOW) == ("resolved", 1, iso(NOW), "observed")
    for bad in ("not a date", iso(NOW + DAY)):
        with pytest.raises(fw.ForwardError, match="closedTime"):
            fw.settle(early | {"closedTime": bad}, NOW)


def _workflow_step(name):
    text = (ROOT / ".github/workflows/forward.yml").read_text()
    after = text.split(f"- name: {name}", 1)[1]
    block = after.split("run: |\n", 1)[1]
    lines = []
    for line in block.splitlines():
        if line.strip().startswith("- ") and not line.startswith(" " * 10):
            break
        lines.append(line)
    return textwrap.dedent("\n".join(lines))


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("rc,expect", [(0, "fetch"), (2, "--orphan"), (128, None)])
def test_workflow_orphan_only_when_branch_absent(tmp_path, rc, expect):  # F10
    script = _workflow_step("Check out the log branch")
    fake = tmp_path / "bin" / "git"
    fake.parent.mkdir()
    fake.write_text(
        '#!/bin/sh\necho "$*" >> "$GIT_LOG"\n[ "$1" = ls-remote ] && exit "$RC"\nexit 0\n'
    )
    fake.chmod(0o755)
    log = tmp_path / "git.log"
    env = dict(os.environ, PATH=f"{fake.parent}:{os.environ['PATH']}", GIT_LOG=str(log), RC=str(rc))
    r = subprocess.run(["bash", "-e", "-c", script], env=env, capture_output=True, text=True)
    calls = log.read_text()
    if expect is None:
        assert r.returncode == rc and "worktree" not in calls and "orphan" not in calls
    else:
        assert r.returncode == 0 and expect in calls


def test_void_not_counted_as_resolved(rule, tmp_path):  # F11
    c = _client(rule, {1: 0.40, 4: 0.40})
    fw.run(tmp_path, RULE, client=c, now_ts=NOW, **QUIET)
    picked = [p["market_id"] for p in fw.read_rows(tmp_path / "picks.csv")]
    assert picked == ["1", "4"]
    c.listing = []
    c.markets = {
        "1": closed([1, 0], closed_time=NOW + 8 * DAY) | {"id": "1"},
        "4": closed([0.5, 0.5], closed_time=NOW + 8 * DAY) | {"id": "4"},
    }
    out = fw.run(tmp_path, RULE, client=c, now_ts=NOW + 9 * DAY, **QUIET)
    assert (out["stats"]["newly_resolved"], out["stats"]["newly_void"]) == (1, 1)
    last = fw.read_rows(tmp_path / "runs.csv")[-1]
    assert (last["newly_resolved"], last["newly_void"]) == ("1", "1")
    assert last["rule_sha256"] == fw.sha256_file(RULE)


# ---------------------------------------------------------------- review round 2


@pytest.mark.parametrize(
    "detail",
    [
        {"id": "1", "closed": False, "tags": []},  # active missing
        {"id": "1", "active": "true", "closed": False, "tags": []},
        {"id": "1", "active": True, "closed": "false", "tags": []},
        {"id": "2", "active": True, "closed": False, "tags": []},
    ],
)
def test_malformed_pick_detail_fails_the_run(rule, tmp_path, detail):  # R2-01
    c = _client(rule, {1: 0.40})
    c.markets = {"1": detail}
    with pytest.raises(fw.ForwardError):
        fw.run(tmp_path, RULE, client=c, now_ts=NOW, **QUIET)
    assert list(tmp_path.iterdir()) == []  # never recorded as "closed"


def test_settlement_judged_at_observation_time(rule, tmp_path):  # R2-03
    rp = RULE
    c = _client(rule, {1: 0.40, 2: 0.40})
    fw.run(tmp_path, rp, client=c, now_ts=NOW, **QUIET)
    start = NOW + 9 * DAY
    c.listing = []
    no_ct = {k: v for k, v in closed([0, 1]).items() if k != "closedTime"}
    c.markets = {
        # closed ten minutes into a run that started at `start`, seen at start + 11 min
        "1": closed([1, 0], closed_time=start + 600) | {"id": "1"},
        "2": no_ct | {"id": "2"},
    }
    ticks = iter([start + 660, start + 720])
    out = fw.run(tmp_path, rp, client=c, now_ts=start, clock=lambda: next(ticks), **QUIET)
    by = {r["market_id"]: r for r in out["new_results"]}
    assert by["1"]["resolved_time"] == iso(start + 600)
    assert by["1"]["resolved_time_source"] == "closedTime"
    assert by["2"]["resolved_time"] == iso(start + 720)
    assert by["2"]["resolved_time_source"] == "observed"
    assert fw.read_rows(tmp_path / "runs.csv")[-1]["run_time_utc"] == iso(start)


def test_published_picks_header(rule, tmp_path):  # R2-04
    fw.run(tmp_path, RULE, client=_client(rule, {1: 0.40}), now_ts=NOW, **QUIET)
    header = (tmp_path / "picks.csv").read_text().splitlines()[0]
    assert header == (
        "pick_time_utc,run_time_utc,market_id,slug,question,category,end_date,volume_at_pick,"
        "price,price_ts,yes_bid,yes_ask,no_bid,no_ask,last_trade,yes_book_ts,no_book_ts,"
        "p_hat,side,ev,rule_version"
    )
    row = fw.read_rows(tmp_path / "picks.csv")[0]
    assert row["pick_time_utc"] == iso(NOW) == row["run_time_utc"]


@pytest.mark.parametrize(
    "key,value",
    [
        ("form", "p_hat = expit(intercept + slope * logit(clip(price, 0.001, 0.999)))"),
        ("fitted_on", "data/other.parquet, all markets, horizon_days == 7"),
        ("n", "2863"),
        ("data_sha256", "x"),
        ("extra", 1),
    ],
)
def test_mapping_text_bound_to_code(tmp_path, key, value):  # R2-05
    r = json.loads(RULE.read_text())
    r["mapping"][key] = value  # coefficients unchanged
    other = tmp_path / "rule.json"
    other.write_text(json.dumps(r))
    with pytest.raises(fw.ForwardError, match="mapping"):
        fw.load_rule(other)
    c = FakeClient([])
    with pytest.raises(fw.ForwardError, match="mapping"):
        fw.run(tmp_path / "log", other, client=c, now_ts=NOW, **QUIET)  # empty log, first run
    assert c.calls == [] and not (tmp_path / "log").exists()


def test_missing_summary_fails_before_network(rule, tmp_path):  # R2-06
    fw.run(tmp_path, RULE, client=_client(rule, {1: 0.40}), now_ts=NOW, **QUIET)
    (tmp_path / "summary.json").unlink()
    c = _client(rule, {1: 0.40})
    with pytest.raises(fw.ForwardError, match="summary.json is missing"):
        fw.run(tmp_path, RULE, client=c, now_ts=NOW + 600, **QUIET)
    assert c.calls == []


def test_malformed_volume_and_labels(tmp_path):  # R2-07
    end = NOW + 7 * DAY + 3600
    bool_volume = raw_market(1, end)  # volumeNum absent, volume a boolean
    del bool_volume["volumeNum"]
    bool_volume["volume"] = True
    list_volume = raw_market(2, end, volumeNum=[50_000])
    null_labels = raw_market(3, end, outcomes=(None, None))
    num_labels = raw_market(4, end, outcomes=(1, 0))
    for row in (bool_volume, list_volume, null_labels, num_labels):
        with pytest.raises(fw.ForwardError):
            fw.parse_live_market(row, NOW)
        with pytest.raises(fw.ForwardError):
            fw.run(tmp_path, RULE, client=FakeClient([row]), now_ts=NOW, **QUIET)
        assert list(tmp_path.iterdir()) == []
    # well-formed markets outside the universe are still plain exclusions
    three = raw_market(5, end, outcomes=("Yes", "No", "Maybe"))
    three["clobTokenIds"] = json.dumps(["a", "b", "c"])
    assert fw.parse_live_market(three, NOW) is None
    str_volume = raw_market(6, end)
    del str_volume["volumeNum"]
    str_volume["volume"] = "50000.5"
    assert fw.parse_live_market(str_volume, NOW).volume == 50000.5

import json
import os
from pathlib import Path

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

    def get_json(self, url, params, cache_key=None):
        self.calls.append((url, params))
        if url.endswith("/markets/keyset"):
            return {"markets": self.listing}
        if url.endswith("/prices-history"):
            return {"history": self.history.get(params["market"], [])}
        if url.endswith("/book"):
            return self.books.get(params["token_id"])
        if "/markets/" in url:
            mid = url.rsplit("/", 1)[1]
            return self.markets.get(
                mid, {"id": mid, "closed": False, "tags": [{"label": "Politics"}]}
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

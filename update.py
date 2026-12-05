"""상승 초입 레이더 — 데이터 갱신 (GitHub Actions에서 30분마다 실행)

모든 주가·금리·실적 정보는 야후 파이낸스(yfinance)에서 받습니다.
대상: 미국 주식 (S&P 500 + 나스닥 100 구성 종목, 종목 목록만 위키백과에서 가져옴)
처리: 주가 묶음·금리·종목별 실적 추정·백테스트를 모두 병렬로 실행합니다.
"""
import io, json, math, os, time, datetime as dt
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
import yfinance as yf

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT, exist_ok=True)
NOW = time.time()
UA = {"User-Agent": "Mozilla/5.0 (rise-radar; GitHub Actions)"}

FUND_MAX_AGE_H = 20        # 실적 추정은 하루 한 번이면 충분
FUND_TIME_BUDGET = 12 * 60  # 실적 추정 수집에 쓸 최대 시간(초) — 넘으면 다음 실행에서 이어 받음
FUND_WORKERS = 4
PRICE_WORKERS = 6
BACKTEST_MAX_AGE_H = 24 * 6


# ---------------- 공통 ----------------
def load(name, default):
    try:
        with open(os.path.join(OUT, name), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save(name, obj):
    tmp = os.path.join(OUT, name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    os.replace(tmp, os.path.join(OUT, name))


def num(v, d=4):
    """JSON에 넣을 수 있는 숫자로 (NaN·무한대는 None)."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return round(v, d) if math.isfinite(v) else None


def clamp(v, a, b):
    return max(a, min(b, v))


def z(v):
    """빈 값(NaN)은 0으로."""
    try:
        v = float(v)
        return v if math.isfinite(v) else 0.0
    except (TypeError, ValueError):
        return 0.0


# ---------------- 종목 목록 ----------------
def universe():
    def table(url, lo, hi):
        html = requests.get(url, headers=UA, timeout=30).text
        for t in pd.read_html(io.StringIO(html)):
            col = next((c for c in ("Symbol", "Ticker", "Ticker symbol") if c in t.columns), None)
            if col and lo <= len(t) <= hi:          # 구성 종목 표만 (행 수로 확인)
                return [str(s).strip().replace(".", "-") for s in t[col].tolist() if str(s).strip()]
        print("표를 못 찾음:", url)
        return []

    with ThreadPoolExecutor(2) as ex:
        f1 = ex.submit(table, "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", 480, 520)
        f2 = ex.submit(table, "https://en.wikipedia.org/wiki/Nasdaq-100", 95, 110)
        tick = []
        for f in (f1, f2):
            try:
                tick += f.result()
            except Exception as e:
                print("종목 목록 실패:", e)
        tick = sorted(set(tick))
    if len(tick) < 400:                       # 실패하면 지난번 목록 사용
        tick = load("universe.json", tick)
    else:
        save("universe.json", tick)
    return tick


# ---------------- 야후: 주가 (yfinance 자체 병렬 다운로드) ----------------
# 주의: yf.download는 내부 공용 저장소를 써서 여러 스레드에서 동시에 부르면 결과가 섞입니다.
# 그래서 한 번만 부르고, 그 안에서 yfinance가 종목들을 병렬(threads=N)로 받게 합니다.
def _download(tickers, period, interval):
    for attempt in range(3):
        try:
            d = yf.download(tickers, period=period, interval=interval, auto_adjust=True,
                            progress=False, group_by="column", threads=PRICE_WORKERS)
            if d is not None and len(d):
                return d
        except Exception as e:
            print("download 재시도", attempt, e)
        time.sleep(5 * (attempt + 1))
    return None


def prices(tickers, period, interval):
    d = _download(tickers, period, interval)
    if d is None:
        raise SystemExit("야후 주가를 하나도 받지 못했습니다")
    C = d["Close"]
    miss = [t for t in tickers if t not in C.columns or C[t].notna().sum() < 40]
    if 0 < len(miss) < len(tickers) // 2:          # 빠진 종목만 한 번 더
        time.sleep(5)
        d2 = _download(miss, period, interval)
        if d2 is not None:
            d = pd.concat([d.drop(columns=[c for c in d.columns if c[1] in miss]), d2], axis=1)
    d = d.loc[:, ~d.columns.duplicated()].sort_index()
    C, H, L = d["Close"], d["High"], d["Low"]
    keep = C.columns[C.notna().sum() >= 40]
    return C[keep].astype(float), H[keep].astype(float), L[keep].astype(float)


# ---------------- 야후: 금리 (종목별 병렬) ----------------
def _hist(sym):
    for attempt in range(3):
        try:
            h = yf.Ticker(sym).history(period="9mo", interval="1d", auto_adjust=True)
            if len(h):
                return h["Close"].dropna()
        except Exception:
            pass
        time.sleep(2 * (attempt + 1))
    return None


def macro():
    keys = [("^TNX", "y10"), ("^IRX", "y3m"), ("^FVX", "y5")]
    old = load("data.json", {}).get("macro", {})
    out = {}
    with ThreadPoolExecutor(len(keys)) as ex:
        for (sym, key), s in zip(keys, ex.map(_hist, [k[0] for k in keys])):
            if s is None or not len(s):
                if key in old: out[key] = old[key]
                continue
            out[key] = {"d": [x.strftime("%Y-%m-%d") for x in s.index[-130:]],
                        "v": [num(v, 3) for v in s.values[-130:]]}
    return out


# ---------------- 야후: 실적 추정 (종목별 병렬) ----------------
def one_fund(t):
    tk = yf.Ticker(t)
    info = {}
    for attempt in range(3):                     # 야후가 잠깐 막으면 2·4·6초 쉬고 재시도
        try:
            info = tk.info or {}
            if info.get("sector") or info.get("shortName"):
                break
        except Exception:
            pass
        time.sleep(2 * (attempt + 1))
    # 야후가 일시적으로 막아 빈 응답이면 1시간 뒤 다시 시도하도록 시각을 앞당겨 기록
    r = {"at": NOW if info else NOW - (FUND_MAX_AGE_H - 1) * 3600,
         "n": info.get("shortName") or info.get("longName") or t,
         "sec": info.get("sector"), "ind": info.get("industry"),
         "mc": num(info.get("marketCap"), 0), "fpe": num(info.get("forwardPE"), 2),
         "teps": num(info.get("trailingEps"), 3), "feps": num(info.get("forwardEps"), 3),
         "eg": num(info.get("earningsGrowth")), "rg": num(info.get("revenueGrowth")),
         "tgt": num(info.get("targetMeanPrice"), 2), "rec": num(info.get("recommendationMean"), 2)}
    try:   # 애널리스트 EPS 추정치가 90일 전보다 올랐나 (진짜 '실적 상향')
        et = tk.eps_trend
        if et is not None and len(et):
            row = et.loc["+1y"] if "+1y" in et.index else et.loc["0y"]
            cur, old, o30 = float(row["current"]), float(row["90daysAgo"]), float(row["30daysAgo"])
            if math.isfinite(cur) and math.isfinite(old) and abs(old) > 1e-6:
                r["rev90"] = num((cur - old) / abs(old))
            if math.isfinite(cur) and math.isfinite(o30) and abs(o30) > 1e-6:
                r["rev30"] = num((cur - o30) / abs(o30))
    except Exception:
        pass
    return t, r


def fundamentals(tickers):
    fund = load("fund.json", {})
    stale = [t for t in tickers if (NOW - fund.get(t, {}).get("at", 0)) / 3600 > FUND_MAX_AGE_H]
    stale.sort(key=lambda t: fund.get(t, {}).get("at", 0))     # 오래된 것부터
    print(f"실적 추정 갱신 대상 {len(stale)}")
    deadline = time.time() + FUND_TIME_BUDGET

    def job(t):
        if time.time() > deadline:          # 시간 초과분은 건너뛰고 다음 실행에서
            return t, None
        return one_fund(t)

    done = 0
    with ThreadPoolExecutor(FUND_WORKERS) as ex:
        futs = [ex.submit(job, t) for t in stale]
        for f in as_completed(futs):
            try:
                t, r = f.result()
                if r is None:
                    continue
                done += 1
                if r.get("sec") or t not in fund:      # 빈 응답으로 좋은 값을 덮지 않음
                    fund[t] = r
                else:
                    fund[t]["at"] = r["at"]            # 기존 값은 두고 재시도 시각만 갱신
            except Exception as e:
                print("fund 실패", e)
    print("실적 추정 받음", done)
    keep = set(tickers)
    fund = {t: v for t, v in fund.items() if t in keep}
    save("fund.json", fund)
    return fund


# ---------------- 단계 판정 (사이트·백테스트 공통 규칙) ----------------
def stage_frame(C, H, L, spy):
    m20 = C.rolling(20).mean()
    m20b = m20.shift(4)
    ext = C / m20 - 1
    slope = m20 / m20b - 1
    up = C >= m20
    above = up & m20.notna()
    cs = above.astype(int).cumsum()
    wa = cs - cs.where(~above).ffill().fillna(0)
    below = (~up) & m20.notna()
    cb = below.astype(int).cumsum()
    wb = cb - cb.where(~below).ffill().fillna(0)
    hi = H.rolling(52, min_periods=30).max()
    dd = C / hi - 1
    r26 = C / C.shift(26) - 1
    off = C / C.rolling(26).min() - 1
    sp = spy.reindex(C.index).ffill()
    rs4 = (C / C.shift(4) - 1).sub(sp / sp.shift(4) - 1, axis=0)
    rs13 = (C / C.shift(13) - 1).sub(sp / sp.shift(13) - 1, axis=0)
    rs26 = r26.sub(sp / sp.shift(26) - 1, axis=0)
    accel = rs4 - rs13 / 3.25
    conds = [up & ((ext > .15) | ((dd > -.04) & (r26 > .25))),
             up & (wa <= 8) & (ext <= .10) & (dd <= -.08) & (slope > -.01),
             up & (slope < -.01),
             up,
             (~up) & (slope < -.006),
             (~up) & ((accel > 0) | (off > .06))]
    names = ["ext", "early", "base", "mid", "down", "turn"]
    st = np.select([c.to_numpy(dtype=bool) for c in conds], names, default="base")
    st = pd.DataFrame(st, index=C.index, columns=C.columns)
    # 검증(research.py)에서 가장 강했던 두 신호: 고점 대비 30% 넘게 빠진 '깊은 바닥'에서
    #   dturn  = 20주선이 평평해지며 돌아서는 중 (20주선 돌파 전)
    #   dearly = 20주선을 막 넘은 지 4주 이내
    deep = dd < -.30
    st = st.mask((st == "turn") & deep, "dturn").mask((st == "early") & deep & (wa <= 4), "dearly")
    st = st.where(m20b.notna() & hi.notna() & C.notna())
    lo26 = C.rolling(26).min()
    return dict(st=st, lo26=lo26, m20=m20, ext=ext, slope=slope, wa=wa, wb=wb, dd=dd, off=off,
                rs4=rs4, rs26=rs26, accel=accel, r26=r26)


BASE = {"dturn": 82, "dearly": 78, "early": 58, "turn": 50, "base": 44, "mid": 48, "ext": 26, "down": 14}


def early_score(st, accel, dd, slope, wa, ext):
    e = BASE[st] + clamp(accel * 120, -10, 10)
    if st in ("early", "turn", "dearly", "dturn"):
        e += clamp(-dd * 25, 0, 10)
        if 0 <= slope < .04: e += 5
        if 1 <= wa <= 4: e += 4
    if st == "mid":
        e -= clamp((ext - .05) * 60, 0, 12)
    return int(round(clamp(e, 3, 97)))


def fund_score(f, sec_pe):
    s, why = 50.0, []
    rev = f.get("rev90")
    if rev is not None:
        s += clamp(rev * 150, -20, 20)
    te, fe = f.get("teps"), f.get("feps")
    fg = (fe / te - 1) if (te and fe and te > 0) else None
    if fg is not None:
        s += clamp(fg * 40, -10, 12)
    fpe, med = f.get("fpe"), sec_pe.get(f.get("sec"))
    if fpe and fpe > 0 and med:
        s += clamp((med / fpe - 1) * 20, -12, 12)
    elif te is not None and te < 0:
        s -= 8
    return int(round(clamp(s, 5, 95))), fg


# ---------------- 자동 백테스트 (단계별 병렬 집계) ----------------
def backtest(tickers):
    bt = load("backtest.json", {})
    if bt.get("at") and (NOW - bt["at"]) / 3600 < BACKTEST_MAX_AGE_H:
        return
    print("백테스트 실행")
    C, H, L = prices(tickers + ["SPY"], "12y", "1wk")
    if "SPY" not in C.columns:
        return
    spy = C["SPY"]
    C, H, L = C.drop(columns="SPY"), H.drop(columns="SPY"), L.drop(columns="SPY")
    F = stage_frame(C, H, L, spy)
    st = F["st"].iloc[::2]                                   # 2주 간격 표본
    accel = F["accel"].iloc[::2]
    last = C.index.max()

    def stats(w):
        fe = (C.shift(-w) / C - 1).sub(spy.shift(-w) / spy - 1, axis=0).iloc[::2]
        long = pd.DataFrame({"st": st.stack(future_stack=True), "ex": fe.stack(future_stack=True),
                             "ac": accel.stack(future_stack=True)}).dropna()
        long["date"] = long.index.get_level_values(0)
        out = {}
        for name, g in [("all", long), ("recent", long[long.date >= last - pd.Timedelta(days=5 * 365)])]:
            rows = {}
            for k, gg in g.groupby("st"):
                rows[k] = summarize(gg.ex)
            e2 = g[(g.st == "early") & (g.ac > 0)]
            rows["early_rs"] = summarize(e2.ex)
            rows["ALL"] = summarize(g.ex)
            out[name] = rows
        return out

    with ThreadPoolExecutor(2) as ex:
        r13, r26 = ex.map(stats, [13, 26])
    save("backtest.json", {"at": NOW, "from": C.index.min().strftime("%Y-%m-%d"),
                           "to": last.strftime("%Y-%m-%d"), "n": int(C.shape[1]), "w13": r13, "w26": r26})


def summarize(s):
    s = s.dropna()
    if not len(s):
        return {"n": 0}
    return {"n": int(len(s)), "mean": num(s.mean()), "med": num(s.median()), "win": num((s > 0).mean(), 3)}


# ---------------- 실행 ----------------
def main():
    tick = universe()
    print("종목 수", len(tick))
    # 주가·금리·실적 추정을 동시에
    with ThreadPoolExecutor(3) as ex:
        fp = ex.submit(prices, tick + ["SPY"], "2y", "1wk")
        fm = ex.submit(macro)
        ff = ex.submit(fundamentals, tick)
        C, H, L = fp.result()
        mac = fm.result()
        fund = ff.result()

    if "SPY" not in C.columns:
        raise SystemExit("기준 지수(SPY) 시세가 없어 이번 갱신을 건너뜁니다")
    spy = C["SPY"]
    C, H, L = C.drop(columns="SPY"), H.drop(columns="SPY"), L.drop(columns="SPY")
    F = stage_frame(C, H, L, spy)

    pes = {}
    for t, f in fund.items():
        if f.get("sec") and f.get("fpe") and 0 < f["fpe"] < 200:
            pes.setdefault(f["sec"], []).append(f["fpe"])
    sec_pe = {k: float(np.median(v)) for k, v in pes.items() if len(v) >= 5}

    rows = []
    for t in C.columns:
        c = C[t].dropna()
        if len(c) < 40:
            continue
        i = c.index[-1]
        st = F["st"].at[i, t]
        if not isinstance(st, str):
            continue
        g = lambda k: F[k].at[i, t]
        f = fund.get(t, {})
        fs, fg = fund_score(f, sec_pe)
        rev = f.get("rev90")
        trap = st in ("early", "turn", "dearly", "dturn") and ((rev is not None and rev < -.02) or (f.get("teps") is not None and f["teps"] < 0 and (fg is None or fg < 0)))
        lows = L[t].dropna()
        highs = H[t].dropna()
        rows.append({
            "t": t, "n": f.get("n", t), "sec": f.get("sec"), "ind": f.get("ind"), "mc": f.get("mc"),
            "p": num(c.iloc[-1], 2), "date": i.strftime("%Y-%m-%d"), "m20": num(g("m20"), 2),
            "ext": num(g("ext")), "slope": num(g("slope")), "wa": int(z(g("wa"))), "wb": int(z(g("wb"))),
            "dd": num(g("dd")), "off": num(g("off")), "rs4": num(g("rs4")), "rs26": num(g("rs26")),
            "accel": num(g("accel")), "hi13": num(highs.iloc[-14:-1].max(), 2), "low4": num(lows.iloc[-4:].min(), 2), "lo26": num(g("lo26"), 2),
            "st": st, "early": early_score(st, z(g("accel")), z(g("dd")), z(g("slope")), int(z(g("wa"))), z(g("ext"))),
            "fund": fs, "trap": bool(trap), "rev90": f.get("rev90"), "rev30": f.get("rev30"), "fg": num(fg),
            "fpe": f.get("fpe"), "eg": f.get("eg"), "rg": f.get("rg"), "tgt": f.get("tgt"), "rec": f.get("rec"),
            "secpe": num(sec_pe.get(f.get("sec")), 1), "fat": f.get("at"),
        })

    save("data.json", {"updated": NOW, "src": "Yahoo Finance (yfinance)", "count": len(rows),
                       "priceDate": C.index[-1].strftime("%Y-%m-%d"), "macro": mac, "rows": rows})
    print("저장", len(rows), "종목")
    try:                       # 검증이 실패해도 새 데이터 저장은 지켜야 함
        backtest(tick)
    except Exception as e:
        print("백테스트 실패 (다음 실행에서 재시도):", e)


if __name__ == "__main__":
    main()

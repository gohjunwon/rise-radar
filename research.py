"""초입 규칙 후보 비교 (GitHub Actions에서 수동 실행) — 결과: data/research.json

조건: '이미 오른 종목'은 제외 (20주선 대비 +10% 이내, 52주 고점 대비 −8% 이하)인 상태에서
어떤 추가 조건이 실제로 SPY 대비 초과수익을 냈는지 지난 12년 주간 데이터로 비교합니다.
"""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import update as U


def main():
    tick = U.universe()
    C, H, L = U.prices(tick + ["SPY"], "12y", "1wk")
    spy = C["SPY"]
    C, H, L = C.drop(columns="SPY"), H.drop(columns="SPY"), L.drop(columns="SPY")
    F = U.stage_frame(C, H, L, spy)
    st, ext, dd, slope, wa, accel, rs26, off = (F[k] for k in ["st", "ext", "dd", "slope", "wa", "accel", "rs26", "off"])
    m40 = C.rolling(40).mean()
    s40 = m40 / m40.shift(8) - 1
    ext40 = C / m40 - 1
    up = C >= F["m20"]
    notrun = (ext <= .10) & (dd <= -.08)            # 이미 오른 종목 제외 (공통 조건)

    V = {
        "A 상승 초입 (현재 규칙)": st == "early",
        "B 초입 + 26주 시장 대비 강함": (st == "early") & (rs26 > 0),
        "C 초입 + 40주선 상승 중": (st == "early") & (s40 > 0),
        "D 얕은 조정(고점 −8~−25%) 초입": (st == "early") & (dd >= -.25),
        "E 장기 상승 속 눌림목": notrun & up & (s40 > .02) & (ext40 > 0) & (ext40 < .08) & (dd >= -.25),
        "F 눌림목 + 시장 대비 강함": notrun & up & (s40 > .02) & (ext40 > 0) & (ext40 < .08) & (dd >= -.25) & (rs26 > 0),
        "G 돌아서는 중 + 40주선 상승": (st == "turn") & (s40 > 0),
        "H 깊은 바닥(고점 −30% 이하) 초입": (st == "early") & (dd < -.30),
        "I 초입 + 힘 가속 + 40주선 상승": (st == "early") & (accel > 0) & (s40 > 0),
        "참고: 이미 상승": st == "ext",
        "참고: 전체 평균": C.notna() & st.notna(),
    }
    last = C.index.max()
    recent = C.index >= last - pd.Timedelta(days=5 * 365)
    fwd = {w: (C.shift(-w) / C - 1).sub(spy.shift(-w) / spy - 1, axis=0) for w in (13, 26)}

    def evaluate(item):
        name, mask = item
        mask = mask.fillna(False).astype(bool).iloc[::2]
        out = {}
        for w, fe in fwd.items():
            fe = fe.iloc[::2]
            for per, rows in (("all", slice(None)), ("recent", recent[::2])):
                v = fe.where(mask)
                if per == "recent":
                    v = v[rows]
                s = v.stack().dropna()
                # 같은 주에 몰린 신호의 영향을 줄이려고 '주별 평균의 평균'도 계산
                wk = v.mean(axis=1).dropna()
                out[f"w{w}_{per}"] = {"n": int(len(s)), "mean": U.num(s.mean()), "med": U.num(s.median()),
                                      "win": U.num((s > 0).mean(), 3), "wkmean": U.num(wk.mean()), "weeks": int(len(wk))}
        return name, out

    with ThreadPoolExecutor(4) as ex:
        res = dict(ex.map(evaluate, V.items()))
    U.save("research.json", {"at": U.NOW, "from": C.index.min().strftime("%Y-%m-%d"),
                             "to": last.strftime("%Y-%m-%d"), "n": int(C.shape[1]), "res": res})
    for k, v in res.items():
        print(k, {p: (v[p]["mean"], v[p]["wkmean"], v[p]["win"], v[p]["n"]) for p in v})


if __name__ == "__main__":
    main()

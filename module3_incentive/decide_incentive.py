"""모듈 3: 수급 불균형 지표로 구역별 기사 인센티브를 정하고, 기사 반응 가정에 따른 효과를 비교

실행: python module3_incentive/decide_incentive.py
입력:
  data/forecast_valid.csv, data/forecast_test.csv  (모듈 2)
  data/dropoff_table.csv, data/demand_table.csv    (모듈 1)
  data/taxi_zone_lookup.csv                        (모듈 2가 내려받음)
출력:
  data/allocation.csv          구간별 구역별 배분 결과 (산출물 3, 열은 기록_기준값.md)
  docs/incentive_tables.md     결정 메모에 넣을 표 (자동 생성)
"""
import os

import numpy as np
import pandas as pd

DATA_DIR = "data"
DOCS_DIR = "docs"
T = "구간 시작 시각"

# ---- 함께 정한 값 (결정 기록 참고) ----
TRAIN = ("2026-09-01", "2026-10-01")   # 예산 가중치를 만드는 과거 기간 (9월)
AVG_BUDGET = 5000                      # 결정 9: 30분당 평균 예산 ($), 도시 전체 기사 수입의 약 1.5%
MIN_BUDGET = 1000                      # 결정 9: 구간당 최소 예산 ($)
PAY_PER_RIDE = 10                      # 결정 10: 부족 1건당 최대 $10 (이동 약 10분 x 1분당 약 $1)
RESPONSE = {"낮은 값": 0.3, "높은 값": 0.8}  # 결정 12: $10을 걸었을 때 실제로 넘어오는 비율
DAY_GROUP = {0: "월~목", 1: "월~목", 2: "월~목", 3: "월~목", 4: "금", 5: "토", 6: "일"}


# ---------------------------------------------------------------- 공급 신호
def supply_signal():
    """결정 8: 공급 신호 = 직전 30분 동안 그 구역의 하차 건수 (결정 시점 전에 이미 아는 값)."""
    do = pd.read_csv(os.path.join(DATA_DIR, "dropoff_table.csv"), parse_dates=[T])
    do = do.sort_values(["구역", T])
    do["공급 신호"] = do.groupby("구역")["하차 건수"].shift(1)
    return do[["구역", T, "공급 신호"]]


# ---------------------------------------------------------------- 예산 상한
def budget_table(supply):
    """결정 9: 9월의 요일 구분 x 시간대별 평균 부족량에 비례, 평균 $5,000, 최소 $1,000."""
    dm = pd.read_csv(os.path.join(DATA_DIR, "demand_table.csv"), parse_dates=[T])
    dm = dm[(dm[T] >= TRAIN[0]) & (dm[T] < TRAIN[1])].merge(supply, on=["구역", T]).dropna()
    dm["부족량"] = (dm["승차 건수"] - dm["공급 신호"]).clip(lower=0)
    city = dm.groupby(T)["부족량"].sum().reset_index()
    city["요일 구분"] = city[T].dt.dayofweek.map(DAY_GROUP)
    city["시간대"] = city[T].dt.hour * 2 + city[T].dt.minute // 30
    w = city.groupby(["요일 구분", "시간대"])["부족량"].mean()
    w = (w / city["부족량"].mean()).rename("가중치").reset_index()
    w["예산 상한"] = (AVG_BUDGET * w["가중치"]).clip(lower=MIN_BUDGET).round(0)
    return w


def add_budget(df, w):
    df = df.copy()
    df["요일 구분"] = df[T].dt.dayofweek.map(DAY_GROUP)
    df["시간대"] = df[T].dt.hour * 2 + df[T].dt.minute // 30
    return df.merge(w[["요일 구분", "시간대", "예산 상한"]], on=["요일 구분", "시간대"], how="left")


# ---------------------------------------------------------------- 인센티브 함수
def allocate(df, margin):
    """결정 10: 구역 배분 = 예산 상한 x (구역 부족량 / 구간 전체 부족량), 부족 1건당 최대 $10.
    margin: 부족량에서 뺄 값 (결정 11의 '오차 차감'이면 구역별 검증 MAE, '같은 처리'면 0)."""
    df = df.copy()
    df["지표(부족량)"] = (df["예측 수요"] - df["공급 신호"]).clip(lower=0)
    gap = (df["지표(부족량)"] - margin).clip(lower=0)
    total = gap.groupby(df[T]).transform("sum")
    share = np.where(total > 0, gap / total.replace(0, 1), 0)
    alloc = np.minimum(df["예산 상한"] * share, PAY_PER_RIDE * gap)
    df["배분"] = np.floor(alloc * 100) / 100          # 내림해서 구간 합계가 상한을 넘지 않게
    return df


def useful_money(df, actual):
    """배분한 돈 중 실제 부족을 메우는 데 쓰일 수 있었던 돈 (실제 부족 1건당 최대 $10)."""
    real_gap = (actual - df["공급 신호"]).clip(lower=0)
    return float(np.minimum(df["배분"], PAY_PER_RIDE * real_gap).sum())


# ---------------------------------------------------------------- 기사 반응
def simulate(df, zones, r):
    """결정 12: 반응률 r이면 배분 $10당 r명이 넘어온다. 같은 행정구에서 공급이 남는 구역에서 오고,
    남는 만큼까지만 빠진다. 예상 효과는 공급 부족량(예측 수요 - 공급 신호)의 변화로 계산한다."""
    d = df.merge(zones[["구역", "행정구"]], on="구역", how="left")
    d["유입"] = r * d["배분"] / PAY_PER_RIDE
    d["여유"] = (d["공급 신호"] - d["예측 수요"]).clip(lower=0)
    key = [T, "행정구"]
    need = d.groupby(key)["유입"].transform("sum")
    room = d.groupby(key)["여유"].transform("sum")
    scale = np.where(need > room, room / need.replace(0, 1), 1.0)   # 여유가 모자라면 비례로 줄임
    d["유입"] = d["유입"] * scale
    moved = d.groupby(key)["유입"].transform("sum")
    d["유출"] = np.where(room > 0, moved * d["여유"] / room.replace(0, 1), 0)
    d["바뀐 공급"] = d["공급 신호"] + d["유입"] - d["유출"]
    d["부족량 전"] = (d["예측 수요"] - d["공급 신호"]).clip(lower=0)
    d["부족량 후"] = (d["예측 수요"] - d["바뀐 공급"]).clip(lower=0)
    return d


# ---------------------------------------------------------------- 리포트
def md(df, floatfmt=".1f"):
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else format(v, floatfmt)
        return str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def load(name, supply, w):
    df = pd.read_csv(os.path.join(DATA_DIR, name), parse_dates=[T])
    df = df.rename(columns={"예측 승차 건수": "예측 수요"})
    df = df.merge(supply, on=["구역", T], how="left").dropna(subset=["공급 신호", "예측 수요"])
    return add_budget(df, w)


def main():
    os.makedirs(DOCS_DIR, exist_ok=True)
    zones = pd.read_csv(os.path.join(DATA_DIR, "taxi_zone_lookup.csv")).rename(
        columns={"LocationID": "구역", "Borough": "행정구", "Zone": "구역 이름"})[["구역", "행정구", "구역 이름"]]
    supply = supply_signal()
    w = budget_table(supply)
    out = []

    # 예산 상한 표
    piv = w.pivot(index="시간대", columns="요일 구분", values="예산 상한")[["월~목", "금", "토", "일"]]
    piv = piv.iloc[::2].reset_index()                       # 1시간 간격으로만 보여 줌
    piv.insert(0, "시각", piv["시간대"].map(lambda s: f"{s // 2:02d}:00"))
    out.append(f"## 예산 상한 (30분 구간당, 단위 $)\n\n평균 ${AVG_BUDGET:,}, 최소 ${MIN_BUDGET:,}, "
               "9월의 요일 구분 x 시간대별 평균 부족량에 비례. 정시 구간만 표시.\n\n" +
               md(piv.drop(columns="시간대"), ".0f"))

    # 결정 11: 오차 큰 구역 처리 방식을 검증 기간에서 비교
    va = load("forecast_valid.csv", supply, w)
    zone_mae = (va["승차 건수"] - va["예측 수요"]).abs().groupby(va["구역"]).mean().rename("검증 MAE")
    rows, methods = [], {}
    for name, use_margin in [("같은 처리", False), ("오차 차감 (검증 MAE만큼 빼기)", True)]:
        margin = va["구역"].map(zone_mae).fillna(0) if use_margin else 0
        a = allocate(va, margin)
        spent, useful = float(a["배분"].sum()), useful_money(a, a["승차 건수"])
        rows.append({"방식": name, "쓴 돈($)": spent, "실제 부족에 쓰인 돈($)": useful,
                     "유효 비율(%)": useful / spent * 100 if spent else 0})
        methods[name] = use_margin
    cmp = pd.DataFrame(rows)
    best = cmp.loc[cmp["실제 부족에 쓰인 돈($)"].idxmax(), "방식"]
    out.append("## 오차가 큰 구역 처리 방식 비교 (검증 기간 10/1~10/14)\n\n" + md(cmp, ",.0f") +
               f"\n\n선택: **{best}** (같은 예산으로 실제 부족을 더 많이 메운 쪽)")

    # 테스트 기간 배분 -> allocation.csv
    te = load("forecast_test.csv", supply, w)
    margin = te["구역"].map(zone_mae).fillna(0) if methods[best] else 0
    a = allocate(te, margin)
    alloc = a[[T, "구역", "예측 수요", "공급 신호", "배분", "예산 상한"]].copy()
    alloc["예측 수요"] = alloc["예측 수요"].round(2)
    alloc = alloc.sort_values([T, "구역"])
    # 기록_기준값.md 규칙 검사
    by_slot = alloc.groupby(T).agg(합=("배분", "sum"), 상한=("예산 상한", "first"))
    assert (by_slot["합"] <= by_slot["상한"] + 1e-6).all(), "구간 배분 합계가 예산 상한을 넘음"
    assert (alloc.loc[alloc["예측 수요"] <= alloc["공급 신호"], "배분"] == 0).all(), "공급이 충분한 구역에 배분됨"
    assert (alloc["배분"] >= 0).all()
    alloc.to_csv(os.path.join(DATA_DIR, "allocation.csv"), index=False)
    print(f"[저장] data/allocation.csv {len(alloc):,}행, 규칙 검사 통과")

    # 공항 처리 결과 (오차가 가장 큰 구역)
    air = a[a["구역"].isin([132, 138])].groupby("구역").agg(
        평균_지표=("지표(부족량)", "mean"), 총_배분=("배분", "sum")).reset_index().merge(zones, on="구역")
    out.append("## 공항(오차가 가장 큰 구역) 배분 (테스트 기간 합계)\n\n" +
               md(air[["구역", "구역 이름", "평균_지표", "총_배분"]].rename(
                   columns={"평균_지표": "평균 부족량(건)", "총_배분": "총 배분($)"}), ",.1f"))

    # 대표 구간의 구역별 배분표 (배분 합계가 가장 큰 구간)
    slot = a.groupby(T)["배분"].sum().idxmax()
    s = a[a[T] == slot].merge(zones, on="구역").sort_values("배분", ascending=False)
    s["1건당 인센티브($)"] = np.where(s["지표(부족량)"] > 0, s["배분"] / s["지표(부족량)"], 0)
    tab = s.head(10)[["구역", "구역 이름", "예측 수요", "공급 신호", "지표(부족량)", "1건당 인센티브($)", "배분"]]
    out.append(f"## 구역별 배분표 (보인 구간: {slot:%Y-%m-%d %H:%M}~30분, 배분 단위 $, "
               f"예산 상한 ${s['예산 상한'].iloc[0]:,.0f}, 배분 상위 10개 구역)\n\n" +
               md(tab.rename(columns={"배분": "배분($)"}), ",.1f") +
               f"\n\n이 구간 배분 합계 ${s['배분'].sum():,.0f}, 배분 받은 구역 {int((s['배분'] > 0).sum())}개")

    # 기사 반응 시나리오 (범위 양 끝)
    city_rows, zone_cols, sims = [], {}, {}
    for label, r in RESPONSE.items():
        d = simulate(a, zones, r)
        sims[label] = d
        per = d.groupby(T).agg(이동=("유입", "sum"), 전=("부족량 전", "sum"), 후=("부족량 후", "sum"))
        src = d[d["유출"] > 0]
        city_rows.append({
            "가정": f"{label} (반응률 {r})",
            "구간당 이동 기사(명)": per["이동"].mean(),
            "도시 전체 부족량 전(건/구간)": per["전"].mean(),
            "도시 전체 부족량 후(건/구간)": per["후"].mean(),
            "줄어든 비율(%)": (1 - per["후"].sum() / per["전"].sum()) * 100,
            "출발 구역 새 부족(건/구간)": (src["부족량 후"] - src["부족량 전"]).groupby(src[T]).sum().mean(),
            "도시 전체 공급 변화(대)": (d["바뀐 공급"] - d["공급 신호"]).groupby(d[T]).sum().abs().max(),
        })
        zone_cols[label] = d.groupby("구역")["부족량 후"].mean()
    out.append("## 기사 반응 범위 양 끝의 예상 효과 (테스트 기간 평균, 30분 구간당)\n\n" +
               md(pd.DataFrame(city_rows), ",.1f"))

    z = a.groupby("구역").agg(총_배분=("배분", "sum"), 전=("지표(부족량)", "mean")).reset_index()
    for label in RESPONSE:
        z[f"후 ({label})"] = z["구역"].map(zone_cols[label])
        z[f"순위 ({label})"] = z[f"후 ({label})"].rank(ascending=False, method="min").astype(int)
    z = z.merge(zones, on="구역").sort_values("총_배분", ascending=False)
    top = z.head(15)[["구역", "구역 이름", "총_배분", "전"] +
                     [f"후 ({l})" for l in RESPONSE] + [f"순위 ({l})" for l in RESPONSE]]
    out.append("## 배분 상위 15개 구역의 평균 부족량 변화 (건/구간)와 남은 부족량 순위\n\n" +
               md(top.rename(columns={"총_배분": "총 배분($)", "전": "부족량 전"}), ",.1f"))
    lo, hi = list(RESPONSE)
    top10_lo = set(z.nsmallest(10, f"순위 ({lo})")["구역"])
    top10_hi = set(z.nsmallest(10, f"순위 ({hi})")["구역"])
    out.append(f"남은 부족량 상위 10개 구역 중 두 가정에서 겹치는 구역: {len(top10_lo & top10_hi)}개. "
               "배분은 반응률과 상관없이 먼저 정해지므로 두 가정에서 같고, 달라지는 것은 효과와 남은 부족 순위다.")

    src = sims[hi][sims[hi]["유출"] > 0].groupby("구역")["유출"].sum().rename("총 유출(대)").reset_index()
    src = src.merge(zones, on="구역").sort_values("총 유출(대)", ascending=False).head(10)
    out.append(f"## 기사가 가장 많이 빠져나간 출발 구역 ({hi}, 테스트 기간 합계)\n\n" +
               md(src[["구역", "행정구", "구역 이름", "총 유출(대)"]], ",.0f"))

    with open(os.path.join(DOCS_DIR, "incentive_tables.md"), "w", encoding="utf-8") as f:
        f.write("# 인센티브 결정 표 (decide_incentive.py 자동 생성)\n\n" + "\n\n".join(out) + "\n")
    print("\n\n".join(out))
    print("\n[저장] docs/incentive_tables.md")


if __name__ == "__main__":
    main()

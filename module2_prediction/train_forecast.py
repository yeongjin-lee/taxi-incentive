"""모듈 2: 구역별 30분 구간별 승차 건수와 대기시간 예측

실행: python module2_prediction/train_forecast.py
입력:
  data/demand_table.csv  (모듈 1)
  data/wait_table.csv    (모듈 1)
  Open-Meteo 과거 날씨 (없으면 내려받아 data/weather_hourly.csv 로 저장)
출력:
  data/forecast_test.csv          테스트 기간 구역별 구간별 실제값과 예측값 (모듈 3 입력)
  data/forecast_valid.csv         검증 기간 승차 건수 실제값과 예측값 (모듈 3 입력)
  docs/forecast_tables.md         예측 리포트에 넣을 표 (자동 생성)
  docs/actual_vs_pred_*.png       실제 값 대 예측 값 비교 그래프
"""
import json
import os
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

DATA_DIR = "data"
DOCS_DIR = "docs"

# ---- 함께 정한 값 (결정 기록 참고) ----
TRAIN = ("2026-09-01", "2026-10-01")     # 시작 포함, 끝 미포함
VALID = ("2026-10-01", "2026-10-15")
TEST = ("2026-10-15", "2026-10-31 23:00")  # 마지막 1시간 제외 (11월 파일에 있는 운행이 빠짐)
HOLIDAYS = ["2026-09-07", "2026-10-12"]   # 노동절, 콜럼버스 데이
SLOTS_PER_DAY = 48                         # 30분 구간
WEEK = 7 * SLOTS_PER_DAY

# 날씨: 뉴욕시 중심 한 지점 (맨해튼 미드타운)
WEATHER_URL = ("https://archive-api.open-meteo.com/v1/archive"
               "?latitude=40.7549&longitude=-73.9840"
               "&start_date=2026-08-31&end_date=2026-10-31"
               "&hourly=precipitation,temperature_2m"
               "&timezone=America%2FNew_York")
ZONE_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"

T = "구간 시작 시각"


# ---------------------------------------------------------------- 데이터
def load_weather():
    path = os.path.join(DATA_DIR, "weather_hourly.csv")
    if not os.path.exists(path):
        print("[다운로드] Open-Meteo 과거 날씨")
        with urllib.request.urlopen(WEATHER_URL) as r:
            h = json.load(r)["hourly"]
        pd.DataFrame({"시각": pd.to_datetime(h["time"]),
                      "강수량(mm)": h["precipitation"],
                      "기온(C)": h["temperature_2m"]}).to_csv(path, index=False)
    return pd.read_csv(path, parse_dates=["시각"])


def load_zones():
    path = os.path.join(DATA_DIR, "taxi_zone_lookup.csv")
    if not os.path.exists(path):
        urllib.request.urlretrieve(ZONE_URL, path)
    z = pd.read_csv(path)
    return z.rename(columns={"LocationID": "구역", "Borough": "행정구", "Zone": "구역 이름"})[
        ["구역", "행정구", "구역 이름"]]


def build_features():
    demand = pd.read_csv(os.path.join(DATA_DIR, "demand_table.csv"), parse_dates=[T])
    wait = pd.read_csv(os.path.join(DATA_DIR, "wait_table.csv"), parse_dates=[T])
    df = demand.merge(wait, on=["구역", T]).sort_values(["구역", T]).reset_index(drop=True)

    g = df.groupby("구역")
    # 시차 변수: 예측할 구간보다 앞선 구간의 관측값만 쓴다 (shift >= 1)
    for name, k in [("30분 전", 1), ("1시간 전", 2), ("하루 전", SLOTS_PER_DAY), ("1주 전", WEEK)]:
        df[f"승차_{name}"] = g["승차 건수"].shift(k)
        df[f"대기_{name}"] = g["평균 대기시간(분)"].shift(k)
    # 이동 평균: shift(1) 뒤에 계산해서 예측할 구간 자체는 들어가지 않게 한다
    prev = g["승차 건수"].shift(1)
    df["승차_직전2시간평균"] = prev.groupby(df["구역"]).transform(lambda s: s.rolling(4, min_periods=1).mean())
    df["승차_직전하루평균"] = prev.groupby(df["구역"]).transform(lambda s: s.rolling(SLOTS_PER_DAY, min_periods=1).mean())

    # 달력 변수: 미리 알 수 있는 값
    df["시간대"] = df[T].dt.hour * 2 + df[T].dt.minute // 30
    df["요일"] = df[T].dt.dayofweek
    df["주말"] = (df["요일"] >= 5).astype(int)
    df["공휴일"] = df[T].dt.normalize().isin(pd.to_datetime(HOLIDAYS)).astype(int)

    # 날씨: 구간 시작 시각까지 끝난 1시간의 값 (예: 08:30 구간 -> 07:00~08:00 강수량)
    w = load_weather()
    df["_정시"] = df[T].dt.floor("h")
    df = df.merge(w.rename(columns={"시각": "_정시", "강수량(mm)": "직전1시간_강수량",
                                    "기온(C)": "직전정시_기온"}), on="_정시", how="left")
    return df.drop(columns="_정시")


FEATURES_DEMAND = ["구역", "시간대", "요일", "주말", "공휴일",
                   "승차_30분 전", "승차_1시간 전", "승차_하루 전", "승차_1주 전",
                   "승차_직전2시간평균", "승차_직전하루평균",
                   "직전1시간_강수량", "직전정시_기온"]
FEATURES_WAIT = FEATURES_DEMAND + ["대기_30분 전", "대기_1시간 전", "대기_하루 전", "대기_1주 전"]


def period(df, p):
    return df[(df[T] >= p[0]) & (df[T] < p[1])]


# ---------------------------------------------------------------- 모델
def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def fit(params, tr, va, feats, target, early_stop):
    m = xgb.XGBRegressor(tree_method="hist", random_state=0,
                         early_stopping_rounds=50 if early_stop else None, **params)
    m.fit(tr[feats], tr[target], eval_set=[(va[feats], va[target])], verbose=False)
    return m


def train_target(df, feats, target):
    """규제 전 모델과 규제 후 후보들을 검증 기간 오차로 비교해서 고른다. 테스트 기간은 쓰지 않는다."""
    data = df.dropna(subset=[target])
    tr, va = period(data, TRAIN), period(data, VALID)

    rows = []
    before = {"max_depth": 12, "n_estimators": 400, "learning_rate": 0.1, "min_child_weight": 1}
    m = fit(before, tr, va, feats, target, early_stop=False)
    p = m.predict(va[feats])
    rows.append({"전략": "규제 전: 깊이 12, 조기 종료 없음, 트리 400개",
                 "검증 MAE": mae(va[target], p), "검증 RMSE": rmse(va[target], p),
                 "트리 수": "400", "_m": m})

    for depth in [4, 6, 8]:
        params = {"max_depth": depth, "n_estimators": 2000, "learning_rate": 0.1,
                  "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.8}
        m = fit(params, tr, va, feats, target, early_stop=True)
        p = m.predict(va[feats])
        rows.append({"전략": f"규제 후: 깊이 {depth}, 조기 종료(검증 50회), 최소 잎 가중치 5, 표본 80%",
                     "검증 MAE": mae(va[target], p), "검증 RMSE": rmse(va[target], p),
                     "트리 수": str(m.best_iteration + 1), "_m": m})

    table = pd.DataFrame(rows)
    best = table.iloc[1:]["검증 RMSE"].idxmin()   # 규제 후 후보 중 검증 RMSE가 가장 낮은 것
    table["선택"] = ""
    table.loc[best, "선택"] = "선택"
    return table.loc[best, "_m"], table.drop(columns="_m")


# ---------------------------------------------------------------- 리포트
def md(df, floatfmt=".2f"):
    """표를 마크다운으로 바꾼다 (추가 라이브러리 없이)."""
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else format(v, floatfmt)
        return str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def main():
    os.makedirs(DOCS_DIR, exist_ok=True)
    df = build_features()
    zones = load_zones()
    out = []

    # 기간 표
    out.append("## 기간 표\n\n" + md(pd.DataFrame([
        {"기간": "학습", "시작": TRAIN[0], "끝(미포함)": TRAIN[1], "행 수": len(period(df, TRAIN))},
        {"기간": "검증", "시작": VALID[0], "끝(미포함)": VALID[1], "행 수": len(period(df, VALID))},
        {"기간": "테스트", "시작": TEST[0], "끝(미포함)": TEST[1], "행 수": len(period(df, TEST))},
    ])))

    results = {}
    for target, feats, baseline, unit in [
        ("승차 건수", FEATURES_DEMAND, "승차_1주 전", "건/30분"),
        ("평균 대기시간(분)", FEATURES_WAIT, "대기_1주 전", "분"),
    ]:
        print(f"[학습] {target}")
        model, reg_table = train_target(df, feats, target)
        te = period(df.dropna(subset=[target]), TEST).copy()
        te["예측"] = np.clip(model.predict(te[feats]), 0, None)
        base = te.dropna(subset=[baseline])   # 1주 전 값이 있는 행만 (두 모델을 같은 행에서 비교)
        err = pd.DataFrame([
            {"모델": "1주 전 같은 시각 (베이스라인, seasonal naive)",
             "MAE": mae(base[target], base[baseline]), "RMSE": rmse(base[target], base[baseline])},
            {"모델": "XGBoost (예측 모델)",
             "MAE": mae(base[target], base["예측"]), "RMSE": rmse(base[target], base["예측"])},
        ])
        out.append(f"## 예측 대상: {target} (단위: {unit})\n\n"
                   f"테스트 기간 {TEST[0]} ~ {TEST[1]}, 구역 {te['구역'].nunique()}개, 구간 30분, "
                   f"평가 행 {len(base):,}개\n\n" + md(err) +
                   f"\n\n### 규제 전략 적용 전후 검증 오차 ({target})\n\n" + md(reg_table))
        imp = pd.Series(model.feature_importances_, index=feats).sort_values(ascending=False)
        out.append(f"### 변수 중요도 상위 5개 ({target})\n\n" +
                   md(imp.head(5).rename("중요도").reset_index().rename(columns={"index": "변수"}), ".3f"))
        results[target] = te[["구역", T, target, "예측"]].rename(columns={"예측": f"예측 {target}"})
        if target == "승차 건수":
            demand_te = te
            # 모듈 3이 오차 큰 구역 처리 방식을 검증 기간에서 고를 수 있게 검증 기간 예측도 저장
            va = period(df.dropna(subset=[target]), VALID).copy()
            va["예측 승차 건수"] = np.clip(model.predict(va[feats]), 0, None)
            va[["구역", T, "승차 건수", "예측 승차 건수"]].to_csv(
                os.path.join(DATA_DIR, "forecast_valid.csv"), index=False)

    # 시간대별, 구역별 오차 (승차 건수 기준)
    d = demand_te.copy()
    d["절대오차"] = (d["승차 건수"] - d["예측"]).abs()
    d["제곱오차"] = (d["승차 건수"] - d["예측"]) ** 2
    by_hour = d.groupby(d[T].dt.hour).agg(평균_실제=("승차 건수", "mean"),
                                          MAE=("절대오차", "mean"), RMSE=("제곱오차", "mean"))
    by_hour["RMSE"] = np.sqrt(by_hour["RMSE"])
    by_hour = by_hour.reset_index().rename(columns={T: "시(0~23)", "평균_실제": "평균 실제 건수"})
    out.append("## 시간대별 오차 (승차 건수)\n\n" + md(by_hour))

    by_zone = d.groupby("구역").agg(평균_실제=("승차 건수", "mean"),
                                   MAE=("절대오차", "mean"), RMSE=("제곱오차", "mean"))
    by_zone["RMSE"] = np.sqrt(by_zone["RMSE"])
    by_zone["상대오차(MAE/평균)"] = by_zone["MAE"] / by_zone["평균_실제"].replace(0, np.nan)
    by_zone = by_zone.reset_index().merge(zones, on="구역", how="left")
    by_zone = by_zone[["구역", "행정구", "구역 이름", "평균_실제", "MAE", "RMSE", "상대오차(MAE/평균)"]]
    by_zone = by_zone.rename(columns={"평균_실제": "평균 실제 건수"})
    out.append("## 구역별 오차 (승차 건수, MAE 큰 순 상위 15개)\n\n" +
               md(by_zone.sort_values("MAE", ascending=False).head(15)))
    out.append("## 구역별 오차 (승차 건수, 상대오차 큰 순 상위 15개, 평균 5건 이상)\n\n" +
               md(by_zone[by_zone["평균 실제 건수"] >= 5]
                  .sort_values("상대오차(MAE/평균)", ascending=False).head(15)))
    by_zone.to_csv(os.path.join(DATA_DIR, "forecast_error_by_zone.csv"), index=False)

    # 그래프 (Colab 한글 폰트 문제를 피하려고 영어 라벨)
    city = d.groupby(T)[["승차 건수", "예측"]].sum()
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(city.index, city["승차 건수"], label="actual", lw=1)
    ax.plot(city.index, city["예측"], label="XGBoost", lw=1)
    ax.set_title("Citywide pickups per 30 min (test period)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(DOCS_DIR, "actual_vs_pred_citywide.png"), dpi=120)

    top = by_zone.sort_values("MAE", ascending=False).iloc[0]
    z = d[d["구역"] == top["구역"]].set_index(T)
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(z.index, z["승차 건수"], label="actual", lw=1)
    ax.plot(z.index, z["예측"], label="XGBoost", lw=1)
    ax.plot(z.index, z["승차_1주 전"], label="baseline (1 week ago)", lw=1, alpha=0.6)
    ax.set_title(f"Zone {int(top['구역'])} ({top['구역 이름']}) pickups per 30 min (test period, largest MAE)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(DOCS_DIR, "actual_vs_pred_top_zone.png"), dpi=120)

    # 모듈 3 입력
    fc = results["승차 건수"].merge(results["평균 대기시간(분)"], on=["구역", T], how="left")
    fc.to_csv(os.path.join(DATA_DIR, "forecast_test.csv"), index=False)

    with open(os.path.join(DOCS_DIR, "forecast_tables.md"), "w", encoding="utf-8") as f:
        f.write("# 예측 결과 표 (train_forecast.py 자동 생성)\n\n" + "\n\n".join(out) + "\n")
    print("\n\n".join(out))
    print(f"\n[저장] data/forecast_test.csv {len(fc):,}행, docs/forecast_tables.md, docs/*.png")


if __name__ == "__main__":
    main()

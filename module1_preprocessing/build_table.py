"""모듈 1: 뉴욕 TLC HVFHV 운행 기록 -> 구역별 30분 구간별 승차 건수 표

실행: python module1_preprocessing/build_table.py
입력: raw/fhvhv_tripdata_YYYY-MM.parquet (없으면 내려받음, 저장소에는 올리지 않음)
출력:
  data/demand_table.csv    구역, 구간 시작 시각, 승차 건수   (산출물 1)
  data/wait_table.csv      구역, 구간 시작 시각, 평균 대기시간(분), 대기시간 표본 수
  data/dropoff_table.csv   구역, 구간 시작 시각, 하차 건수   (모듈 3 공급 신호용)
  data/preprocess_log.csv  결함별 처리 행 수                  (데이터 카드용)
"""
import os
import urllib.request

import pandas as pd

# ---- 함께 정한 값 (결정 기록 참고) ----
MONTHS = ["2026-09", "2026-10"]          # 결정 2: 2개월
START = pd.Timestamp("2026-09-01")
END = pd.Timestamp("2026-11-01")         # 이 시각 전까지
BIN = "30min"                            # 결정 6: 30분 구간
MAX_WAIT_MIN = 60                        # 결정 5: 대기 60분 초과는 대기 평균에서 제외
UNKNOWN_ZONES = [264, 265]               # 결정 5: 구역 미상, 뉴욕 밖

URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_{}.parquet"
COLS = ["request_datetime", "pickup_datetime", "dropoff_datetime",
        "PULocationID", "DOLocationID"]
RAW_DIR = "raw"
DATA_DIR = "data"
KEYS = ["구역", "구간 시작 시각"]


def download(month):
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, f"fhvhv_tripdata_{month}.parquet")
    if not os.path.exists(path):
        print(f"[다운로드] {month}")
        urllib.request.urlretrieve(URL.format(month), path)
    return path


def process_month(path, month):
    """한 달치를 읽어 결함을 처리하고 구역 x 구간으로 센다. 원본은 함수가 끝나면 버린다."""
    d = pd.read_parquet(path, columns=COLS)
    log = {"월": month, "전체 행": len(d)}

    wait = (d["pickup_datetime"] - d["request_datetime"]).dt.total_seconds() / 60
    neg = wait < 0
    bad = d["dropoff_datetime"] <= d["pickup_datetime"]

    # 결정 3, 5: 기준 시각은 호출 시각. 호출이 승차보다 늦게 기록된 행만 승차 시각을 쓴다.
    base_time = d["request_datetime"].where(~neg, d["pickup_datetime"])

    out = (base_time < START) | (base_time >= END)
    unk = d["PULocationID"].isin(UNKNOWN_ZONES)

    log["기간 밖 호출 (제외)"] = int((out & ~bad).sum())
    log["승차 구역 미상 264, 265 (제외)"] = int((unk & ~out & ~bad).sum())
    log["하차가 승차보다 같거나 빠름 (제외)"] = int(bad.sum())

    keep = ~out & ~unk & ~bad
    log["호출이 승차보다 늦음 (포함, 승차 시각으로 구간 배정)"] = int((neg & keep).sum())
    log["대기 60분 초과 (포함, 대기 평균에서 제외)"] = int(((wait > MAX_WAIT_MIN) & keep).sum())
    log["남은 행"] = int(keep.sum())

    # 승차 건수 (수요)
    zone = d.loc[keep, "PULocationID"].rename("구역")
    slot = base_time[keep].dt.floor(BIN).rename("구간 시작 시각")
    demand = zone.groupby([zone, slot]).size()

    # 대기시간 합계와 표본 수 (평균은 두 달을 합친 뒤 계산)
    ok = keep & (wait >= 0) & (wait <= MAX_WAIT_MIN)
    w = wait[ok]
    wait_agg = w.groupby([zone[ok[keep]], slot[ok[keep]]]).agg(["sum", "count"])

    # 하차 건수 (공급 신호 재료): 하차 구역, 하차 시각 기준
    do_ok = (~bad & ~d["DOLocationID"].isin(UNKNOWN_ZONES)
             & (d["dropoff_datetime"] >= START) & (d["dropoff_datetime"] < END))
    do_zone = d.loc[do_ok, "DOLocationID"].rename("구역")
    do_slot = d.loc[do_ok, "dropoff_datetime"].dt.floor(BIN).rename("구간 시작 시각")
    dropoff = do_zone.groupby([do_zone, do_slot]).size()

    return log, demand, wait_agg, dropoff


def combine(parts):
    """여러 달의 집계를 합친다. 월 경계에 걸친 구간은 두 파일에 나뉘어 있을 수 있어 더한다."""
    return pd.concat(parts).groupby(level=[0, 1]).sum()


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    logs, demands, waits, dropoffs = [], [], [], []
    for m in MONTHS:
        log, demand, wait_agg, dropoff = process_month(download(m), m)
        logs.append(log)
        demands.append(demand)
        waits.append(wait_agg)
        dropoffs.append(dropoff)
        print(f"[처리] {m}: {log['전체 행']:,}행 -> {log['남은 행']:,}행")

    demand = combine(demands)
    wait_agg = combine(waits)
    dropoff = combine(dropoffs)

    # 0건인 칸도 채운 전체 격자 (구역 x 30분 구간)
    zones = sorted(demand.index.get_level_values(0).unique())
    slots = pd.date_range(START, END, freq=BIN, inclusive="left")
    grid = pd.MultiIndex.from_product([zones, slots], names=KEYS)

    demand_table = demand.reindex(grid, fill_value=0).rename("승차 건수").reset_index()

    wait_agg = wait_agg.reindex(grid)
    wait_table = pd.DataFrame({
        "평균 대기시간(분)": (wait_agg["sum"] / wait_agg["count"]).round(2),
        "대기시간 표본 수": wait_agg["count"].fillna(0).astype(int),
    }).reset_index()

    dropoff_table = dropoff.reindex(grid, fill_value=0).rename("하차 건수").reset_index()

    # 검증: 집계 전후 행 수 대조 (남은 운행 수 == 승차 건수 합계)
    kept = sum(l["남은 행"] for l in logs)
    total = int(demand_table["승차 건수"].sum())
    print(f"[검증] 남은 운행 {kept:,}건 / 승차 건수 합계 {total:,}건 -> {'일치' if kept == total else '불일치'}")
    if kept != total:
        raise SystemExit("집계 전후 행 수가 다릅니다.")

    demand_table.to_csv(os.path.join(DATA_DIR, "demand_table.csv"), index=False)
    wait_table.to_csv(os.path.join(DATA_DIR, "wait_table.csv"), index=False)
    dropoff_table.to_csv(os.path.join(DATA_DIR, "dropoff_table.csv"), index=False)
    log_df = pd.DataFrame(logs).set_index("월").T
    log_df.to_csv(os.path.join(DATA_DIR, "preprocess_log.csv"))

    print(f"[저장] demand_table.csv: {len(demand_table):,}행 "
          f"(구역 {len(zones)}개 x 구간 {len(slots):,}개)")
    print("[결함 처리 기록]")
    print(log_df.to_string())


if __name__ == "__main__":
    main()

"""
합성(가짜) 샘플 데이터 생성기

실제 Kaggle Home Credit 데이터를 받기 전에도 노트북이 끝까지 돌아가도록,
application_train.csv / bureau.csv / previous_application.csv 와 '같은 컬럼 이름'을 가진 작은 가짜 데이터를 만든다.

주의: 숫자 분포와 변수 간 관계는 그럴듯하게 흉내만 낸 것이라
      여기서 나온 AUC, 그래프, 해석은 포트폴리오에 쓰면 안 된다.

사용법:
    python src/make_sample_data.py            # data/sample/ 에 5,000명 생성
    python src/make_sample_data.py --n 20000
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make_application(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """application_train.csv 의 주요 컬럼만 흉내 낸 테이블"""
    age_years = rng.uniform(21, 69, n)
    income = np.round(rng.lognormal(mean=11.9, sigma=0.5, size=n), -3)
    credit = np.round(income * rng.uniform(0.8, 5.0, n), -3)
    annuity = np.round(credit / rng.uniform(10, 40, n), 1)
    goods = np.round(credit * rng.uniform(0.75, 1.0, n), -3)

    employed_years = np.minimum(rng.exponential(6, n), age_years - 18)
    days_employed = -(employed_years * 365).astype(int)
    # 실제 데이터처럼 '연금 수령자'는 365243 이라는 이상값을 가진다
    pensioner = rng.random(n) < 0.15
    days_employed[pensioner] = 365243

    ext1 = np.clip(rng.normal(0.5, 0.2, n), 0, 1)
    ext2 = np.clip(rng.normal(0.52, 0.19, n), 0, 1)
    ext3 = np.clip(rng.normal(0.51, 0.19, n), 0, 1)

    df = pd.DataFrame({
        "SK_ID_CURR": np.arange(100002, 100002 + n),
        "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n, p=[0.9, 0.1]),
        "CODE_GENDER": rng.choice(["F", "M"], n, p=[0.66, 0.34]),
        "FLAG_OWN_CAR": rng.choice(["N", "Y"], n, p=[0.66, 0.34]),
        "FLAG_OWN_REALTY": rng.choice(["Y", "N"], n, p=[0.69, 0.31]),
        "CNT_CHILDREN": rng.choice([0, 1, 2, 3], n, p=[0.7, 0.2, 0.08, 0.02]),
        "AMT_INCOME_TOTAL": income,
        "AMT_CREDIT": credit,
        "AMT_ANNUITY": annuity,
        "AMT_GOODS_PRICE": goods,
        "NAME_INCOME_TYPE": np.where(pensioner, "Pensioner",
                                     rng.choice(["Working", "Commercial associate", "State servant"], n,
                                                p=[0.6, 0.27, 0.13])),
        "NAME_EDUCATION_TYPE": rng.choice(
            ["Secondary / secondary special", "Higher education", "Incomplete higher", "Lower secondary"],
            n, p=[0.71, 0.24, 0.035, 0.015]),
        "NAME_FAMILY_STATUS": rng.choice(["Married", "Single / not married", "Civil marriage", "Separated", "Widow"],
                                         n, p=[0.64, 0.15, 0.1, 0.06, 0.05]),
        "NAME_HOUSING_TYPE": rng.choice(["House / apartment", "With parents", "Municipal apartment", "Rented apartment"],
                                        n, p=[0.89, 0.05, 0.04, 0.02]),
        "DAYS_BIRTH": -(age_years * 365).astype(int),
        "DAYS_EMPLOYED": days_employed,
        "OCCUPATION_TYPE": rng.choice(["Laborers", "Sales staff", "Core staff", "Managers", "Drivers", None],
                                      n, p=[0.18, 0.1, 0.09, 0.07, 0.06, 0.5]),
        "REGION_RATING_CLIENT": rng.choice([1, 2, 3], n, p=[0.1, 0.74, 0.16]),
        "EXT_SOURCE_1": ext1,
        "EXT_SOURCE_2": ext2,
        "EXT_SOURCE_3": ext3,
    })

    # 실제 데이터처럼 결측치를 넣는다 (EXT_SOURCE_1 은 실제로도 절반 이상 비어 있음)
    df.loc[rng.random(n) < 0.56, "EXT_SOURCE_1"] = np.nan
    df.loc[rng.random(n) < 0.20, "EXT_SOURCE_3"] = np.nan
    df.loc[rng.random(n) < 0.01, "AMT_ANNUITY"] = np.nan

    # TARGET(1 = 연체/부도) : 외부 신용점수가 낮을수록, 젊을수록, 상환 부담이 클수록 위험하게 만든다
    # (성별은 TARGET 에 영향을 주지 않게 했다. 모델에서도 CODE_GENDER 는 뺀다)
    logit = (
        -2.9
        - 3.0 * (ext2 - 0.5)
        - 2.5 * (ext3 - 0.5)
        - 1.5 * (ext1 - 0.5)
        - 0.02 * (age_years - 40)
        + 1.5 * (annuity / income - 0.15)
        + 0.25 * (df["REGION_RATING_CLIENT"] - 2)
        + rng.normal(0, 0.5, n)
    )
    prob = 1 / (1 + np.exp(-logit))
    df.insert(1, "TARGET", (rng.random(n) < prob).astype(int))
    return df


def make_bureau(app: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """bureau.csv 흉내: 신용평가사에 기록된 '다른 금융사 대출' 이력 (고객 1명당 0~N건)"""
    rows = []
    bureau_id = 5000000
    for sk_id, target in zip(app["SK_ID_CURR"], app["TARGET"]):
        # 실제 데이터처럼 약 14% 는 CB 기록이 아예 없게 한다 (씬파일러). 부도 고객이 조금 더 많이 해당되게 만든다
        if rng.random() < 0.12 + 0.08 * target:
            continue
        n_loans = rng.poisson(4 + 2 * target)
        for _ in range(n_loans):
            active = rng.random() < 0.37
            amt = float(np.round(rng.lognormal(12, 1), -2))
            overdue = int(rng.random() < (0.02 + 0.08 * target)) * int(rng.integers(1, 90))
            rows.append({
                "SK_ID_CURR": sk_id,
                "SK_ID_BUREAU": bureau_id,
                "CREDIT_ACTIVE": "Active" if active else "Closed",
                "DAYS_CREDIT": -int(rng.integers(1, 2900)),
                "CREDIT_DAY_OVERDUE": overdue,
                "AMT_CREDIT_SUM": amt,
                "AMT_CREDIT_SUM_DEBT": float(np.round(amt * rng.uniform(0.1, 0.9), -2)) if active else 0.0,
                "CREDIT_TYPE": rng.choice(["Consumer credit", "Credit card", "Car loan", "Mortgage"],
                                          p=[0.73, 0.23, 0.02, 0.02]),
            })
            bureau_id += 1
    return pd.DataFrame(rows)


def make_previous_application(app: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """previous_application.csv 흉내: 이 고객이 과거 Home Credit 에 낸 대출 신청 (거절·취소 포함)"""
    rows = []
    prev_id = 2000000
    for sk_id in app["SK_ID_CURR"]:
        for _ in range(rng.poisson(3)):
            amt = float(np.round(rng.lognormal(11.5, 1), -2))
            rows.append({
                "SK_ID_PREV": prev_id,
                "SK_ID_CURR": sk_id,
                "NAME_CONTRACT_TYPE": rng.choice(["Consumer loans", "Cash loans", "Revolving loans"], p=[0.44, 0.45, 0.11]),
                "NAME_CONTRACT_STATUS": rng.choice(["Approved", "Canceled", "Refused", "Unused offer"],
                                                   p=[0.62, 0.19, 0.17, 0.02]),
                "AMT_APPLICATION": amt,
                "AMT_CREDIT": float(np.round(amt * rng.uniform(0.9, 1.2), -2)),
                "DAYS_DECISION": -int(rng.integers(1, 2922)),
            })
            prev_id += 1
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5000, help="만들 신청자 수")
    parser.add_argument("--out", type=str, default=str(Path(__file__).resolve().parents[1] / "data" / "sample"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    app = make_application(args.n, rng)
    bureau = make_bureau(app, rng)
    prev = make_previous_application(app, rng)
    app.to_csv(out / "application_train.csv", index=False)
    bureau.to_csv(out / "bureau.csv", index=False)
    prev.to_csv(out / "previous_application.csv", index=False)
    print(f"저장 완료: {out}  (신청자 {len(app):,}명, 부도율 {app['TARGET'].mean():.1%}, "
          f"bureau {len(bureau):,}건, previous_application {len(prev):,}건)")


if __name__ == "__main__":
    main()

"""
승인 컷오프 설계 함수 모음 (노트북 04)

대출 1건의 1년 손익 (EAD = 대출액, 1년 만기로 단순화)
    이자수익      = (1 − PD) × 금리 × EAD        ← 부도난 고객은 이자를 못 낸다고 보수적으로 가정
    조달·운영비용 = (조달금리 + 운영비율) × EAD   ← 부도 여부와 상관없이 든다
    기대손실 EL   = PD × LGD × EAD
    기대이익      = 이자수익 − 조달·운영비용 − EL

기대이익이 0 이 되는 PD (손익분기 PD) 보다 낮은 고객만 승인하는 것이 '이익 최적 컷오프'다.
    손익분기 PD = (금리 − 조달금리 − 운영비율) / (금리 + LGD)

국내 수준으로 옮기기 (prior shift)
    Home Credit 부도율(약 8%)을 국내 연체율(은행 0.91%, 카드 1.54%) 수준으로 바꾼다.
    - PD: 승산(odds = p / (1 − p))에 같은 배수 k 를 곱한다. 순위(Gini)는 그대로, 수준만 바뀐다.
    - 실제 결과로 손익을 셀 때: 부도 고객 1명을 '목표 부도율 / 원래 부도율' 명으로 센다 (가중치).
    주의: 연체율은 '이미 승인된 대출 잔액 중 1개월 이상 연체 비율'이지, 신청자의 12개월 부도확률(PD)이 아니다.
          신청자 PD 는 이보다 높을 가능성이 커서, 노트북에서 PD 배수(1·2·3배) 민감도를 함께 본다.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Economics:
    """상품 하나의 손익 가정"""
    name: str
    target_rate: float | None   # 맞출 부도율 수준. None 이면 Home Credit 원본 그대로
    rate: float                 # 대출 금리 (연)
    funding: float              # 조달 금리 (연)
    opex: float                 # 운영·모집 비용 (대출액 대비, 연)
    lgd: float                  # 부도 시 손실률

    @property
    def cost(self) -> float:
        return self.funding + self.opex

    @property
    def breakeven_pd(self) -> float:
        return (self.rate - self.cost) / (self.rate + self.lgd)


# 2026년 하반기 보도·통계 기준으로 잡은 가정. 숫자를 바꿔 가며 민감도를 볼 수 있다.
BANK = Economics("은행 신용대출", target_rate=0.0091, rate=0.065, funding=0.030, opex=0.010, lgd=0.45)
CARD = Economics("카드론", target_rate=0.0154, rate=0.135, funding=0.035, opex=0.030, lgd=0.70)


def with_target(econ: Economics, target_rate: float | None, name: str | None = None) -> Economics:
    """같은 손익 가정에 부도율 수준만 바꾼 시나리오"""
    return Economics(name or econ.name, target_rate, econ.rate, econ.funding, econ.opex, econ.lgd)


# ---------------------------------------------------------------- 국내 수준으로 옮기기
def odds_factor(base_rate: float, target_rate: float | None) -> float:
    if target_rate is None:
        return 1.0
    return (target_rate / (1 - target_rate)) / (base_rate / (1 - base_rate))


def shift_pd(p, base_rate: float, target_rate: float | None) -> np.ndarray:
    """PD 의 승산에 k 배를 곱해 평균 수준을 target_rate 로 옮긴다 (줄 세우기 순서는 그대로)"""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    k = odds_factor(base_rate, target_rate)
    return k * p / (k * p + (1 - p))


def label_weights(y, base_rate: float, target_rate: float | None) -> np.ndarray:
    """부도 고객은 target/base 명, 정상 고객은 (1−target)/(1−base) 명으로 센다 → 가중 부도율 = target"""
    y = np.asarray(y)
    if target_rate is None:
        return np.ones(len(y))
    return np.where(y == 1, target_rate / base_rate, (1 - target_rate) / (1 - base_rate))


# ---------------------------------------------------------------- 손익 계산
def loan_profit(p, ead, econ: Economics) -> pd.DataFrame:
    """고객별 기대 손익 구성요소 (PD 기준)"""
    p, ead = np.asarray(p, float), np.asarray(ead, float)
    interest = (1 - p) * econ.rate * ead
    cost = econ.cost * ead
    el = p * econ.lgd * ead
    return pd.DataFrame({"이자수익": interest, "조달·운영비용": cost, "기대손실(EL)": el,
                         "기대이익": interest - cost - el})


def realized_profit(y, ead, econ: Economics) -> np.ndarray:
    """실제 부도 여부(TARGET)로 계산한 손익. 정상: 이자 − 비용, 부도: −비용 − LGD×EAD"""
    y, ead = np.asarray(y), np.asarray(ead, float)
    return np.where(y == 1, -(econ.cost + econ.lgd) * ead, (econ.rate - econ.cost) * ead)


def weighted_quantile(values, weights, q: float) -> float:
    """가중치를 반영한 분위수: 가중 비중 q 만큼이 이 값 이하"""
    v, w = np.asarray(values, float), np.asarray(weights, float)
    order = np.argsort(v)
    cw = np.cumsum(w[order]) / w.sum()
    return float(v[order][min(np.searchsorted(cw, q), len(v) - 1)])


def evaluate_policy(approve, y, p, ead, thin, w, econ: Economics) -> dict:
    """승인 정책 하나의 결과 (가중치 w 로 국내 부도율 수준 반영)"""
    a, y, thin = np.asarray(approve, bool), np.asarray(y), np.asarray(thin, bool)
    ead, w = np.asarray(ead, float), np.asarray(w, float)
    total_ead = (w * ead).sum()
    real = realized_profit(y, ead, econ) * w
    exp_ = loan_profit(p, ead, econ)["기대이익"].values * w
    wa = w * a
    return {
        "승인율": wa.sum() / w.sum(),
        "씬파일러 승인율": wa[thin].sum() / w[thin].sum(),
        "나머지 승인율": wa[~thin].sum() / w[~thin].sum(),
        "승인자 부도율": (wa * y).sum() / wa.sum() if wa.sum() > 0 else np.nan,
        "기대이익률": exp_[a].sum() / total_ead,       # PD 로 계산 (모델이 믿는 이익)
        "실현이익률": real[a].sum() / total_ead,       # 실제 부도 여부로 계산 (검증용)
        "승인 씬파일러 수(가중)": wa[thin].sum(),
    }


# ---------------------------------------------------------------- 포용 목표 아래 컷오프
def policy_thresholds(p_train, thin_train, w_train, econ: Economics, min_thin_rate: float | None) -> dict:
    """
    학습 데이터(OOF)에서 컷오프를 정한다. 반환값은 PD 기준선 (이 값 이하면 승인).
    - 이익 최적: 모든 고객 손익분기 PD
    - 단일 컷: 씬파일러 승인율이 목표에 닿을 때까지 모든 고객의 컷을 같이 올림
    - 씬파일러 별도 컷: 나머지는 손익분기 PD 그대로, 씬파일러만 목표 승인율에 맞춤
    """
    be = econ.breakeven_pd
    if min_thin_rate is None:
        return {"rest": be, "thin": be}
    t = np.asarray(thin_train, bool)
    q = weighted_quantile(np.asarray(p_train)[t], np.asarray(w_train)[t], min_thin_rate)
    return {"rest": be, "thin": max(be, q)}


def apply_thresholds(p, thin, th: dict, single: bool = False) -> np.ndarray:
    p, thin = np.asarray(p), np.asarray(thin, bool)
    if single:
        return p <= th["thin"]
    return np.where(thin, p <= th["thin"], p <= th["rest"])


def inclusion_cost(train: dict, test: dict, econ: Economics, targets) -> pd.DataFrame:
    """
    train / test = {"y", "p"(국내 수준으로 옮긴 PD), "ead", "thin", "w"} 묶음.
    씬파일러 승인율 목표 X 마다 컷을 학습 데이터에서 정하고, 테스트셋 결과를 돌려준다.
    포용 비용 = 이익 최적 정책 대비 줄어든 실현이익 (테스트셋).
    """
    def run(th, single):
        return evaluate_policy(apply_thresholds(test["p"], test["thin"], th, single),
                               test["y"], test["p"], test["ead"], test["thin"], test["w"], econ)

    base_th = policy_thresholds(train["p"], train["thin"], train["w"], econ, None)
    base = run(base_th, False)
    rows = [{"목표 씬파일러 승인율": np.nan, "정책": "이익 최적(제약 없음)", **base, "포용 비용(이익 대비)": 0.0,
             "추가 승인 1명당 비용(평균 대출액 대비)": 0.0}]
    mean_ead = np.average(test["ead"], weights=test["w"])
    for x in targets:
        th = policy_thresholds(train["p"], train["thin"], train["w"], econ, x)
        for single, label in [(True, "단일 컷 낮춤"), (False, "씬파일러 별도 컷")]:
            r = run(th, single)
            loss = base["실현이익률"] - r["실현이익률"]
            extra = r["승인 씬파일러 수(가중)"] - base["승인 씬파일러 수(가중)"]
            total_ead = (test["w"] * test["ead"]).sum()
            rows.append({"목표 씬파일러 승인율": x, "정책": label, **r,
                         "포용 비용(이익 대비)": loss / base["실현이익률"] if base["실현이익률"] > 0 else np.nan,
                         "추가 승인 1명당 비용(평균 대출액 대비)":
                             loss * total_ead / extra / mean_ead if extra > 0 else 0.0})
    return pd.DataFrame(rows)


def approval_curve(y, p, ead, thin, w, econ: Economics, rates=np.linspace(0.5, 1.0, 51)) -> pd.DataFrame:
    """승인율(위험 낮은 순으로 승인)별 실현이익률 → 이익이 가장 큰 승인율 확인"""
    rows = []
    for r in rates:
        cut = weighted_quantile(p, w, r) if r < 1 else np.inf
        rows.append({"승인율 목표": r, **evaluate_policy(np.asarray(p) <= cut, y, p, ead, thin, w, econ)})
    return pd.DataFrame(rows)

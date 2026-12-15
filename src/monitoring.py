"""
공정성 점검과 운영 모니터링 (노트북 05)

공정성 (승인 결과가 집단별로 크게 다르지 않은가)
    - 승인율, 승인자 부도율, 예측/실제 부도율(캘리브레이션)을 집단별로 본다.
    - AIR (adverse impact ratio) = 집단 승인율 / 가장 높은 집단 승인율. 미국 실무의 '4/5 규칙'은 0.8 미만을 경고로 본다.
      국내 법 기준은 아니고 참고용 경보선이다.
    - 정상 고객 승인율 = 실제로 갚은 고객 중 승인된 비율 (equal opportunity). 위험이 같으면 집단과 상관없이 비슷해야 한다.
    - 성별(CODE_GENDER)은 모델 입력에 없다. 결과가 성별로 다르게 나오지 않는지 '점검용'으로만 쓴다.

모니터링 (모델이 계속 맞는가)
    - PSI (population stability index): 개발 당시 분포 대비 지금 분포가 얼마나 바뀌었나.
      Σ (지금 비중 − 개발 비중) × ln(지금 비중 / 개발 비중). 0.1 미만 안정, 0.1~0.25 주의, 0.25 이상 경고 (업계 관행).
    - 캘리브레이션: 예측 부도율 / 실제 부도율. 실제 부도는 12개월이 지나야 확정되므로 늦게 잡힌다.
"""
import numpy as np
import pandas as pd


# ---------------------------------------------------------------- 공정성
def age_band(age_years) -> pd.Series:
    return pd.cut(pd.Series(age_years), [0, 30, 40, 50, 60, 200], right=False,
                  labels=["30세 미만", "30대", "40대", "50대", "60세 이상"])


def segment_fairness(group, approve, y, p) -> pd.DataFrame:
    """집단별 승인·부도·캘리브레이션 표"""
    g = pd.Series(group).reset_index(drop=True)      # 범주형(연령대)이면 순서를 그대로 유지
    d = pd.DataFrame({"g": g, "a": np.asarray(approve, bool),
                      "y": np.asarray(y), "p": np.asarray(p, float)})
    d = d[d["g"].notna()]
    rows = []
    for g, s in d.groupby("g", observed=True, sort=True):
        good = s["y"] == 0
        rows.append({"집단": g, "인원": len(s), "비중": len(s) / len(d), "실제 부도율": s["y"].mean(),
                     "예측/실제": s["p"].mean() / s["y"].mean() if s["y"].mean() > 0 else np.nan,
                     "승인율": s["a"].mean(), "정상 고객 승인율": s.loc[good, "a"].mean(),
                     "승인자 부도율": s.loc[s["a"], "y"].mean() if s["a"].any() else np.nan})
    t = pd.DataFrame(rows)
    t["AIR (최고 집단 대비 승인율)"] = t["승인율"] / t["승인율"].max()
    t["경보 (AIR<0.8)"] = t["AIR (최고 집단 대비 승인율)"] < 0.8
    return t


# ---------------------------------------------------------------- 안정성
def psi(expected, actual, bins: int = 10) -> float:
    """숫자 변수 PSI. 구간은 개발(expected) 분포의 10분위. 결측은 따로 한 구간"""
    e, a = pd.Series(expected, dtype=float), pd.Series(actual, dtype=float)
    edges = np.unique(np.nanquantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:          # 값 종류가 거의 없는 변수 → 범주로 처리
        return psi_categorical(e.astype(str), a.astype(str))
    edges[0], edges[-1] = -np.inf, np.inf
    eb = pd.cut(e, edges).astype(str).where(e.notna(), "결측")
    ab = pd.cut(a, edges).astype(str).where(a.notna(), "결측")
    return psi_categorical(eb, ab)


def psi_categorical(expected, actual, eps: float = 1e-4) -> float:
    e = pd.Series(expected).astype(str).value_counts(normalize=True)
    a = pd.Series(actual).astype(str).value_counts(normalize=True)
    idx = e.index.union(a.index)
    e, a = e.reindex(idx, fill_value=0) + eps, a.reindex(idx, fill_value=0) + eps
    return float(((a - e) * np.log(a / e)).sum())


def psi_status(v: float) -> str:
    return "안정" if v < 0.1 else ("주의" if v < 0.25 else "경고")


def feature_psi(dev: pd.DataFrame, cur: pd.DataFrame, cols) -> pd.DataFrame:
    rows = []
    for c in cols:
        if pd.api.types.is_numeric_dtype(dev[c]):
            v = psi(dev[c], cur[c])
        else:
            v = psi_categorical(dev[c].astype(str), cur[c].astype(str))
        rows.append({"변수": c, "PSI": v, "상태": psi_status(v)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 운영 계획
MONITORING_PLAN = pd.DataFrame([
    # 지표, 무엇을 보나, 주기, 주의, 경고, 경고 시 조치
    ["점수 PSI", "신청자 PD 분포가 개발 당시와 같은가", "월", "≥ 0.10", "≥ 0.25", "변수별 PSI 로 원인 찾기, 재학습 검토"],
    ["주요 변수 PSI (SHAP 상위 10개)", "외부점수·상환부담 등 입력 분포 변화", "월", "≥ 0.10", "≥ 0.25", "데이터 수집 오류 여부 먼저 확인"],
    ["승인율 (전체·씬파일러)", "정책대로 승인되고 있는가, 씬파일러 동등 승인 유지", "주", "목표 ±3%p", "목표 ±5%p", "씬파일러 컷 재조정"],
    ["사람 심사 비중 / 뒤집기 비율", "심사 물량이 감당 가능한가, 심사자가 모델 결정을 얼마나 바꾸나", "주", "뒤집기 > 20%", "뒤집기 > 35%", "자주 뒤집히는 사유 코드 점검, 구간 폭 조정"],
    ["AIR (씬파일러·연령·성별)", "집단 간 승인율 격차", "월", "< 0.85", "< 0.80", "사유 분석, 변수 제외 검토, 컴플라이언스 보고"],
    ["예측/실제 부도율 (전체·씬파일러)", "PD 수준이 맞는가 (손익 계산의 전제)", "분기 (6·12개월 성과)", "0.9~1.1 벗어남", "0.8~1.2 벗어남", "PD 재보정(절편 조정), 손익분기 컷 재계산"],
    ["Gini (전체·씬파일러)", "줄 세우는 힘이 유지되는가", "분기", "개발 대비 −0.03", "개발 대비 −0.05", "재학습"],
    ["이의제기·설명 요구 건수와 사유 코드 분포", "고객이 납득하지 못하는 사유가 있는가", "월", "전월 대비 2배", "-", "사유 문구·변수 점검"],
], columns=["지표", "보는 것", "주기", "주의", "경고", "경고 시 조치"])

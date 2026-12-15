"""
거절 사유 설명과 사람 심사 구간 (노트북 05)

1) 사유 코드 (reason code)
   LightGBM 의 TreeSHAP 기여도(pred_contrib=True)를 변수별로 구한 뒤, 변수를 고객이 이해할 수 있는
   '사유 묶음'으로 더한다. 위험을 올린(+) 묶음 중 큰 순서로 3개가 그 고객의 주요 거절 사유다.
   - SHAP 값은 '평균적인 신청자 대비' 이 고객의 위험(로그 승산)을 얼마나 올렸는지다.
   - 같은 묶음 안 변수끼리는 더해도 된다 (SHAP 은 더하면 전체 예측과 같아지는 성질이 있다).

2) 고지하지 않는 사유
   나이·학력·가족 같은 인적정보는 모델 입력에는 있지만, '나이 때문에 거절'은 고객에게 설명할 수도,
   고객이 바꿀 수도 없는 사유다. 사유 목록에서는 빼고, 얼마나 자주 상위 사유가 되는지 따로 센다
   (자주 나오면 변수 자체를 빼는 것을 검토해야 한다는 신호).

3) 심사 구간 (routing)
   각 고객에게 적용되는 컷(씬파일러는 별도 컷)을 기준으로
   자동 승인 (PD ≤ 컷 × (1 − 폭)) / 사람 심사 (컷 근처) / 자동 거절 (PD > 컷 × (1 + 폭)) 로 나눈다.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.thin_file import classify_feature, ALTERNATIVE_SUBGROUPS


@dataclass(frozen=True)
class Reason:
    code: str
    name: str          # 짧은 이름 (표에 씀)
    en: str            # 그래프용 영어 이름 (Colab 한글 폰트 문제 회피)
    notice: str        # 고객 안내 문구
    action: str        # 고객이 할 수 있는 일
    review: str        # 사람 심사자가 확인할 것
    notify: bool = True   # False = 고객에게 사유로 고지하지 않음


REASONS = {r.code: r for r in [
    Reason("R01", "외부 신용점수", "External credit score",
           "외부 신용평가 점수가 낮습니다.",
           "연체를 해소하고 신용점수 변동 후 다시 신청하실 수 있습니다.",
           "CB 점수 재조회, 최근 연체 해소 여부"),
    Reason("R02", "소득 대비 상환 부담", "Repayment burden vs income",
           "소득에 비해 대출 금액이나 매달 갚을 금액이 큽니다.",
           "대출 금액을 줄이거나 추가 소득 증빙을 내시면 다시 심사받을 수 있습니다.",
           "소득 증빙(원천징수영수증·건강보험료 납부) 확인, 감액 승인 가능 여부"),
    Reason("R03", "대출 조건", "Loan terms (amount, LTV, term)",
           "신청하신 대출 금액·상환 기간·상품 가격 대비 대출 비율 조건의 위험이 높습니다.",
           "대출 금액이나 상환 기간을 조정해 다시 신청하실 수 있습니다.",
           "상품가격 대비 대출 비율, 상환기간 조정 가능 여부"),
    Reason("R04", "타 금융사 대출 이력", "Other lenders' credit history",
           "다른 금융회사 대출의 잔액·연체 이력이 위험을 높입니다.",
           "다른 금융회사 대출을 상환하거나 연체를 해소하신 뒤 다시 신청하실 수 있습니다.",
           "타 금융사 연체 해소, 한도소진율 확인"),
    Reason("R04T", "금융거래 이력 부족", "No credit history (thin file)",
           "다른 금융회사 대출 이력이 없어 상환 능력을 확인할 근거가 부족합니다.",
           "통신비·공과금·보험료 납부 내역 같은 대안정보를 제출하시면 심사에 반영할 수 있습니다.",
           "대안정보(통신비·건보료·국민연금 납부 이력) 추가 확인"),
    Reason("R05", "당사 과거 신청 이력", "Past applications with us",
           "당사에 대한 과거 대출 신청·거절 이력이 위험을 높입니다.",
           "과거 거절 사유가 해소되었다면 관련 서류를 제출해 주세요.",
           "과거 거절 사유 해소 여부"),
    Reason("R06", "최근 신용조회", "Recent credit inquiries",
           "최근 대출 관련 신용조회 건수가 많습니다.",
           "단기간 여러 곳에 대출을 신청하지 않으면 점수가 회복됩니다.",
           "단기 다중 신청 여부"),
    Reason("R07", "고용·소득 안정성", "Employment / income stability",
           "현재 직장 근속 기간이 짧거나 소득 형태가 불안정합니다.",
           "재직·소득 증빙을 추가로 제출하시면 심사에 반영할 수 있습니다.",
           "재직 증명, 소득 형태 확인"),
    Reason("R08", "주거·자산", "Housing / assets",
           "주거 형태나 보유 자산 정보가 위험을 높입니다.",
           "보유 자산 증빙을 제출하시면 심사에 반영할 수 있습니다.",
           "주거 형태·자산 증빙"),
    Reason("R09", "연락처·거주 지역", "Contact info / region",
           "연락처 변경 이력이나 거주·직장 지역 정보가 위험을 높입니다.",
           "연락처·주소 정보를 최신으로 갱신해 주세요.",
           "연락처·주소 실거주 확인"),
    Reason("X1", "인적정보 (고지 안 함)", "Demographics (not disclosed)",
           "", "", "사유로 쓰지 않음 — 공정성 점검 대상", notify=False),
    Reason("X9", "기타", "Other", "", "", "", notify=False),
]}

DEMOGRAPHIC_COLS = {"AGE_YEARS", "DAYS_BIRTH", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS",
                    "CNT_CHILDREN", "CNT_FAM_MEMBERS"}
_LOAN_TERMS = {"AMT_CREDIT", "AMT_GOODS_PRICE", "CREDIT_GOODS_RATIO", "CREDIT_TERM", "NAME_CONTRACT_TYPE"}
_BURDEN = {"AMT_INCOME_TOTAL", "AMT_ANNUITY", "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO"}


def reason_of(col: str) -> str:
    """변수 → 사유 코드. 씬파일러용 R04T 는 고객별로 reason_codes 에서 바꾼다"""
    if col in DEMOGRAPHIC_COLS:
        return "X1"
    if col.startswith("EXT_SOURCE"):
        return "R01"
    if col in _BURDEN:
        return "R02"
    if col in _LOAN_TERMS:
        return "R03"
    if col.startswith("BUREAU_"):
        return "R04"
    if col.startswith("PREV_"):
        return "R05"
    if col.startswith("AMT_REQ_CREDIT_BUREAU_"):
        return "R06"
    if col in ALTERNATIVE_SUBGROUPS["고용·소득 안정성"]:
        return "R07"
    if col in {"NAME_HOUSING_TYPE", "FLAG_OWN_REALTY", "FLAG_OWN_CAR", "OWN_CAR_AGE"}:
        return "R08"
    group, sub = classify_feature(col)
    if group == "대안정보":        # 통신, 지역
        return "R09"
    return "X9"


def reason_map(columns) -> pd.DataFrame:
    """모델 입력 변수별 사유 코드 표 (README·면접용으로 그대로 보여줄 수 있다)"""
    t = pd.DataFrame({"변수": list(columns)})
    t["사유 코드"] = t["변수"].map(reason_of)
    t["사유"] = t["사유 코드"].map(lambda c: REASONS[c].name)
    return t.sort_values(["사유 코드", "변수"]).reset_index(drop=True)


# ---------------------------------------------------------------- SHAP 기여도
def shap_contributions(model, X: pd.DataFrame) -> pd.DataFrame:
    """
    LightGBM 내장 TreeSHAP (shap 패키지의 TreeExplainer 와 같은 값, 더 빠름).
    반환: 변수별 기여도 (로그 승산 단위). 행 합 + 기준값 = 예측 로그 승산.
    """
    contrib = model.predict(X, pred_contrib=True)
    return pd.DataFrame(contrib[:, :-1], columns=X.columns, index=X.index)


def group_contributions(contrib: pd.DataFrame, thin) -> pd.DataFrame:
    """변수 기여도를 사유 묶음별로 더한다. 씬파일러의 R04 는 R04T(이력 부족)로 바꿔 부른다"""
    codes = pd.Series({c: reason_of(c) for c in contrib.columns})
    g = contrib.T.groupby(codes).sum().T
    if "R04" in g:
        thin = np.asarray(thin, bool)
        g["R04T"] = np.where(thin, g["R04"], 0.0)
        g["R04"] = np.where(thin, 0.0, g["R04"])
    return g


def reason_codes(contrib: pd.DataFrame, thin, k: int = 3) -> pd.DataFrame:
    """
    고객별 상위 k 개 고지 사유 + 인적정보가 상위 k 안에 들어갔는지.
    위험을 올린(+) 묶음만 사유가 된다.
    """
    g = group_contributions(contrib, thin)
    notify = [c for c in g.columns if REASONS[c].notify]
    rows = []
    for idx, r in g.iterrows():
        pos = r[r > 0].sort_values(ascending=False)
        top_all = list(pos.index[:k])
        top = [c for c in pos.index if c in notify][:k]
        row = {f"사유{i + 1}": (top[i] if i < len(top) else "") for i in range(k)}
        row["인적정보가 상위 사유"] = "X1" in top_all
        row["고지 사유 기여 비중"] = pos[[c for c in pos.index if c in notify]].sum() / pos.sum() if pos.sum() > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows, index=g.index)


def reason_frequency(codes: pd.DataFrame, k: int = 3) -> pd.Series:
    """사유가 상위 k 개 안에 한 번이라도 나온 고객 비중"""
    cols = [f"사유{i + 1}" for i in range(k)]
    long = codes[cols].stack()
    long = long[long != ""]
    return (long.groupby(long).size() / len(codes)).sort_values(ascending=False)


def render_notice(pd_value: float, decision: str, codes: list[str]) -> str:
    """고객 안내문 예시 (금융소비자에게 보내는 거절·보류 사유 설명)"""
    lines = [f"[대출 심사 결과 안내] 결과: {decision}",
             "주요 사유 (영향이 큰 순서):"]
    for i, c in enumerate([c for c in codes if c], 1):
        lines.append(f"  {i}. {REASONS[c].notice}")
        lines.append(f"     → {REASONS[c].action}")
    lines.append("이 결과는 자동화된 신용평가를 거쳐 나왔습니다. 평가 결과와 주요 기준에 대한 설명을 요구하시거나,")
    lines.append("유리한 정보를 제출하고 다시 평가해 달라고 요청하실 수 있습니다 (신용정보법 제36조의2).")
    lines.append(f"(내부 참고: 예측 부도확률 {pd_value:.1%})")
    return "\n".join(lines)


# ---------------------------------------------------------------- 심사 구간
TIERS = ["자동 승인", "사람 심사", "자동 거절"]


def route(p, cut, band: float = 0.25) -> np.ndarray:
    """cut = 고객별 컷 (배열 가능). 컷 ±band 안은 사람 심사"""
    p, cut = np.asarray(p, float), np.asarray(cut, float)
    return np.select([p <= cut * (1 - band), p <= cut * (1 + band)], TIERS[:2], TIERS[2])


def band_options(y, p, cut, thin, ead, econ_profit, bands=(0.10, 0.25, 0.40)) -> pd.DataFrame:
    """
    심사 구간 폭별: 심사 물량, 구간 안 실제 부도율, 구간 고객의 기대이익.
    econ_profit = 고객별 기대이익 (cutoff.loan_profit(...)["기대이익"]).
    '1건당 기대이익'이 0 에 가깝다 = 승인하든 거절하든 손익 차이가 작다 = 사람이 판단해도 손해 볼 게 적은 구간.
    """
    y, p, cut, thin = map(np.asarray, (y, p, cut, thin))
    thin = thin.astype(bool)
    ead, prof = np.asarray(ead, float), np.asarray(econ_profit, float)
    rows = []
    for b in bands:
        m = route(p, cut, b) == "사람 심사"
        rows.append({"심사 구간 폭": f"컷 ±{b:.0%}", "심사 비중(전체)": m.mean(), "심사 비중(씬파일러)": m[thin].mean(),
                     "심사 건수 중 씬파일러": thin[m].mean() if m.any() else np.nan,
                     "구간 실제 부도율": y[m].mean() if m.any() else np.nan,
                     "구간 1건당 기대이익 (대출액 대비)": prof[m].sum() / ead[m].sum() if m.any() else np.nan,
                     "컷 바깥 1건당 |기대이익| (대출액 대비)": np.abs(prof[~m]).sum() / ead[~m].sum()})
    return pd.DataFrame(rows)

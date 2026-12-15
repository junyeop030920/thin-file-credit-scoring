"""
씬파일러(thin-filer: 금융이력이 부족한 신청자) 정의와 변수 분류 함수 모음

노트북 02(씬파일러 정의)에서 쓰고, 노트북 03 이후 모델 비교에서도 그대로 불러 쓴다.
"""
import numpy as np
import pandas as pd

from src.features import ID_COL, TARGET_COL, SENSITIVE_COLS


# ---------------------------------------------------------------- 금융이력 건수
def history_counts(app: pd.DataFrame, bureau: pd.DataFrame,
                   prev: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    신청자별 금융이력 건수.
    - BUREAU_COUNT: 신용평가기관(CB)에 기록된 타 금융사 대출 건수
    - PREV_APP_COUNT: Home Credit 에 과거에 낸 대출 신청 건수 (거절·취소 포함)
    - PREV_APPROVED_COUNT: 그중 승인되어 실제 대출로 이어진 건수
    기록이 없는 고객은 0 으로 채운다.
    """
    out = app[[ID_COL, TARGET_COL]].copy()
    b_cnt = bureau.groupby(ID_COL).size().rename("BUREAU_COUNT")
    out = out.merge(b_cnt, on=ID_COL, how="left")
    if prev is not None:
        p = prev.assign(IS_APPROVED=(prev["NAME_CONTRACT_STATUS"] == "Approved").astype(int))
        p_cnt = p.groupby(ID_COL).agg(PREV_APP_COUNT=("IS_APPROVED", "size"),
                                      PREV_APPROVED_COUNT=("IS_APPROVED", "sum"))
        out = out.merge(p_cnt, on=ID_COL, how="left")
    cnt_cols = [c for c in out.columns if c.endswith("_COUNT")]
    out[cnt_cols] = out[cnt_cols].fillna(0).astype(int)
    return out


def thin_file_definitions(h: pd.DataFrame) -> dict[str, pd.Series]:
    """
    비교할 씬파일러 정의 후보 (True = 씬파일러).
    1안: CB 대출 기록이 하나도 없음
    2안: CB 대출 기록 2건 이하 + Home Credit 에서 승인받은 과거 대출 없음
    previous_application 이 없으면 1안만 만든다.
    """
    defs = {"1안: CB 기록 0건": h["BUREAU_COUNT"] == 0}
    if "PREV_APPROVED_COUNT" in h:
        defs["2안: CB 2건 이하 + 과거 승인 대출 없음"] = (h["BUREAU_COUNT"] <= 2) & (h["PREV_APPROVED_COUNT"] == 0)
    return defs


# ---------------------------------------------------------------- 구간 비교표
def wilson_ci(k, n, z=1.96):
    """부도율의 95% 신뢰구간 (윌슨 방식: 표본이 작거나 비율이 0에 가까워도 안정적)"""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return center - half, center + half


def compare_segments(y: pd.Series, masks: dict[str, pd.Series]) -> pd.DataFrame:
    """정의별 '씬파일러 vs 나머지' 인원·비중·부도율·상대위험 표"""
    rows = []
    for name, m in masks.items():
        m = m.astype(bool).values
        for label, sel in [("씬파일러", m), ("나머지", ~m)]:
            n, k = int(sel.sum()), int(y.values[sel].sum())
            lo, hi = wilson_ci(k, n) if n else (np.nan, np.nan)
            rows.append({"정의": name, "구분": label, "인원": n, "비중": n / len(y),
                         "부도 건수": k, "부도율": k / n if n else np.nan,
                         "95% CI 하한": float(lo), "95% CI 상한": float(hi)})
    t = pd.DataFrame(rows)
    rest = t[t["구분"] == "나머지"].set_index("정의")["부도율"]
    t["상대위험(씬/나머지)"] = np.where(t["구분"] == "씬파일러", t["부도율"] / t["정의"].map(rest), np.nan)
    return t


# ---------------------------------------------------------------- 변수 분류
# 모델 비교(노트북 03)에 쓸 변수 묶음
#   금융정보   : 빚·소득·상환 이력 (CB 집계, Home Credit 과거 신청, 대출 조건, CB 조회 수)
#   인적정보   : 신청서 기본 인적사항 (나이, 학력, 가족)
#   대안정보   : 국내 대안신용평가에서 쓰는 정보와 대응되는 것만 (면접에서 설명 가능한 범위)
#                - 통신: 연락처 제공·휴대폰 변경 시점      ↔ 국내 통신비 납부·통신 가입 정보
#                - 고용·소득 안정성: 근속, 소득 유형, 직업  ↔ 국내 건강보험·국민연금 납부 이력
#                - 주거·자산·지역: 주거 형태, 자가·자동차, 지역 등급, 주소-직장 지역 일치 ↔ 국내 주거 정보
#   부가정보   : 신청 과정에서 생긴 기타 정보 (제출 서류 여부, 거주 건물 통계 47개, 지인 연체 수, 신청 요일·시각 등)
#                대안정보라고 부르기 어렵거나 국내에서 쓰기 어려운 정보라 따로 둔다
#   외부점수   : 정체 미공개 외부 점수 EXT_SOURCE (CB 점수에 가까운 역할로 추정)
#   민감정보   : 성별 → 모든 모델에서 제외
GROUP_ORDER = ["금융정보", "인적정보", "대안정보", "부가정보", "외부점수", "민감정보", "ID·타깃", "미분류"]

FINANCIAL_EXACT = {"AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "NAME_CONTRACT_TYPE",
                   "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "CREDIT_GOODS_RATIO", "CREDIT_TERM"}
FINANCIAL_PREFIX = ("BUREAU_", "PREV_", "INST_", "POS_", "CC_", "AMT_REQ_CREDIT_BUREAU_")

DEMOGRAPHIC_EXACT = {"DAYS_BIRTH", "AGE_YEARS", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS",
                     "CNT_CHILDREN", "CNT_FAM_MEMBERS"}

ALTERNATIVE_SUBGROUPS = {
    "통신": {"FLAG_MOBIL", "FLAG_EMP_PHONE", "FLAG_WORK_PHONE", "FLAG_CONT_MOBILE", "FLAG_PHONE", "FLAG_EMAIL",
             "DAYS_LAST_PHONE_CHANGE"},
    "고용·소득 안정성": {"DAYS_EMPLOYED", "EMPLOYED_YEARS", "DAYS_EMPLOYED_ANOM", "EMPLOYED_AGE_RATIO",
                     "NAME_INCOME_TYPE", "OCCUPATION_TYPE", "ORGANIZATION_TYPE"},
    "주거·자산·지역": {"NAME_HOUSING_TYPE", "FLAG_OWN_REALTY", "FLAG_OWN_CAR", "OWN_CAR_AGE",
                  "REGION_POPULATION_RELATIVE", "REGION_RATING_CLIENT", "REGION_RATING_CLIENT_W_CITY",
                  "REG_REGION_NOT_LIVE_REGION", "REG_REGION_NOT_WORK_REGION", "LIVE_REGION_NOT_WORK_REGION",
                  "REG_CITY_NOT_LIVE_CITY", "REG_CITY_NOT_WORK_CITY", "LIVE_CITY_NOT_WORK_CITY"},
}

EXTRA_EXACT = {"NAME_TYPE_SUITE", "WEEKDAY_APPR_PROCESS_START", "HOUR_APPR_PROCESS_START",
               "DAYS_REGISTRATION", "DAYS_ID_PUBLISH",
               "OBS_30_CNT_SOCIAL_CIRCLE", "DEF_30_CNT_SOCIAL_CIRCLE", "OBS_60_CNT_SOCIAL_CIRCLE",
               "DEF_60_CNT_SOCIAL_CIRCLE",
               "FONDKAPREMONT_MODE", "HOUSETYPE_MODE", "WALLSMATERIAL_MODE", "EMERGENCYSTATE_MODE"}
EXTRA_PREFIX = ("FLAG_DOCUMENT_",)
EXTRA_SUFFIX = ("_AVG", "_MODE", "_MEDI")   # 거주 건물 통계 (면적, 층수, 연식 등)

# 공정성 관점에서 넣을지 말지 따로 판단이 필요한 변수 (모델에는 일단 넣되, 결과 해석 때 표시)
FAIRNESS_REVIEW = {"NAME_FAMILY_STATUS", "CNT_CHILDREN", "CNT_FAM_MEMBERS", "NAME_EDUCATION_TYPE",
                   "DAYS_BIRTH", "AGE_YEARS"}


def classify_feature(col: str) -> tuple[str, str]:
    """(분류, 세부) 를 돌려준다"""
    if col in (ID_COL, TARGET_COL):
        return "ID·타깃", ""
    if col in SENSITIVE_COLS:
        return "민감정보", ""
    if col.startswith("EXT_SOURCE"):
        return "외부점수", ""
    if col in FINANCIAL_EXACT or col.startswith(FINANCIAL_PREFIX):
        return "금융정보", ""
    if col in DEMOGRAPHIC_EXACT:
        return "인적정보", ""
    for sub, cols in ALTERNATIVE_SUBGROUPS.items():
        if col in cols:
            return "대안정보", sub
    if col in EXTRA_EXACT or col.startswith(EXTRA_PREFIX) or col.endswith(EXTRA_SUFFIX):
        if col.startswith("FLAG_DOCUMENT_"):
            return "부가정보", "제출 서류"
        if "SOCIAL_CIRCLE" in col:
            return "부가정보", "지인 연체"
        if col.endswith(EXTRA_SUFFIX):
            return "부가정보", "거주 건물 통계"
        return "부가정보", "신청 과정 기타"
    return "미분류", ""


def feature_groups(columns) -> pd.DataFrame:
    """컬럼별 분류표. '미분류'가 남으면 위 목록에 추가할 것"""
    t = pd.DataFrame({"변수": list(columns)})
    t[["분류", "세부"]] = pd.DataFrame(t["변수"].map(classify_feature).tolist(), index=t.index)
    t["공정성 검토"] = t["변수"].isin(FAIRNESS_REVIEW)
    t["분류"] = pd.Categorical(t["분류"], categories=GROUP_ORDER, ordered=True)
    return t.sort_values(["분류", "세부", "변수"]).reset_index(drop=True)


def model_feature_sets(columns) -> dict[str, list[str]]:
    """
    모델 A·B·C 별 입력 변수 묶음 (민감정보·ID·타깃은 어디에도 없음)
    - B : 금융정보 + 인적정보                (대안정보 없이 ML 로 얻는 성능)
    - C1: B + 대안정보                       (EXT_SOURCE 없이 대안정보만의 효과)
    - C2: C1 + EXT_SOURCE                    (외부 점수까지 넣은 실무형)
    - C3: C2 + 부가정보 (가능한 변수 전부)     (부가정보가 더 보태는 게 있는지 확인용)
    """
    columns = list(columns)
    # 같은 정보를 단위만 바꾼 원본 컬럼은 뺀다 (DAYS_BIRTH ≒ AGE_YEARS, DAYS_EMPLOYED ≒ EMPLOYED_YEARS)
    dup = {"DAYS_BIRTH": "AGE_YEARS", "DAYS_EMPLOYED": "EMPLOYED_YEARS"}
    columns = [c for c in columns if not (c in dup and dup[c] in columns)]
    g = feature_groups(columns).groupby("분류", observed=True)["변수"].apply(list).to_dict()
    base = g.get("금융정보", []) + g.get("인적정보", [])
    alt, ext, extra = g.get("대안정보", []), g.get("외부점수", []), g.get("부가정보", [])
    return {
        "B: 금융+인적": base,
        "C1: +대안정보": base + alt,
        "C2: +대안정보+외부점수": base + alt + ext,
        "C3: +부가정보(전체)": base + alt + ext + extra,
    }

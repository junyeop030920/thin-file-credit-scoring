"""
변수(피처) 만들기 함수 모음

노트북에서 `from src.features import ...` 로 불러 쓴다.
노트북에는 '분석과 해석'을, 이 파일에는 '재사용할 처리 로직'을 두면 코드가 깔끔해진다.
"""
import numpy as np
import pandas as pd

# 모델 입력에서 빼는 민감 변수 (성별 등 차별 소지가 있는 속성)
# - 신용평가에서 성별로 점수를 달리하면 차별 문제가 되고, 면접에서도 바로 지적받는다.
# - 데이터프레임에는 남겨 둔다: 나중에 '성별별 승인율이 크게 다르지 않은지' 공정성 점검에 쓸 수 있다.
# - 결혼 여부(NAME_FAMILY_STATUS), 자녀 수(CNT_CHILDREN) 도 논쟁 여지가 있다. 넣을지 말지 근거를 README 에 적을 것.
SENSITIVE_COLS = ["CODE_GENDER"]

ID_COL = "SK_ID_CURR"
TARGET_COL = "TARGET"


def clean_application(df: pd.DataFrame) -> pd.DataFrame:
    """기본 정제: 이상값 처리, 단위 변환"""
    df = df.copy()

    # DAYS_EMPLOYED = 365243 은 '연금 수령자 등 근무 안 함'을 뜻하는 코드값 → 결측으로 바꾸고 표시 변수를 남긴다
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
    df.loc[df["DAYS_EMPLOYED"] == 365243, "DAYS_EMPLOYED"] = np.nan

    # 음수 '일수'는 해석하기 어려우니 양수 '년'으로 바꾼다
    df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365
    df["EMPLOYED_YEARS"] = -df["DAYS_EMPLOYED"] / 365
    return df


def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """금융 지식이 드러나는 비율 변수 (면접에서 설명할 수 있어야 한다)"""
    df = df.copy()
    df["CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]      # 대출액/소득 (DTI 비슷한 개념)
    df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]    # 연 상환액/소득 (DSR 비슷한 개념)
    df["CREDIT_GOODS_RATIO"] = df["AMT_CREDIT"] / df["AMT_GOODS_PRICE"]        # 대출액/상품가격 (LTV 비슷한 개념)
    df["CREDIT_TERM"] = df["AMT_CREDIT"] / df["AMT_ANNUITY"]                   # 대략적인 상환 기간
    df["EMPLOYED_AGE_RATIO"] = df["EMPLOYED_YEARS"] / df["AGE_YEARS"]          # 인생 대비 근속 비율

    ext_cols = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
    df["EXT_SOURCE_MEAN"] = df[ext_cols].mean(axis=1)
    df["EXT_SOURCE_MIN"] = df[ext_cols].min(axis=1)

    return df


def aggregate_bureau(bureau: pd.DataFrame) -> pd.DataFrame:
    """bureau(타 금융사 대출 이력)를 고객 1명당 1줄로 요약한다. SQL의 GROUP BY 와 같은 작업."""
    b = bureau.copy()
    b["IS_ACTIVE"] = (b["CREDIT_ACTIVE"] == "Active").astype(int)
    b["IS_OVERDUE"] = (b["CREDIT_DAY_OVERDUE"] > 0).astype(int)

    agg = b.groupby("SK_ID_CURR").agg(
        BUREAU_LOAN_COUNT=("SK_ID_BUREAU", "count"),
        BUREAU_ACTIVE_COUNT=("IS_ACTIVE", "sum"),
        BUREAU_OVERDUE_COUNT=("IS_OVERDUE", "sum"),
        BUREAU_DEBT_SUM=("AMT_CREDIT_SUM_DEBT", "sum"),
        BUREAU_CREDIT_SUM=("AMT_CREDIT_SUM", "sum"),
        BUREAU_DAYS_CREDIT_MEAN=("DAYS_CREDIT", "mean"),
    )
    agg["BUREAU_DEBT_CREDIT_RATIO"] = agg["BUREAU_DEBT_SUM"] / agg["BUREAU_CREDIT_SUM"].replace(0, np.nan)

    return agg.reset_index()


PREV_COLS = ["SK_ID_CURR", "NAME_CONTRACT_STATUS", "AMT_APPLICATION", "AMT_CREDIT", "DAYS_DECISION"]


def aggregate_previous(prev: pd.DataFrame) -> pd.DataFrame:
    """
    previous_application(이 고객이 과거 Home Credit 에 낸 대출 신청)을 고객 1명당 1줄로 요약한다.
    모두 이번 신청 '이전'의 기록이라(DAYS_DECISION < 0) 누수가 아니다.
    CB 기록이 없는 씬파일러도 Home Credit 자체 이력은 있을 수 있어서, 씬파일러 심사에 중요한 금융정보다.
    """
    p = prev.copy()
    p["IS_APPROVED"] = (p["NAME_CONTRACT_STATUS"] == "Approved").astype(int)
    p["IS_REFUSED"] = (p["NAME_CONTRACT_STATUS"] == "Refused").astype(int)
    p["CREDIT_APP_RATIO"] = p["AMT_CREDIT"] / p["AMT_APPLICATION"].replace(0, np.nan)   # 신청액 대비 승인액

    agg = p.groupby("SK_ID_CURR").agg(
        PREV_APP_COUNT=("IS_APPROVED", "size"),
        PREV_APPROVED_COUNT=("IS_APPROVED", "sum"),
        PREV_REFUSED_COUNT=("IS_REFUSED", "sum"),
        PREV_CREDIT_APP_RATIO_MEAN=("CREDIT_APP_RATIO", "mean"),
        PREV_AMT_CREDIT_MEAN=("AMT_CREDIT", "mean"),
        PREV_DAYS_DECISION_LAST=("DAYS_DECISION", "max"),     # 가장 최근 신청이 며칠 전인지
    )
    agg["PREV_REFUSED_RATIO"] = agg["PREV_REFUSED_COUNT"] / agg["PREV_APP_COUNT"]   # 과거 거절 비율
    return agg.reset_index()


def build_features(app: pd.DataFrame, bureau: pd.DataFrame | None = None,
                   prev: pd.DataFrame | None = None) -> pd.DataFrame:
    """전체 변수 생성 파이프라인"""
    df = clean_application(app)
    df = add_ratio_features(df)
    if bureau is not None:
        df = df.merge(aggregate_bureau(bureau), on="SK_ID_CURR", how="left")
        # bureau 기록이 없는 고객 = 타 금융사 대출 0건
        count_cols = ["BUREAU_LOAN_COUNT", "BUREAU_ACTIVE_COUNT", "BUREAU_OVERDUE_COUNT"]
        df[count_cols] = df[count_cols].fillna(0)
    if prev is not None:
        df = df.merge(aggregate_previous(prev), on="SK_ID_CURR", how="left")
        count_cols = ["PREV_APP_COUNT", "PREV_APPROVED_COUNT", "PREV_REFUSED_COUNT"]
        df[count_cols] = df[count_cols].fillna(0)
    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def model_columns(df: pd.DataFrame, exclude=None) -> tuple[list[str], list[str]]:
    """모델에 넣을 (숫자 변수, 범주 변수) 목록. ID, TARGET, 민감 변수는 뺀다."""
    drop = {ID_COL, TARGET_COL, *SENSITIVE_COLS, *(exclude or [])}
    cat_cols = [c for c in df.select_dtypes(include=["object", "string", "category"]).columns if c not in drop]
    num_cols = [c for c in df.columns if c not in drop and c not in cat_cols]
    return num_cols, cat_cols

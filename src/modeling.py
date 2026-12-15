"""
모델 학습·검증 함수 모음

검증 원칙 (데이터 누수 방지)
1. 맨 처음 test 20% 를 떼어 '봉인'한다. 모델 선택·튜닝·조기종료 어디에도 쓰지 않고, 마지막에 한 번만 평가한다.
2. 나머지 train 80% 에서 5-fold 교차검증으로 OOF(out-of-fold) 예측을 만든다.
   - 각 fold 의 평가용 조각은 그 fold 모델이 학습·조기종료에 한 번도 보지 않은 데이터다.
   - LightGBM 조기종료(early stopping)는 fold 의 '학습용 조각' 안에서 다시 떼어낸 작은 검증셋으로만 한다.
     (예전 코드처럼 조기종료와 AUC 보고를 같은 X_valid 로 하면 AUC 가 실제보다 좋게 나온다.)
3. 최종 모델은 train 80% 전체로 다시 학습하고, 트리 개수는 fold 별 최적 트리 수의 평균을 쓴다.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LGBM_PARAMS = dict(
    n_estimators=5000,          # 상한값. 실제 개수는 조기종료로 정한다
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=50,
    subsample=0.8, subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbose=-1,
)


def ks_stat(y_true, y_prob) -> float:
    """KS 통계량: 정상/부도 고객의 점수 분포가 가장 크게 벌어지는 지점. 은행 신용평가에서 많이 쓴다."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def gini(y_true, y_prob) -> float:
    """Gini = 2*AUC - 1 (국내 신용평가 보고서에서 AUC 대신 자주 쓰는 표기)"""
    return 2 * roc_auc_score(y_true, y_prob) - 1


# ---------------------------------------------------------------- 로지스틱 회귀
def make_logit(num_cols, cat_cols, random_state=42) -> Pipeline:
    """결측 대체 + 표준화 + 원-핫 인코딩 + 로지스틱 회귀. 전처리도 fold 안에서 학습되므로 누수가 없다."""
    preprocess = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), cat_cols),
    ])
    return Pipeline([("prep", preprocess),
                     ("model", LogisticRegression(max_iter=2000, random_state=random_state))])


def _to_object(X: pd.DataFrame, cat_cols) -> pd.DataFrame:
    """sklearn 전처리기는 pandas category 타입보다 object 타입을 안정적으로 다룬다"""
    X = X.copy()
    X[cat_cols] = X[cat_cols].astype(object).where(X[cat_cols].notna(), np.nan)
    return X


def cv_logit(X, y, num_cols, cat_cols, n_splits=5, random_state=42):
    """로지스틱 회귀 5-fold OOF 예측. 반환: (oof 예측, fold별 AUC 리스트)"""
    Xo = _to_object(X, cat_cols)
    oof = np.zeros(len(X))
    aucs = []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for tr_idx, va_idx in skf.split(Xo, y):
        model = make_logit(num_cols, cat_cols, random_state)
        model.fit(Xo.iloc[tr_idx], y.iloc[tr_idx])
        oof[va_idx] = model.predict_proba(Xo.iloc[va_idx])[:, 1]
        aucs.append(roc_auc_score(y.iloc[va_idx], oof[va_idx]))
    return oof, aucs


def fit_logit(X, y, num_cols, cat_cols, random_state=42) -> Pipeline:
    model = make_logit(num_cols, cat_cols, random_state)
    model.fit(_to_object(X, cat_cols), y)
    return model


def predict_logit(model, X, cat_cols):
    return model.predict_proba(_to_object(X, cat_cols))[:, 1]


# ---------------------------------------------------------------- LightGBM
def cv_lgbm(X, y, params=None, n_splits=5, early_stopping_rounds=100,
            inner_valid_size=0.1, random_state=42):
    """
    LightGBM 5-fold OOF 예측.
    각 fold 에서: 학습용 조각 → (학습 90% / 조기종료용 10%) 로 다시 나눔 → 평가용 조각에서 AUC 계산.
    반환: (oof 예측, fold별 AUC 리스트, fold별 최적 트리 수 리스트)
    """
    params = {**LGBM_PARAMS, **(params or {}), "random_state": random_state}
    oof = np.zeros(len(X))
    aucs, best_iters = [], []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_fit, X_es, y_fit, y_es = train_test_split(
            X_tr, y_tr, test_size=inner_valid_size, stratify=y_tr, random_state=random_state + fold)
        model = lgb.LGBMClassifier(**params)
        model.fit(X_fit, y_fit, eval_set=[(X_es, y_es)], eval_metric="auc",
                  callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)])
        oof[va_idx] = model.predict_proba(X.iloc[va_idx])[:, 1]
        aucs.append(roc_auc_score(y.iloc[va_idx], oof[va_idx]))
        best_iters.append(model.best_iteration_)
    return oof, aucs, best_iters


def fit_lgbm(X, y, n_estimators, params=None, random_state=42) -> lgb.LGBMClassifier:
    """train 전체로 최종 모델 학습 (조기종료 없이, 교차검증에서 정한 트리 수 사용)"""
    params = {**LGBM_PARAMS, **(params or {}), "n_estimators": int(n_estimators),
              "random_state": random_state}
    model = lgb.LGBMClassifier(**params)
    model.fit(X, y)
    return model


def summarize_cv(name, y, oof, aucs) -> dict:
    return {
        "모델": name,
        "CV AUC (평균±표준편차)": f"{np.mean(aucs):.4f} ± {np.std(aucs):.4f}",
        "OOF AUC": round(roc_auc_score(y, oof), 4),
        "OOF KS": round(ks_stat(y, oof), 4),
    }


def cv_model(make_model, X, y, n_splits=5, random_state=42):
    """
    fit / predict_proba 가 있는 아무 모델(예: WOEScorecard)의 5-fold OOF 예측.
    make_model: 인자 없이 새 모델을 만들어 주는 함수. 반환: (oof 예측, fold별 AUC 리스트)
    """
    oof = np.zeros(len(X))
    aucs = []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for tr_idx, va_idx in skf.split(X, y):
        model = make_model()
        model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        oof[va_idx] = model.predict_proba(X.iloc[va_idx])[:, 1]
        aucs.append(roc_auc_score(y.iloc[va_idx], oof[va_idx]))
    return oof, aucs

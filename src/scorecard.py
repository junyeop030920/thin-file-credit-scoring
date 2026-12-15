"""
WOE/IV 스코어카드 (모델 A: 은행·카드사가 실제로 쓰는 형태의 기준선)

절차
1. 변수마다 구간을 나눈다 (숫자: 분위수 구간, 범주: 범주 그대로, 결측은 별도 구간)
2. 구간마다 WOE = ln(정상 비중 / 부도 비중) 을 계산한다. WOE 가 클수록 안전한 구간
3. IV = Σ (정상 비중 − 부도 비중) × WOE 로 변수의 예측력을 잰다. IV < 0.02 인 변수는 뺀다
4. 원래 값 대신 WOE 값을 넣어 로지스틱 회귀를 학습한다
5. 회귀계수를 점수(포인트)로 바꿔 '구간별 점수표'를 만든다 (기준 600점 = 정상:부도 50:1, 20점마다 승산 2배)

한계: 구간 WOE 가 단조롭게 움직이도록 구간을 합치는 작업(monotonic binning)은 생략했다.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

MISSING = "결측"
OTHER = "기타(소수 범주)"


class WOEScorecard:
    def __init__(self, n_bins=10, min_iv=0.02, min_cat_share=0.01, smoothing=0.5,
                 base_score=600, base_odds=50, pdo=20, random_state=42):
        self.n_bins = n_bins
        self.min_iv = min_iv
        self.min_cat_share = min_cat_share
        self.smoothing = smoothing
        self.base_score, self.base_odds, self.pdo = base_score, base_odds, pdo
        self.random_state = random_state

    # ------------------------------------------------------------ 구간 나누기
    def _bin(self, col, s: pd.Series) -> pd.Series:
        rule = self.rules_[col]
        if rule["kind"] == "num":
            b = pd.cut(s.astype(float), rule["edges"], include_lowest=True).astype(str)
            return b.where(s.notna(), MISSING)
        s = s.astype(object).where(s.notna(), MISSING).astype(str)
        return s.where(s.isin(rule["cats"]) | (s == MISSING), OTHER)

    def _make_rule(self, s: pd.Series) -> dict:
        if pd.api.types.is_numeric_dtype(s) and s.nunique() > self.n_bins:
            q = np.unique(np.nanquantile(s.astype(float), np.linspace(0, 1, self.n_bins + 1)[1:-1]))
            return {"kind": "num", "edges": np.r_[-np.inf, q, np.inf]}
        if pd.api.types.is_numeric_dtype(s):      # 값 종류가 적은 숫자 (0/1 플래그 등) 는 범주처럼
            s = s.astype(object)
        share = s.astype(str).value_counts(normalize=True)
        return {"kind": "cat", "cats": set(share[share >= self.min_cat_share].index)}

    # ------------------------------------------------------------ 학습
    def fit(self, X: pd.DataFrame, y: pd.Series):
        y = pd.Series(np.asarray(y), index=X.index)
        n_good, n_bad = (y == 0).sum(), (y == 1).sum()
        self.rules_, self.woe_, iv_rows = {}, {}, []
        for col in X.columns:
            self.rules_[col] = self._make_rule(X[col])
            b = self._bin(col, X[col])
            t = pd.crosstab(b, y).reindex(columns=[0, 1], fill_value=0)
            good = (t[0] + self.smoothing) / (n_good + self.smoothing * len(t))
            bad = (t[1] + self.smoothing) / (n_bad + self.smoothing * len(t))
            woe = np.log(good / bad)
            self.woe_[col] = woe.to_dict()
            iv_rows.append({"변수": col, "IV": float(((good - bad) * woe).sum()), "구간 수": len(t)})
        self.iv_ = pd.DataFrame(iv_rows).sort_values("IV", ascending=False).reset_index(drop=True)
        self.features_ = self.iv_.loc[self.iv_["IV"] >= self.min_iv, "변수"].tolist()
        self.model_ = LogisticRegression(max_iter=2000, random_state=self.random_state)
        self.model_.fit(self.transform(X), y)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for col in self.features_:
            # 학습 때 없던 구간은 WOE 0 (중립)
            out[col] = self._bin(col, X[col]).map(self.woe_[col]).fillna(0.0).astype(float)
        return pd.DataFrame(out, index=X.index)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(self.transform(X))

    # ------------------------------------------------------------ 점수표
    def scorecard_table(self) -> pd.DataFrame:
        """변수 × 구간별 점수. 고객 점수 = 해당 구간 점수의 합 (높을수록 안전)"""
        factor = self.pdo / np.log(2)
        offset = self.base_score - factor * np.log(self.base_odds)
        b0 = self.model_.intercept_[0]
        n = len(self.features_)
        rows = []
        for col, beta in zip(self.features_, self.model_.coef_[0]):
            for bin_, woe in self.woe_[col].items():
                # ln(부도 승산) = b0 + Σ beta·WOE  →  점수 = offset − factor·ln(부도 승산), 변수별로 나눠 배분
                pts = offset / n - factor * (beta * woe + b0 / n)
                rows.append({"변수": col, "구간": bin_, "WOE": woe, "점수": round(pts)})
        return pd.DataFrame(rows)

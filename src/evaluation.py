"""
구간(씬파일러 / 나머지)별 성능 평가 함수 모음

- 변별력: AUC, Gini(= 2·AUC − 1), KS  → 부도/정상을 얼마나 잘 줄 세우는가
- 정확도: Brier score, 평균 예측확률 vs 실제 부도율 → 예측 '확률 수준'이 맞는가 (캘리브레이션)
  컷오프 설계(노트북 04)에서 PD 로 기대손실을 계산하므로, 줄 세우기뿐 아니라 확률 수준도 맞아야 한다.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.modeling import ks_stat


def segment_metrics(y, p, segments: dict) -> pd.DataFrame:
    """segments = {"전체": mask, "씬파일러": mask, ...} 각 구간의 지표 한 줄씩"""
    y, p = np.asarray(y), np.asarray(p)
    rows = []
    for name, m in segments.items():
        m = np.asarray(m, bool)
        yy, pp = y[m], p[m]
        auc = roc_auc_score(yy, pp)
        rows.append({"구간": name, "인원": int(m.sum()), "실제 부도율": yy.mean(), "평균 예측확률": pp.mean(),
                     "AUC": auc, "Gini": 2 * auc - 1, "KS": ks_stat(yy, pp), "Brier": brier_score_loss(yy, pp)})
    return pd.DataFrame(rows)


def calibration_table(y, p, n_bins=10) -> pd.DataFrame:
    """예측확률 10분위별 평균 예측확률 vs 실제 부도율"""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), n_bins, labels=range(1, n_bins + 1))
    return d.groupby("bin", observed=True).agg(인원=("y", "size"), 평균예측확률=("p", "mean"), 실제부도율=("y", "mean"))


def bootstrap_gini_diff(y, p_new, p_base, n_boot=300, random_state=42) -> dict:
    """
    같은 고객에 대한 두 모델의 Gini 차이(new − base)와 95% 신뢰구간 (paired bootstrap).
    구간이 0 을 포함하지 않으면 '우연이 아닌 개선'이라고 말할 수 있다.
    """
    y, p_new, p_base = map(np.asarray, (y, p_new, p_base))
    rng = np.random.default_rng(random_state)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(2 * (roc_auc_score(y[idx], p_new[idx]) - roc_auc_score(y[idx], p_base[idx])))
    point = 2 * (roc_auc_score(y, p_new) - roc_auc_score(y, p_base))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"Gini 차이": point, "95% CI 하한": lo, "95% CI 상한": hi}

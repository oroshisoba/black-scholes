"""
ブラック・ショールズ・モデルによるヨーロピアンオプション価格計算

■ モデルの前提
  - 原資産価格は幾何ブラウン運動 dS = μS dt + σS dW に従う
  - リスク中立測度のもとで μ → r（無リスク金利）に置き換え、
    満期 T における原資産価格の対数は正規分布に従う
  - 配当なし、取引コストなし、連続取引可能

■ 公式
  コール: C = S·N(d₁) − K·e^(−rT)·N(d₂)
  プット: P = K·e^(−rT)·N(−d₂) − S·N(−d₁)

  d₁ = [ln(S/K) + (r + σ²/2)T] / (σ√T)
  d₂ = d₁ − σ√T

  S: 原資産価格（現在の株価など）
  K: 行使価格（ストライク）
  T: 満期までの残存期間（年）
  r: 無リスク金利（年率、連続複利）
  σ: ボラティリティ（年率）
  N(·): 標準正規分布の累積分布関数
"""

import math

from scipy.stats import norm


def _validate_inputs(s: float, k: float, t: float, r: float, sigma: float) -> None:
    """入力パラメータの妥当性を検証する。"""
    if s <= 0:
        raise ValueError(f"原資産価格 S は正の値が必要: {s}")
    if k <= 0:
        raise ValueError(f"行使価格 K は正の値が必要: {k}")
    if t < 0:
        raise ValueError(f"残存期間 T は非負の値が必要: {t}")
    if sigma < 0:
        raise ValueError(f"ボラティリティ σ は非負の値が必要: {sigma}")


def compute_d1_d2(
    s: float, k: float, t: float, r: float, sigma: float
) -> tuple[float, float]:
    """d₁ と d₂ を計算する。

    d₁ = [ln(S/K) + (r + σ²/2)T] / (σ√T)
    d₂ = d₁ − σ√T
    """
    sqrt_t = math.sqrt(t)
    d1 = (math.log(s / k) + (r + 0.5 * sigma**2) * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    return d1, d2


def call_price(s: float, k: float, t: float, r: float, sigma: float) -> float:
    """ヨーロピアン・コールオプション価格を計算する。

    C = S·N(d₁) − K·e^(−rT)·N(d₂)

    Args:
        s: 原資産価格
        k: 行使価格
        t: 満期までの残存期間（年）
        r: 無リスク金利（年率）
        sigma: ボラティリティ（年率）

    Returns:
        コールオプションの理論価格
    """
    _validate_inputs(s, k, t, r, sigma)

    # 満期到来済みの場合はイントリンシック・バリュー
    if t == 0:
        return max(s - k, 0.0)

    d1, d2 = compute_d1_d2(s, k, t, r, sigma)
    return s * norm.cdf(d1) - k * math.exp(-r * t) * norm.cdf(d2)


def put_price(s: float, k: float, t: float, r: float, sigma: float) -> float:
    """ヨーロピアン・プットオプション価格を計算する。

    P = K·e^(−rT)·N(−d₂) − S·N(−d₁)

    Args:
        s: 原資産価格
        k: 行使価格
        t: 満期までの残存期間（年）
        r: 無リスク金利（年率）
        sigma: ボラティリティ（年率）

    Returns:
        プットオプションの理論価格
    """
    _validate_inputs(s, k, t, r, sigma)

    if t == 0:
        return max(k - s, 0.0)

    d1, d2 = compute_d1_d2(s, k, t, r, sigma)
    return k * math.exp(-r * t) * norm.cdf(-d2) - s * norm.cdf(-d1)

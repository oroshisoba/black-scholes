"""
オプションのグリークス（感応度指標）計算

グリークスはオプション価格の各パラメータに対する偏微分であり、
リスク管理・ヘッジ戦略の基盤となる。

■ 各グリークスの定義（ヨーロピアンオプション・無配当）

  Delta (Δ): 原資産価格 S に対する感応度
    コール: ∂C/∂S = N(d₁)
    プット: ∂P/∂S = N(d₁) − 1

  Gamma (Γ): Delta の変化率（S に対する2階偏微分）
    Γ = N'(d₁) / (S·σ√T)
    ※ コール・プットで同一値。ヘッジ調整頻度の指標

  Theta (Θ): 時間経過に対する感応度（タイムディケイ）
    コール: −S·N'(d₁)·σ/(2√T) − r·K·e^(−rT)·N(d₂)
    プット: −S·N'(d₁)·σ/(2√T) + r·K·e^(−rT)·N(−d₂)
    ※ 1日あたりの減衰 = Θ / 365

  Vega (ν): ボラティリティ σ に対する感応度
    ν = S·N'(d₁)·√T
    ※ コール・プットで同一値。σ の 1% 変化あたり: ν / 100

  Rho (ρ): 無リスク金利 r に対する感応度
    コール: K·T·e^(−rT)·N(d₂)
    プット: −K·T·e^(−rT)·N(−d₂)

  N'(x) = (1/√(2π))·e^(−x²/2) は標準正規分布の確率密度関数
"""

import math

from scipy.stats import norm

from src.black_scholes import _validate_inputs, compute_d1_d2


def delta(s: float, k: float, t: float, r: float, sigma: float, option_type: str = "call") -> float:
    """Delta: 原資産価格の微小変化に対するオプション価格の変化。

    ポジションのヘッジ比率として使用される。
    コール: 0〜1、プット: −1〜0 の範囲を取る。
    """
    _validate_inputs(s, k, t, r, sigma)
    if t == 0:
        if option_type == "call":
            return 1.0 if s > k else 0.0
        return -1.0 if s < k else 0.0

    d1, _ = compute_d1_d2(s, k, t, r, sigma)
    if option_type == "call":
        return norm.cdf(d1)
    return norm.cdf(d1) - 1.0


def gamma(s: float, k: float, t: float, r: float, sigma: float) -> float:
    """Gamma: Delta の変化率。

    Gamma が大きいほどヘッジの再調整が頻繁に必要。
    ATM（S≈K）かつ満期直前で最大になる。
    """
    _validate_inputs(s, k, t, r, sigma)
    if t == 0:
        return 0.0

    d1, _ = compute_d1_d2(s, k, t, r, sigma)
    return norm.pdf(d1) / (s * sigma * math.sqrt(t))


def theta(s: float, k: float, t: float, r: float, sigma: float, option_type: str = "call") -> float:
    """Theta: 1年あたりの時間減衰。

    オプションは時間の経過とともに価値が減少する（タイムディケイ）。
    通常は負の値を取る。1日あたりの減衰 = theta / 365。
    """
    _validate_inputs(s, k, t, r, sigma)
    if t == 0:
        return 0.0

    d1, d2 = compute_d1_d2(s, k, t, r, sigma)
    sqrt_t = math.sqrt(t)

    # 第1項: ボラティリティによる時間価値の減少
    term1 = -s * norm.pdf(d1) * sigma / (2.0 * sqrt_t)

    if option_type == "call":
        # 第2項: 金利による行使価格の現在価値変化
        term2 = -r * k * math.exp(-r * t) * norm.cdf(d2)
        return term1 + term2
    term2 = r * k * math.exp(-r * t) * norm.cdf(-d2)
    return term1 + term2


def vega(s: float, k: float, t: float, r: float, sigma: float) -> float:
    """Vega: ボラティリティの微小変化に対するオプション価格の変化。

    σ が 1%（0.01）変化した場合の影響 = vega * 0.01。
    ATM かつ残存期間が長いほど大きい。
    """
    _validate_inputs(s, k, t, r, sigma)
    if t == 0:
        return 0.0

    d1, _ = compute_d1_d2(s, k, t, r, sigma)
    return s * norm.pdf(d1) * math.sqrt(t)


def rho(s: float, k: float, t: float, r: float, sigma: float, option_type: str = "call") -> float:
    """Rho: 無リスク金利の微小変化に対するオプション価格の変化。

    r が 1%（0.01）変化した場合の影響 = rho * 0.01。
    長期オプションほど金利感応度が高い。
    """
    _validate_inputs(s, k, t, r, sigma)
    if t == 0:
        return 0.0

    _, d2 = compute_d1_d2(s, k, t, r, sigma)
    if option_type == "call":
        return k * t * math.exp(-r * t) * norm.cdf(d2)
    return -k * t * math.exp(-r * t) * norm.cdf(-d2)

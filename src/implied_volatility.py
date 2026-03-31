"""
インプライド・ボラティリティ（IV）の数値計算

■ 概要
  市場で観測されるオプション価格からボラティリティ σ を逆算する。
  BS 式のプライシング関数 f(σ) に対し、
    f(σ_IV) = 市場価格
  を満たす σ_IV を求める。

■ 解法: Newton-Raphson 法
  BS 式は σ に対して閉じた逆関数を持たないため、数値的に求解する。
  Vega（∂C/∂σ）が σ の1階微分に相当するため、更新式は:

    σ_{n+1} = σ_n − (f(σ_n) − 市場価格) / Vega(σ_n)

  Vega > 0 が保証される領域（σ > 0, T > 0）では
  単調増加関数なので Newton 法は安定に収束する。
"""

from src.black_scholes import call_price, put_price
from src.greeks import vega

# 収束判定の閾値
_TOLERANCE = 1e-8
_MAX_ITERATIONS = 100
# Vega が極めて小さい場合の打ち切り（ゼロ除算防止）
_MIN_VEGA = 1e-12


def implied_volatility(
    market_price: float,
    s: float,
    k: float,
    t: float,
    r: float,
    option_type: str = "call",
    initial_sigma: float = 0.2,
) -> float:
    """Newton-Raphson 法でインプライド・ボラティリティを求める。

    Args:
        market_price: 市場で観測されたオプション価格
        s: 原資産価格
        k: 行使価格
        t: 満期までの残存期間（年）
        r: 無リスク金利（年率）
        option_type: "call" または "put"
        initial_sigma: 初期推定値（デフォルト 0.2 = 20%）

    Returns:
        インプライド・ボラティリティ（年率）

    Raises:
        ValueError: 収束しない場合、または入力が不正な場合
    """
    if market_price <= 0:
        raise ValueError(f"市場価格は正の値が必要: {market_price}")
    if t <= 0:
        raise ValueError(f"残存期間は正の値が必要: {t}")

    price_func = call_price if option_type == "call" else put_price
    sigma = initial_sigma

    for i in range(_MAX_ITERATIONS):
        theoretical = price_func(s, k, t, r, sigma)
        diff = theoretical - market_price

        if abs(diff) < _TOLERANCE:
            return sigma

        v = vega(s, k, t, r, sigma)
        if abs(v) < _MIN_VEGA:
            raise ValueError(
                f"Vega が極めて小さく収束不能 (iteration={i}, sigma={sigma:.6f}, vega={v:.2e})"
            )

        sigma = sigma - diff / v

        # σ が負になった場合は補正（探索範囲を正に保つ）
        if sigma <= 0:
            sigma = initial_sigma * 0.5

    raise ValueError(
        f"Newton-Raphson 法が {_MAX_ITERATIONS} 回の反復で収束しませんでした "
        f"(最終 sigma={sigma:.6f}, 残差={diff:.2e})"
    )

"""インプライド・ボラティリティ計算のテスト"""

import pytest

from src.black_scholes import call_price, put_price
from src.implied_volatility import implied_volatility


class TestImpliedVolatility:
    def test_roundtrip_call(self):
        """BS価格 → IV → BS価格 のラウンドトリップ検証"""
        original_sigma = 0.25
        price = call_price(s=100, k=100, t=1.0, r=0.05, sigma=original_sigma)
        recovered_sigma = implied_volatility(price, s=100, k=100, t=1.0, r=0.05, option_type="call")
        assert recovered_sigma == pytest.approx(original_sigma, abs=1e-6)

    def test_roundtrip_put(self):
        """プットでもラウンドトリップが成立する"""
        original_sigma = 0.30
        price = put_price(s=100, k=110, t=0.5, r=0.03, sigma=original_sigma)
        recovered_sigma = implied_volatility(price, s=100, k=110, t=0.5, r=0.03, option_type="put")
        assert recovered_sigma == pytest.approx(original_sigma, abs=1e-6)

    def test_various_sigmas(self):
        """幅広い σ 値でラウンドトリップが成立する"""
        for sigma in [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]:
            price = call_price(s=100, k=100, t=1.0, r=0.05, sigma=sigma)
            recovered = implied_volatility(price, s=100, k=100, t=1.0, r=0.05)
            assert recovered == pytest.approx(sigma, abs=1e-5), f"σ={sigma} で不一致"

    def test_otm_call(self):
        """OTM コールでも正しく計算できる"""
        original_sigma = 0.2
        price = call_price(s=90, k=100, t=1.0, r=0.05, sigma=original_sigma)
        recovered = implied_volatility(price, s=90, k=100, t=1.0, r=0.05)
        assert recovered == pytest.approx(original_sigma, abs=1e-5)

    def test_invalid_negative_price(self):
        with pytest.raises(ValueError, match="市場価格"):
            implied_volatility(-1.0, s=100, k=100, t=1.0, r=0.05)

    def test_invalid_zero_time(self):
        with pytest.raises(ValueError, match="残存期間"):
            implied_volatility(5.0, s=100, k=100, t=0.0, r=0.05)

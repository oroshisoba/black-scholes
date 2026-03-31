"""ブラック・ショールズ価格計算のテスト"""

import math

import pytest

from src.black_scholes import call_price, put_price


# --- 教科書的な既知値との照合 ---
# S=100, K=100, T=1, r=0.05, σ=0.2 の ATM ケース
# 広く知られた値: コール ≈ 10.4506, プット ≈ 5.5735

class TestCallPrice:
    def test_atm_known_value(self):
        c = call_price(s=100, k=100, t=1.0, r=0.05, sigma=0.2)
        assert c == pytest.approx(10.4506, abs=0.001)

    def test_deep_itm(self):
        """Deep ITM のコールは本質的価値 ≈ S − K·e^(−rT) に近い"""
        c = call_price(s=150, k=100, t=1.0, r=0.05, sigma=0.2)
        intrinsic = 150 - 100 * math.exp(-0.05)
        assert c >= intrinsic

    def test_deep_otm(self):
        """Deep OTM のコールはほぼゼロ"""
        c = call_price(s=50, k=100, t=1.0, r=0.05, sigma=0.2)
        assert c < 0.01

    def test_at_expiry(self):
        """満期時は max(S−K, 0)"""
        assert call_price(s=110, k=100, t=0, r=0.05, sigma=0.2) == 10.0
        assert call_price(s=90, k=100, t=0, r=0.05, sigma=0.2) == 0.0

    def test_zero_volatility_itm(self):
        """σ→0 かつ ITM の場合、C → max(S − K·e^(−rT), 0)"""
        c = call_price(s=110, k=100, t=1.0, r=0.05, sigma=0.0001)
        expected = 110 - 100 * math.exp(-0.05)
        assert c == pytest.approx(expected, abs=0.01)


class TestPutPrice:
    def test_atm_known_value(self):
        p = put_price(s=100, k=100, t=1.0, r=0.05, sigma=0.2)
        assert p == pytest.approx(5.5735, abs=0.001)

    def test_deep_itm(self):
        """Deep ITM のプットは本質的価値に近い"""
        p = put_price(s=50, k=100, t=1.0, r=0.05, sigma=0.2)
        intrinsic = 100 * math.exp(-0.05) - 50
        assert p >= intrinsic

    def test_deep_otm(self):
        """Deep OTM のプットはほぼゼロ"""
        p = put_price(s=150, k=100, t=1.0, r=0.05, sigma=0.2)
        assert p < 0.1

    def test_at_expiry(self):
        """満期時は max(K−S, 0)"""
        assert put_price(s=90, k=100, t=0, r=0.05, sigma=0.2) == 10.0
        assert put_price(s=110, k=100, t=0, r=0.05, sigma=0.2) == 0.0


class TestPutCallParity:
    """プット・コール・パリティ: C − P = S − K·e^(−rT)"""

    @pytest.mark.parametrize("s,k,t,r,sigma", [
        (100, 100, 1.0, 0.05, 0.2),
        (100, 110, 0.5, 0.03, 0.3),
        (120, 100, 2.0, 0.08, 0.15),
        (80, 100, 0.25, 0.01, 0.4),
    ])
    def test_parity(self, s, k, t, r, sigma):
        c = call_price(s, k, t, r, sigma)
        p = put_price(s, k, t, r, sigma)
        parity_rhs = s - k * math.exp(-r * t)
        assert (c - p) == pytest.approx(parity_rhs, abs=1e-10)


class TestInputValidation:
    def test_negative_spot(self):
        with pytest.raises(ValueError, match="原資産価格"):
            call_price(s=-100, k=100, t=1.0, r=0.05, sigma=0.2)

    def test_negative_strike(self):
        with pytest.raises(ValueError, match="行使価格"):
            call_price(s=100, k=-100, t=1.0, r=0.05, sigma=0.2)

    def test_negative_time(self):
        with pytest.raises(ValueError, match="残存期間"):
            call_price(s=100, k=100, t=-1.0, r=0.05, sigma=0.2)

    def test_negative_volatility(self):
        with pytest.raises(ValueError, match="ボラティリティ"):
            call_price(s=100, k=100, t=1.0, r=0.05, sigma=-0.2)

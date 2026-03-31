"""グリークス計算のテスト"""

import math

import pytest

from src.greeks import delta, gamma, theta, vega, rho


# 共通パラメータ: ATM, S=100, K=100, T=1, r=0.05, σ=0.2
S, K, T, R, SIGMA = 100, 100, 1.0, 0.05, 0.2


class TestDelta:
    def test_call_delta_range(self):
        """コール Delta は 0〜1 の範囲"""
        d = delta(S, K, T, R, SIGMA, "call")
        assert 0 < d < 1

    def test_put_delta_range(self):
        """プット Delta は −1〜0 の範囲"""
        d = delta(S, K, T, R, SIGMA, "put")
        assert -1 < d < 0

    def test_call_put_delta_relation(self):
        """コール Delta − プット Delta = 1"""
        dc = delta(S, K, T, R, SIGMA, "call")
        dp = delta(S, K, T, R, SIGMA, "put")
        assert (dc - dp) == pytest.approx(1.0, abs=1e-10)

    def test_atm_call_delta_approximately_half(self):
        """ATM コール Delta ≈ 0.5（正確には r > 0 のため若干 > 0.5）"""
        d = delta(S, K, T, R, SIGMA, "call")
        assert d == pytest.approx(0.6368, abs=0.01)

    def test_deep_itm_call(self):
        """Deep ITM コール Delta → 1"""
        d = delta(200, K, T, R, SIGMA, "call")
        assert d > 0.99

    def test_at_expiry(self):
        assert delta(110, 100, 0, R, SIGMA, "call") == 1.0
        assert delta(90, 100, 0, R, SIGMA, "call") == 0.0


class TestGamma:
    def test_positive(self):
        """Gamma は常に正"""
        g = gamma(S, K, T, R, SIGMA)
        assert g > 0

    def test_atm_known_value(self):
        """ATM Gamma の近似値を検証"""
        g = gamma(S, K, T, R, SIGMA)
        assert g == pytest.approx(0.01876, abs=0.001)

    def test_deep_otm_small(self):
        """Deep OTM では Gamma は小さい"""
        g = gamma(50, K, T, R, SIGMA)
        assert g < 0.001

    def test_at_expiry(self):
        assert gamma(S, K, 0, R, SIGMA) == 0.0


class TestTheta:
    def test_call_theta_negative(self):
        """コール Theta は通常負（時間減衰）"""
        th = theta(S, K, T, R, SIGMA, "call")
        assert th < 0

    def test_at_expiry(self):
        assert theta(S, K, 0, R, SIGMA) == 0.0


class TestVega:
    def test_positive(self):
        """Vega は常に正"""
        v = vega(S, K, T, R, SIGMA)
        assert v > 0

    def test_atm_known_value(self):
        v = vega(S, K, T, R, SIGMA)
        assert v == pytest.approx(37.524, abs=0.1)

    def test_at_expiry(self):
        assert vega(S, K, 0, R, SIGMA) == 0.0


class TestRho:
    def test_call_rho_positive(self):
        """コール Rho は正（金利↑ → コール価格↑）"""
        r_val = rho(S, K, T, R, SIGMA, "call")
        assert r_val > 0

    def test_put_rho_negative(self):
        """プット Rho は負（金利↑ → プット価格↓）"""
        r_val = rho(S, K, T, R, SIGMA, "put")
        assert r_val < 0

    def test_at_expiry(self):
        assert rho(S, K, 0, R, SIGMA) == 0.0

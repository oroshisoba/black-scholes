# Black-Scholes Model — 教育用コードベース

ブラック・ショールズ式によるヨーロピアンオプション価格計算の教育用実装。

## 概要

| モジュール | 内容 |
|---|---|
| `src/black_scholes.py` | コール・プット価格計算 |
| `src/greeks.py` | Delta, Gamma, Theta, Vega, Rho |
| `src/implied_volatility.py` | Newton-Raphson 法による IV 計算 |
| `docs/index.html` | インタラクティブ可視化（ブラウザで開くだけで動作） |
| [`docs/theory.md`](docs/theory.md) | ブラック・ショールズ式の理論解説（高校生向け） |

## セットアップ

```bash
# Python 3.12 のインストール（mise 経由）
mise install

# パッケージのインストール（uv 経由）
uv sync
```

## 使用例

```python
from src.black_scholes import call_price, put_price
from src.greeks import delta, gamma, vega
from src.implied_volatility import implied_volatility

# オプション価格計算
c = call_price(s=100, k=100, t=1.0, r=0.05, sigma=0.2)
p = put_price(s=100, k=100, t=1.0, r=0.05, sigma=0.2)
print(f"コール: {c:.4f}, プット: {p:.4f}")

# グリークス
d = delta(s=100, k=100, t=1.0, r=0.05, sigma=0.2, option_type="call")
g = gamma(s=100, k=100, t=1.0, r=0.05, sigma=0.2)
v = vega(s=100, k=100, t=1.0, r=0.05, sigma=0.2)
print(f"Delta: {d:.4f}, Gamma: {g:.6f}, Vega: {v:.4f}")

# インプライド・ボラティリティ
iv = implied_volatility(market_price=10.45, s=100, k=100, t=1.0, r=0.05)
print(f"IV: {iv:.4f}")
```

## テスト

```bash
uv run pytest
```

## 可視化

`docs/index.html` をブラウザで開く。サーバー不要（CDN 経由で Chart.js・KaTeX を読み込み）。

## 前提条件

- ヨーロピアンオプション（アメリカンオプションは対象外）
- 無配当モデル
- 連続複利の無リスク金利

"""
test_indicators.py — Unit tests for the pure indicator math (no network).

These run instantly and offline because indicators.py has zero I/O — the whole
point of splitting computation from the CoinGecko layer.

    uv run pytest
"""

from indicators import compute_indicators, _rsi, _macd


def _series(start: float, step: float, n: int) -> list[float]:
    return [start + step * i for i in range(n)]


def test_needs_at_least_35_points():
    out = compute_indicators(_series(100, 1, 20))
    assert "error" in out
    assert out["points"] == 20


def test_strict_uptrend_is_bullish_and_overbought():
    out = compute_indicators(_series(100, 1.5, 60))
    assert out["macd_trend"].startswith("bullish")
    # No down days at all -> RSI saturates at 100 (Wilder, avg_loss == 0).
    assert out["rsi"] == 100.0
    assert out["rsi_signal"].startswith("overbought")


def test_strict_downtrend_is_bearish_and_oversold():
    out = compute_indicators(_series(200, -1.5, 60))
    assert out["macd_trend"].startswith("bearish")
    assert out["rsi"] == 0.0
    assert out["rsi_signal"].startswith("oversold")


def test_rsi_pure_all_gains_is_100():
    assert _rsi(_series(10, 1, 30)) == 100.0


def test_rsi_pure_all_losses_is_0():
    assert _rsi(_series(100, -1, 30)) == 0.0


def test_macd_returns_none_when_too_short():
    assert _macd(_series(100, 1, 10)) is None


def test_result_has_expected_keys():
    out = compute_indicators(_series(100, 1, 50))
    for key in ("rsi", "rsi_signal", "macd", "signal_line", "histogram",
                "macd_trend", "momentum", "crossover", "points"):
        assert key in out

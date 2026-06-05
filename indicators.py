"""
indicators.py — Technical indicators in pure Python (no dependencies, no I/O).

Deterministic math, kept deliberately apart from the network layer so it can be
unit-tested on synthetic data without ever hitting CoinGecko. This is the core
design lesson of the repo: *compute deterministically in code, let the LLM only
interpret the numbers*.

  - RSI(14) with Wilder smoothing (the classic).
  - MACD(12, 26, 9) from EMAs, with signal line + histogram.
"""


def _ema_series(values: list[float], period: int) -> list[float]:
    """Exponential moving average. Seed = SMA of the first `period` values.

    Returns a series of length len(values) - period + 1 (one value per window).
    """
    if len(values) < period:
        return []
    k = 2 / (period + 1)
    ema = sum(values[:period]) / period  # seed
    out = [ema]
    for v in values[period:]:
        ema = v * k + ema * (1 - k)
        out.append(ema)
    return out


def _rsi(values: list[float], period: int = 14) -> float | None:
    """RSI with Wilder smoothing. <30 oversold, >70 overbought."""
    if len(values) < period + 1:
        return None
    deltas = [values[i] - values[i - 1] for i in range(1, len(values))]
    gains = [max(d, 0.0) for d in deltas]
    losses = [max(-d, 0.0) for d in deltas]
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for i in range(period, len(deltas)):  # Wilder smoothing
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100 - 100 / (1 + rs)


def _macd(values: list[float], fast: int = 12, slow: int = 26, signal: int = 9) -> dict | None:
    """MACD line (EMA_fast - EMA_slow), signal line (EMA of MACD), histogram."""
    if len(values) < slow + signal:
        return None
    ema_fast = _ema_series(values, fast)
    ema_slow = _ema_series(values, slow)
    length = len(ema_slow)  # align on the slower (shorter) EMA series
    macd_line = [f - s for f, s in zip(ema_fast[-length:], ema_slow)]
    signal_line = _ema_series(macd_line, signal)
    ls = len(signal_line)
    hist = [m - s for m, s in zip(macd_line[-ls:], signal_line)]
    return {
        "macd": macd_line[-1],
        "signal": signal_line[-1],
        "hist": hist[-1],
        "prev_hist": hist[-2] if len(hist) >= 2 else None,
    }


def compute_indicators(closes: list[float]) -> dict:
    """Daily close series -> RSI + MACD + human-readable signals.

    Pure function (no I/O) so it is trivially unit-testable on synthetic data.
    Needs >= 35 points for a reliable MACD signal line (26 + 9).
    """
    if len(closes) < 35:
        return {"error": "not enough data for indicators", "points": len(closes)}

    rsi = _rsi(closes)
    if rsi is None or (m := _macd(closes)) is None:
        return {"error": "indicator computation failed", "points": len(closes)}

    rsi_signal = (
        "oversold (often bullish)" if rsi < 30
        else "overbought (often bearish)" if rsi > 70
        else "neutral"
    )

    # Direction = sign of the MACD line (fast EMA vs slow EMA = trend momentum).
    macd_trend = "bullish (MACD above zero)" if m["macd"] > 0 else "bearish (MACD below zero)"
    # Histogram = MACD vs signal -> is the move strengthening or weakening?
    hist = m["hist"] + 0.0  # normalize -0.0 -> 0.0
    momentum = "strengthening" if hist > 0 else "weakening" if hist < 0 else "flat"
    crossover = "none"
    if m["prev_hist"] is not None:
        if m["prev_hist"] <= 0 < hist:
            crossover = "BULLISH crossover (just now)"
        elif m["prev_hist"] >= 0 > hist:
            crossover = "BEARISH crossover (just now)"

    return {
        "points": len(closes),
        "rsi": round(rsi, 1),
        "rsi_signal": rsi_signal,
        "macd": round(m["macd"], 6),
        "signal_line": round(m["signal"], 6),
        "histogram": round(hist, 6),
        "macd_trend": macd_trend,
        "momentum": momentum,
        "crossover": crossover,
    }

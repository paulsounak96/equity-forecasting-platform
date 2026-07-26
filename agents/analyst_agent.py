"""Analyst Agent — research analyst assistant that reasons about forecasts.

Section 20:
The agent:
- Queries system tools
- Reasons about coverage
- Selects explanation depth
- Communicates uncertainty

It does NOT:
- Retrain models
- Scrape data
- Override predictions
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from agents.tools.mcp_tools import (
    get_market_features,
    get_reddit_signals,
    get_news_signals,
    get_fundamental_signals,
    get_filing_signals,
    get_signal_coverage,
    run_baseline_forecast,
    run_augmented_forecast,
    compare_forecasts,
)


@dataclass
class AnalystResponse:
    """Structured response from the analyst agent."""
    ticker: str
    summary: str
    forecast_direction: str  # "up", "down", "uncertain"
    confidence: str  # "high", "medium", "low"
    key_drivers: list[str]
    risks: list[str]
    coverage_assessment: str
    recommendation: str  # "use_augmented", "use_baseline", "insufficient_data"


def analyze_ticker(ticker: str) -> AnalystResponse:
    """Run full analyst workflow for a ticker.

    Workflow:
    1. Get market features and assess quality
    2. Get alternative data signals and coverage
    3. Run baseline forecast
    4. If coverage is sufficient, run augmented forecast
    5. Compare and reason about which to trust
    6. Generate explanation
    """
    # Step 1: Market features
    market_result = get_market_features(ticker)
    if not market_result["success"]:
        return AnalystResponse(
            ticker=ticker,
            summary=f"Unable to analyze {ticker}: market data unavailable.",
            forecast_direction="uncertain",
            confidence="low",
            key_drivers=[],
            risks=["Market data fetch failed"],
            coverage_assessment="No market data available",
            recommendation="insufficient_data",
        )

    # Step 2: Coverage check
    coverage = get_signal_coverage(ticker)

    # Step 3: Baseline
    baseline = run_baseline_forecast(ticker)

    # Step 4: Augmented (if coverage sufficient)
    augmented = None
    if coverage["overall_coverage"] >= 0.3:
        augmented = run_augmented_forecast(ticker)

    # Step 5: Compare
    comparison = compare_forecasts(baseline, augmented)

    # Step 6: Reason and respond
    direction = baseline["direction"]
    confidence = "medium"
    recommendation = "use_baseline"

    if augmented and comparison["delta_significant"]:
        direction = augmented["direction"]
        confidence = "medium" if coverage["overall_coverage"] < 0.7 else "high"
        recommendation = "use_augmented"
    elif not augmented:
        confidence = "low"

    key_drivers = comparison.get("key_drivers", [])
    risks = []
    if coverage["overall_coverage"] < 0.5:
        risks.append("Low alternative data coverage — forecast relies heavily on market technicals")
    if comparison.get("models_disagree"):
        risks.append("Baseline and augmented models disagree — higher uncertainty")

    summary = _build_summary(ticker, direction, confidence, comparison, coverage)

    return AnalystResponse(
        ticker=ticker,
        summary=summary,
        forecast_direction=direction,
        confidence=confidence,
        key_drivers=key_drivers,
        risks=risks,
        coverage_assessment=f"{coverage['overall_coverage']:.0%} signal coverage ({coverage['sources_available']}/4 sources)",
        recommendation=recommendation,
    )


def _build_summary(
    ticker: str,
    direction: str,
    confidence: str,
    comparison: dict,
    coverage: dict,
) -> str:
    """Build human-readable analyst summary."""
    delta = comparison.get("probability_delta", 0)
    parts = [
        f"**{ticker}** — Forecast: {direction.upper()} (confidence: {confidence})",
        f"",
        f"Signal coverage: {coverage['overall_coverage']:.0%} "
        f"({coverage['sources_available']}/4 data sources active).",
    ]

    if delta and abs(delta) > 0.02:
        parts.append(
            f"Alternative data shifts probability by {delta:+.1%} "
            f"{'toward bullish' if delta > 0 else 'toward bearish'}."
        )
    elif delta is not None:
        parts.append("Alternative data has minimal impact on this forecast.")

    if comparison.get("key_drivers"):
        parts.append(f"Key drivers: {', '.join(comparison['key_drivers'][:3])}")

    return "\n".join(parts)


# ── Chat Q&A Agent ───────────────────────────────────────────────────────────

def answer_question(question: str, context: dict) -> str:
    """Answer a question about forecast results using rule-based reasoning.

    The agent inspects the pipeline context (ingestion results, model outputs,
    features, explanations) and returns a structured answer. This is a
    deterministic agent — it does not hallucinate.

    Args:
        question: User's natural language question.
        context: Dict containing pipeline results (stored in session_state).

    Returns:
        Markdown-formatted answer string.
    """
    q = question.lower().strip()
    ticker = context.get("ticker", "Unknown")

    # ── Best model / model comparison ────────────────────────────────────
    if any(kw in q for kw in ["best model", "which model", "model perform", "model rank",
                                "compare model", "most accurate", "winner"]):
        return _answer_best_model(context)

    # ── Forecast / prediction / price ────────────────────────────────────
    if any(kw in q for kw in ["forecast", "predict", "price", "trajectory",
                                "next day", "next week", "close"]):
        return _answer_forecast(context)

    # ── Data sources / what was scraped ──────────────────────────────────
    if any(kw in q for kw in ["data", "source", "scrape", "ingest", "where",
                                "reddit", "news", "finviz", "sec", "edgar"]):
        return _answer_sources(context)

    # ── Why / explain / reason ───────────────────────────────────────────
    if any(kw in q for kw in ["why", "explain", "reason", "driver", "contributor",
                                "what cause", "what drove"]):
        return _answer_explanation(context)

    # ── Confidence / coverage / quality ──────────────────────────────────
    if any(kw in q for kw in ["confidence", "coverage", "quality", "reliab",
                                "trust", "how good", "how sure"]):
        return _answer_confidence(context)

    # ── Alternative data impact ──────────────────────────────────────────
    if any(kw in q for kw in ["help", "alternative", "alt data", "augment",
                                "improve", "delta", "difference", "impact"]):
        return _answer_alt_data_impact(context)

    # ── Risk ─────────────────────────────────────────────────────────────
    if any(kw in q for kw in ["risk", "concern", "worry", "downside", "danger",
                                "degraded", "missing"]):
        return _answer_risks(context)

    # ── Full analysis (default) ──────────────────────────────────────────
    return _answer_full_summary(context)


def _answer_best_model(ctx: dict) -> str:
    models = ctx.get("value_forecast_models", [])
    if not models:
        return "No forecast models were run. Insufficient price history."

    # Rank by baseline RMSE (lower is better)
    ranked = sorted(
        [m for m in models if m.get("baseline_rmse") is not None],
        key=lambda m: m["baseline_rmse"],
    )
    if not ranked:
        return "Model metrics are not available for comparison."

    best = ranked[0]
    lines = [
        f"**Best model by RMSE: {best['name']}** (baseline RMSE: ${best['baseline_rmse']:.4f})",
        "",
        "**Full ranking (lower RMSE = better):**",
        "",
        "| Rank | Model | Baseline RMSE | Augmented RMSE | Δ Pred |",
        "|------|-------|--------------|----------------|--------|",
    ]
    for i, m in enumerate(ranked, 1):
        aug_rmse = f"${m['augmented_rmse']:.4f}" if m.get("augmented_rmse") else "—"
        delta = f"${m['delta_pred']:+.2f}" if m.get("delta_pred") is not None else "—"
        lines.append(f"| {i} | {m['name']} | ${m['baseline_rmse']:.4f} | {aug_rmse} | {delta} |")

    # Compare baseline vs augmented for best model
    if best.get("augmented_rmse") is not None and best.get("baseline_rmse") is not None:
        if best["augmented_rmse"] < best["baseline_rmse"]:
            lines.append(f"\nAlternative data **improved** {best['name']} (lower augmented RMSE).")
        elif best["augmented_rmse"] > best["baseline_rmse"]:
            lines.append(f"\nAlternative data **did not help** {best['name']} (higher augmented RMSE).")
        else:
            lines.append(f"\nAlternative data had **no impact** on {best['name']}.")

    return "\n".join(lines)


def _answer_forecast(ctx: dict) -> str:
    ticker = ctx.get("ticker", "")
    baseline_dir = ctx.get("baseline_dir", "uncertain")
    augmented_dir = ctx.get("augmented_dir")
    baseline_prob = ctx.get("baseline_prob", 0.5)
    augmented_prob = ctx.get("augmented_prob")
    models = ctx.get("value_forecast_models", [])

    lines = [f"**{ticker} Forecast Summary:**", ""]

    # Direction forecast
    lines.append(f"- Direction (baseline): **{baseline_dir.upper()}** (P(up) = {baseline_prob:.1%})")
    if augmented_prob is not None:
        lines.append(f"- Direction (augmented): **{augmented_dir.upper()}** (P(up) = {augmented_prob:.1%})")
        delta = augmented_prob - baseline_prob
        lines.append(f"- Alt data shifts probability by **{delta:+.2%}**")

    # Value predictions
    if models:
        lines.append("")
        lines.append("**Price predictions (next-day):**")
        for m in models:
            if m.get("baseline_pred") is not None:
                aug_str = f", augmented: ${m['augmented_pred']:.2f}" if m.get("augmented_pred") else ""
                lines.append(f"- {m['name']}: baseline: ${m['baseline_pred']:.2f}{aug_str}")

        # Trajectories
        has_traj = any(m.get("baseline_trajectory") for m in models)
        if has_traj:
            horizon = max(len(m.get("baseline_trajectory", [])) for m in models)
            lines.append(f"\nMulti-day trajectories extend **{horizon} trading days** forward. "
                        "See the trajectory chart above for visual comparison.")

    return "\n".join(lines)


def _answer_sources(ctx: dict) -> str:
    sources = ctx.get("sources", {})
    if not sources:
        return "No ingestion data available. Run the pipeline first."

    lines = ["**Data Sources Used:**", ""]
    for name, info in sources.items():
        status = "✅" if info.get("success") else "⚠️"
        items = info.get("items", 0)
        source = info.get("source", "unknown")
        lines.append(f"{status} **{name}**: {items} items (source: {source})")

    available = sum(1 for s in sources.values() if s.get("success"))
    lines.append(f"\n**{available}/{len(sources)}** sources active.")
    return "\n".join(lines)


def _answer_explanation(ctx: dict) -> str:
    explanation = ctx.get("explanation")
    if not explanation:
        return "No explanation data available. Run the pipeline first."

    lines = [f"**{explanation.get('delta_interpretation', 'No interpretation available.')}**", ""]

    contributors = explanation.get("top_contributors", [])
    if contributors:
        lines.append("**Top signal contributors:**")
        for c in contributors[:6]:
            icon = "🟢" if c.get("direction") == "bullish" else "🔴"
            val = f"{c['value']:.4f}" if c.get("value") is not None else "—"
            lines.append(f"{icon} **{c['feature_name']}** ({c['source']}): "
                        f"value={val}, contribution={c['contribution']:+.4f}")

    return "\n".join(lines)


def _answer_confidence(ctx: dict) -> str:
    coverage = ctx.get("coverage", {})
    overall = ctx.get("overall_confidence", 0)
    degraded = ctx.get("degraded_reasons", [])

    lines = [f"**Overall Confidence: {overall:.2f}**", ""]

    if coverage:
        lines.append("**Per-source coverage:**")
        for source, value in coverage.items():
            lines.append(f"- {source}: {value:.0%}")

    if degraded:
        lines.append(f"\n⚠️ **Degraded mode**: {', '.join(degraded)}")
    else:
        lines.append("\n✅ All systems nominal.")

    return "\n".join(lines)


def _answer_alt_data_impact(ctx: dict) -> str:
    baseline_prob = ctx.get("baseline_prob", 0.5)
    augmented_prob = ctx.get("augmented_prob")
    models = ctx.get("value_forecast_models", [])

    lines = ["**Alternative Data Impact Analysis:**", ""]

    if augmented_prob is not None:
        delta = augmented_prob - baseline_prob
        if abs(delta) > 0.05:
            lines.append(f"Alt data has a **significant** impact: {delta:+.2%} shift in P(up).")
        elif abs(delta) > 0.02:
            lines.append(f"Alt data has a **moderate** impact: {delta:+.2%} shift in P(up).")
        else:
            lines.append(f"Alt data has **minimal** impact: {delta:+.2%} shift in P(up).")
    else:
        lines.append("Augmented forecast was not available (insufficient alt data).")

    # Compare value forecast RMSE
    if models:
        lines.append("")
        improved = 0
        for m in models:
            b_rmse = m.get("baseline_rmse")
            a_rmse = m.get("augmented_rmse")
            if b_rmse and a_rmse:
                if a_rmse < b_rmse:
                    improved += 1
                    lines.append(f"- {m['name']}: augmented RMSE **better** ({a_rmse:.4f} < {b_rmse:.4f})")
                elif a_rmse > b_rmse:
                    lines.append(f"- {m['name']}: augmented RMSE **worse** ({a_rmse:.4f} > {b_rmse:.4f})")
                else:
                    lines.append(f"- {m['name']}: no difference")

        lines.append(f"\nAlt data improved **{improved}/{len(models)}** models by RMSE.")

    return "\n".join(lines)


def _answer_risks(ctx: dict) -> str:
    degraded = ctx.get("degraded_reasons", [])
    sources = ctx.get("sources", {})

    lines = ["**Risk Assessment:**", ""]

    if degraded:
        lines.append(f"⚠️ System is in **degraded mode**: {', '.join(degraded)}")
    else:
        lines.append("✅ No degraded mode triggered.")

    failed_sources = [n for n, s in sources.items() if not s.get("success")]
    if failed_sources:
        lines.append(f"\n⚠️ **Failed sources**: {', '.join(failed_sources)}")
        lines.append("The pipeline continued with available sources, but these missing signals "
                     "reduce forecast confidence.")

    lines.append("\n**General risks:**")
    lines.append("- Alt features are point-in-time snapshots (not historical series yet)")
    lines.append("- Reddit sentiment is noisy and meme-driven")
    lines.append("- Finviz fundamentals may be stale for after-hours events")
    lines.append("- SEC filings lag real events by days to weeks")

    return "\n".join(lines)


def _answer_full_summary(ctx: dict) -> str:
    ticker = ctx.get("ticker", "Unknown")
    baseline_dir = ctx.get("baseline_dir", "uncertain")
    baseline_prob = ctx.get("baseline_prob", 0.5)
    augmented_prob = ctx.get("augmented_prob")
    overall = ctx.get("overall_confidence", 0)
    sources = ctx.get("sources", {})
    models = ctx.get("value_forecast_models", [])

    lines = [f"**{ticker} — Full Analyst Summary**", ""]

    # Direction
    lines.append(f"**Direction forecast:** {baseline_dir.upper()} (P(up) = {baseline_prob:.1%})")
    if augmented_prob is not None:
        delta = augmented_prob - baseline_prob
        lines.append(f"Alt data shifts forecast by {delta:+.2%}.")
    lines.append(f"**Signal coverage:** {overall:.0%}")

    # Sources
    available = sum(1 for s in sources.values() if s.get("success"))
    lines.append(f"**Data sources:** {available}/{len(sources)} active")

    # Best model
    if models:
        ranked = sorted(
            [m for m in models if m.get("baseline_rmse")],
            key=lambda m: m["baseline_rmse"],
        )
        if ranked:
            lines.append(f"**Best model:** {ranked[0]['name']} (RMSE: ${ranked[0]['baseline_rmse']:.4f})")

    lines.append("\nAsk me about: _best model, data sources, confidence, risks, "
                "alt data impact, explanation, forecast details_")

    return "\n".join(lines)

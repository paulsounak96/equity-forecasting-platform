"""LLM-powered chat for the analyst agent.

If an OpenAI API key is provided, uses GPT to answer questions about
the pipeline results (RAG-style: results are injected as context).
If no key is provided, falls back to the keyword-based agent.

Supported providers:
- OpenAI (gpt-4o-mini) — set OPENAI_API_KEY or pass via UI
"""
from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


def _build_system_prompt() -> str:
    return (
        "You are an equity research analyst assistant. You have access to the "
        "results of an alternative-data-driven forecasting pipeline that ingests "
        "data from Reddit, Yahoo Finance News, Finviz, and SEC EDGAR to forecast "
        "stock prices.\n\n"
        "Your role:\n"
        "- Answer questions about the pipeline results honestly\n"
        "- Explain which model performed best and why\n"
        "- Discuss whether alternative data helped or not\n"
        "- Highlight risks, data quality issues, and degraded modes\n"
        "- Never fabricate numbers — only reference data provided in the context\n"
        "- If you don't know something, say so\n\n"
        "Always be concise and use markdown formatting."
    )


def _build_context_message(context: dict) -> str:
    """Serialize pipeline results into a context document for the LLM."""
    parts = []

    parts.append(f"## Pipeline Results for {context.get('ticker', 'Unknown')}")
    parts.append(f"Company: {context.get('company', 'Unknown')}")
    parts.append(f"Effective Date: {context.get('effective_date', 'Unknown')}")
    parts.append("")

    # Direction forecast
    parts.append("## Direction Forecast")
    parts.append(f"- Baseline direction: {context.get('baseline_dir', 'N/A')} "
                 f"(P(up) = {context.get('baseline_prob', 0.5):.1%})")
    if context.get("augmented_prob") is not None:
        parts.append(f"- Augmented direction: {context.get('augmented_dir', 'N/A')} "
                     f"(P(up) = {context['augmented_prob']:.1%})")
        delta = context["augmented_prob"] - context.get("baseline_prob", 0.5)
        parts.append(f"- Alt data impact: {delta:+.2%}")
    parts.append("")

    # Model performance
    models = context.get("value_forecast_models", [])
    if models:
        parts.append("## Value Forecast Models (ranked by baseline RMSE)")
        ranked = sorted(
            [m for m in models if m.get("baseline_rmse") is not None],
            key=lambda m: m["baseline_rmse"],
        )
        for i, m in enumerate(ranked, 1):
            parts.append(
                f"{i}. **{m['name']}**: baseline RMSE=${m['baseline_rmse']:.4f}, "
                f"augmented RMSE=${m.get('augmented_rmse', 'N/A')}, "
                f"baseline pred=${m.get('baseline_pred', 'N/A')}, "
                f"augmented pred=${m.get('augmented_pred', 'N/A')}, "
                f"delta=${m.get('delta_pred', 0):+.2f}"
            )
            if m.get("baseline_trajectory"):
                parts.append(f"   7-day baseline trajectory: {[round(x, 2) for x in m['baseline_trajectory']]}")
            if m.get("augmented_trajectory"):
                parts.append(f"   7-day augmented trajectory: {[round(x, 2) for x in m['augmented_trajectory']]}")
        parts.append("")

    # Data sources
    sources = context.get("sources", {})
    if sources:
        parts.append("## Data Sources")
        for name, info in sources.items():
            status = "Active" if info.get("success") else "Failed/Unavailable"
            parts.append(f"- {name}: {status}, {info.get('items', 0)} items (source: {info.get('source', 'unknown')})")
        parts.append("")

    # Coverage
    coverage = context.get("coverage", {})
    if coverage:
        parts.append("## Signal Coverage")
        for source, value in coverage.items():
            parts.append(f"- {source}: {value:.0%}")
        parts.append(f"- Overall confidence: {context.get('overall_confidence', 0):.2f}")
        parts.append("")

    # Degraded mode
    degraded = context.get("degraded_reasons", [])
    if degraded:
        parts.append(f"## Degraded Mode Active")
        parts.append(f"Reasons: {', '.join(degraded)}")
        parts.append("")

    # Explanation
    expl = context.get("explanation", {})
    if expl:
        parts.append("## Explanation")
        parts.append(f"- {expl.get('delta_interpretation', 'N/A')}")
        parts.append(f"- Coverage condition: {expl.get('coverage_condition', 'N/A')}")
        parts.append(f"- Confidence: {expl.get('confidence_score', 0):.2f}")
        contributors = expl.get("top_contributors", [])
        if contributors:
            parts.append("- Top contributors:")
            for c in contributors[:6]:
                parts.append(
                    f"  - {c['feature_name']} ({c['source']}): "
                    f"value={c.get('value', 'N/A')}, "
                    f"contribution={c.get('contribution', 0):+.4f}, "
                    f"direction={c.get('direction', 'N/A')}"
                )

    return "\n".join(parts)


def chat_with_llm(
    question: str,
    context: dict,
    api_key: str,
    chat_history: list[dict] | None = None,
) -> str:
    """Send a question to the LLM with pipeline context.

    Args:
        question: User's question.
        context: Pipeline results dict.
        api_key: OpenAI API key.
        chat_history: Previous messages in the conversation.

    Returns:
        LLM response string (markdown).
    """
    try:
        from openai import OpenAI
    except ImportError:
        return (
            "⚠️ `openai` package is not installed. "
            "Install it with: `pip install openai`\n\n"
            "Falling back to keyword-based answers."
        )

    try:
        client = OpenAI(api_key=api_key)

        messages = [
            {"role": "system", "content": _build_system_prompt()},
            {"role": "system", "content": f"Here are the pipeline results to reference:\n\n{_build_context_message(context)}"},
        ]

        # Add chat history (last 10 messages to stay within context window)
        if chat_history:
            for msg in chat_history[-10:]:
                messages.append({"role": msg["role"], "content": msg["content"]})

        # Add current question
        messages.append({"role": "user", "content": question})

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            max_tokens=1000,
            temperature=0.3,
        )

        return response.choices[0].message.content

    except Exception as e:
        error_msg = str(e)
        if "authentication" in error_msg.lower() or "api key" in error_msg.lower():
            return "❌ Invalid API key. Please check your OpenAI API key and try again."
        elif "rate limit" in error_msg.lower():
            return "⚠️ Rate limit exceeded. Please wait a moment and try again."
        else:
            logger.error(f"LLM chat failed: {e}")
            return f"⚠️ LLM error: {error_msg}\n\nFalling back to keyword-based answers."


def is_openai_available() -> bool:
    """Check if the openai package is installed."""
    try:
        import openai  # noqa: F401
        return True
    except ImportError:
        return False

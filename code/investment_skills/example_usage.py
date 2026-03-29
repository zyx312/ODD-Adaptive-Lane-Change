"""
Example usage of the Investment Skills multi-agent trading framework.

This demonstrates how to use the TradingAgentsGraph to analyze a stock
using multiple specialized LLM agents that simulate a trading firm.

Reference: https://github.com/TauricResearch/TradingAgents

DISCLAIMER: This framework is for research and educational purposes only.
It is NOT intended as financial, investment, or trading advice.
"""

from code.investment_skills.graph.trading_graph import TradingAgentsGraph
from code.investment_skills.default_config import DEFAULT_CONFIG


def main():
    # --- Option 1: Use default config (OpenAI) ---
    config = DEFAULT_CONFIG.copy()
    config["llm_provider"] = "openai"
    config["deep_think_llm"] = "gpt-4o"
    config["quick_think_llm"] = "gpt-4o-mini"

    # --- Option 2: Use Anthropic Claude ---
    # config["llm_provider"] = "anthropic"
    # config["deep_think_llm"] = "claude-sonnet-4-20250514"
    # config["quick_think_llm"] = "claude-haiku-4-20250414"

    # --- Option 3: Use Google Gemini ---
    # config["llm_provider"] = "google"
    # config["deep_think_llm"] = "gemini-2.0-flash"
    # config["quick_think_llm"] = "gemini-2.0-flash"

    # Initialize the trading agents graph
    graph = TradingAgentsGraph(
        selected_analysts=["market", "social", "news", "fundamentals"],
        debug=True,
        config=config,
    )

    # Run analysis for a specific company and date
    company = "AAPL"
    trade_date = "2026-03-29"

    print(f"Analyzing {company} for {trade_date}...")
    print("=" * 60)

    final_state, signal = graph.propagate(company, trade_date)

    print("\n" + "=" * 60)
    print(f"Trading Signal: {signal}")
    print("=" * 60)
    print("\nFull Decision:")
    print(final_state.get("final_trade_decision", "No decision generated"))

    # After real market results come in, update agent memory
    # graph.reflect_and_remember("AAPL", "Stock rose 3%", 0.03)


if __name__ == "__main__":
    main()

"""
TradingAgentsGraph - Main orchestrator for multi-agent trading analysis.

This module implements the core graph that coordinates all trading agents:
analysts, researchers, trader, risk managers, and portfolio manager.

Inspired by TauricResearch/TradingAgents.
Reference: https://github.com/TauricResearch/TradingAgents
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END

from code.investment_skills.default_config import DEFAULT_CONFIG
from code.investment_skills.dataflows.memory import AgentMemory

# Agent creators
from code.investment_skills.agents.analysts.market_analyst import create_market_analyst
from code.investment_skills.agents.analysts.social_media_analyst import (
    create_social_media_analyst,
)
from code.investment_skills.agents.analysts.news_analyst import create_news_analyst
from code.investment_skills.agents.analysts.fundamentals_analyst import (
    create_fundamentals_analyst,
)
from code.investment_skills.agents.researchers.bull_researcher import (
    create_bull_researcher,
)
from code.investment_skills.agents.researchers.bear_researcher import (
    create_bear_researcher,
)
from code.investment_skills.agents.trader.trader import create_trader
from code.investment_skills.agents.risk_mgmt.aggressive_debator import (
    create_aggressive_debator,
)
from code.investment_skills.agents.risk_mgmt.conservative_debator import (
    create_conservative_debator,
)
from code.investment_skills.agents.risk_mgmt.neutral_debator import (
    create_neutral_debator,
)
from code.investment_skills.agents.managers.portfolio_manager import (
    create_portfolio_manager,
)


def _create_llm(provider: str, model: str, **kwargs):
    """Create an LLM client based on the provider configuration."""
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, **kwargs)
    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, **kwargs)
    elif provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model, **kwargs)
    else:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, base_url=kwargs.get("base_url"), **kwargs)


class TradingAgentsGraph:
    """Orchestrates a multi-agent trading analysis pipeline.

    The graph coordinates:
    1. Analyst phase: Market, Social, News, Fundamentals analysts run in parallel
    2. Research phase: Bull and Bear researchers debate analyst findings
    3. Trading phase: Trader synthesizes research into a trade proposal
    4. Risk phase: Aggressive, Conservative, Neutral risk analysts debate
    5. Decision phase: Portfolio Manager makes the final call

    Args:
        selected_analysts: List of analyst types to include.
            Options: "market", "social", "news", "fundamentals"
        debug: Enable debug mode with tracing
        config: Configuration dict (defaults to DEFAULT_CONFIG)
    """

    def __init__(
        self,
        selected_analysts: list[str] | None = None,
        debug: bool = False,
        config: dict | None = None,
    ):
        self.config = config or DEFAULT_CONFIG
        self.debug = debug
        self.selected_analysts = selected_analysts or [
            "market",
            "social",
            "news",
            "fundamentals",
        ]

        # Create results directory
        self.results_dir = Path(self.config["results_dir"])
        self.results_dir.mkdir(parents=True, exist_ok=True)

        # Initialize LLM clients
        provider = self.config["llm_provider"]
        self.deep_llm = _create_llm(provider, self.config["deep_think_llm"])
        self.quick_llm = _create_llm(provider, self.config["quick_think_llm"])

        # Initialize memory systems for each agent persona
        memory_dir = str(self.results_dir / "memory")
        self.memories = {
            "bull": AgentMemory("bull_researcher", memory_dir),
            "bear": AgentMemory("bear_researcher", memory_dir),
            "trader": AgentMemory("trader", memory_dir),
            "judge": AgentMemory("investment_judge", memory_dir),
            "portfolio": AgentMemory("portfolio_manager", memory_dir),
        }

        # Build the graph
        self.graph = self._build_graph()

        # State tracking
        self.current_state = None
        self.current_ticker = None

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph state graph for the trading pipeline."""
        from typing import Annotated, TypedDict
        from langgraph.graph import add_messages

        class TradingState(TypedDict):
            messages: Annotated[list, add_messages]
            company_of_interest: str
            trade_date: str
            market_report: str
            sentiment_report: str
            news_report: str
            fundamentals_report: str
            investment_debate_state: dict
            investment_plan: str
            trader_investment_plan: str
            risk_debate_state: dict
            final_trade_decision: str
            sender: str

        graph = StateGraph(TradingState)

        # Create agent nodes
        market_analyst = create_market_analyst(self.quick_llm)
        social_analyst = create_social_media_analyst(self.quick_llm)
        news_analyst = create_news_analyst(self.quick_llm)
        fundamentals_analyst = create_fundamentals_analyst(self.quick_llm)

        bull_researcher = create_bull_researcher(
            self.deep_llm, self.memories["bull"]
        )
        bear_researcher = create_bear_researcher(
            self.deep_llm, self.memories["bear"]
        )

        trader = create_trader(self.deep_llm, self.memories["trader"])

        aggressive = create_aggressive_debator(self.deep_llm)
        conservative = create_conservative_debator(self.deep_llm)
        neutral = create_neutral_debator(self.deep_llm)

        portfolio_mgr = create_portfolio_manager(
            self.deep_llm, self.memories["portfolio"]
        )

        # Add analyst nodes
        analyst_map = {
            "market": ("market_analyst", market_analyst),
            "social": ("social_analyst", social_analyst),
            "news": ("news_analyst", news_analyst),
            "fundamentals": ("fundamentals_analyst", fundamentals_analyst),
        }

        for key in self.selected_analysts:
            if key in analyst_map:
                name, node = analyst_map[key]
                graph.add_node(name, node)

        # Add research, trading, risk, and decision nodes
        graph.add_node("bull_researcher", bull_researcher)
        graph.add_node("bear_researcher", bear_researcher)
        graph.add_node("research_synthesizer", self._create_research_synthesizer())
        graph.add_node("trader", trader)
        graph.add_node("aggressive_risk", aggressive)
        graph.add_node("conservative_risk", conservative)
        graph.add_node("neutral_risk", neutral)
        graph.add_node("portfolio_manager", portfolio_mgr)

        # Wire analyst nodes -> research phase
        for key in self.selected_analysts:
            if key in analyst_map:
                name, _ = analyst_map[key]
                graph.add_edge("__start__", name)
                graph.add_edge(name, "bull_researcher")

        # Research debate flow
        graph.add_edge("bull_researcher", "bear_researcher")
        graph.add_edge("bear_researcher", "research_synthesizer")

        # Synthesizer -> Trader
        graph.add_edge("research_synthesizer", "trader")

        # Trader -> Risk debate
        graph.add_edge("trader", "aggressive_risk")
        graph.add_edge("trader", "conservative_risk")
        graph.add_edge("trader", "neutral_risk")

        # Risk debate -> Portfolio Manager
        graph.add_edge("aggressive_risk", "portfolio_manager")
        graph.add_edge("conservative_risk", "portfolio_manager")
        graph.add_edge("neutral_risk", "portfolio_manager")

        # Portfolio Manager -> End
        graph.add_edge("portfolio_manager", END)

        return graph.compile()

    def _create_research_synthesizer(self):
        """Create a node that synthesizes the bull/bear debate into an investment plan."""

        def synthesizer(state):
            debate = state.get("investment_debate_state", {})
            history = debate.get("history", "No debate history available.")

            prompt = (
                f"Based on the following bull vs bear debate, synthesize a balanced "
                f"investment plan that considers both perspectives:\n\n{history}\n\n"
                f"Provide a clear, actionable investment plan."
            )

            response = self.deep_llm.invoke(prompt)

            return {"investment_plan": response.content}

        return synthesizer

    def propagate(self, company_name: str, trade_date: str) -> tuple[dict, str]:
        """Execute the full trading analysis pipeline.

        Args:
            company_name: Company ticker or name to analyze (e.g., 'AAPL')
            trade_date: Date for analysis (YYYY-MM-DD format)

        Returns:
            Tuple of (final_state_dict, processed_signal_string)
        """
        self.current_ticker = company_name

        initial_state = {
            "messages": [
                HumanMessage(
                    content=f"Analyze {company_name} for trading on {trade_date}"
                )
            ],
            "company_of_interest": company_name,
            "trade_date": trade_date,
            "market_report": "",
            "sentiment_report": "",
            "news_report": "",
            "fundamentals_report": "",
            "investment_debate_state": {
                "history": "",
                "bull_history": "",
                "bear_history": "",
                "current_response": "",
                "count": 0,
            },
            "investment_plan": "",
            "trader_investment_plan": "",
            "risk_debate_state": {
                "history": "",
                "aggressive_history": "",
                "conservative_history": "",
                "neutral_history": "",
                "latest_speaker": "",
                "current_aggressive_response": "",
                "current_conservative_response": "",
                "current_neutral_response": "",
                "count": 0,
            },
            "final_trade_decision": "",
            "sender": "",
        }

        if self.debug:
            for step in self.graph.stream(initial_state):
                print(f"Step: {step}")
            final_state = step
        else:
            final_state = self.graph.invoke(initial_state)

        self.current_state = final_state

        # Save results
        self._save_results(company_name, trade_date, final_state)

        # Process signal
        signal = self.process_signal(final_state.get("final_trade_decision", ""))

        return final_state, signal

    def process_signal(self, decision: str) -> str:
        """Extract the core trading signal from the full decision text.

        Args:
            decision: Full text of the portfolio manager's decision

        Returns:
            One of: "BUY", "SELL", "HOLD", "OVERWEIGHT", "UNDERWEIGHT", or "UNKNOWN"
        """
        decision_upper = decision.upper()
        for signal in ["BUY", "SELL", "OVERWEIGHT", "UNDERWEIGHT", "HOLD"]:
            if signal in decision_upper:
                return signal
        return "UNKNOWN"

    def reflect_and_remember(
        self, ticker: str, outcome: str, actual_return: float = 0.0
    ):
        """Update agent memories based on actual trading outcomes.

        Args:
            ticker: The ticker that was analyzed
            outcome: Description of what actually happened
            actual_return: The actual return achieved
        """
        if self.current_state is None:
            return

        state = self.current_state
        situation = (
            f"Ticker: {ticker}\n"
            f"Market: {state.get('market_report', '')[:200]}\n"
            f"Decision: {state.get('final_trade_decision', '')[:200]}"
        )

        reflection = (
            f"Outcome: {outcome}. Return: {actual_return:.2%}. "
            f"Original decision: {state.get('final_trade_decision', '')[:300]}"
        )

        for memory in self.memories.values():
            memory.add_memory(situation, reflection, outcome)

    def _save_results(self, ticker: str, trade_date: str, state: dict):
        """Save analysis results to JSON file."""
        results_path = self.results_dir / ticker
        results_path.mkdir(parents=True, exist_ok=True)

        # Filter out non-serializable items
        save_state = {}
        for key, value in state.items():
            if key == "messages":
                save_state[key] = [str(m) for m in value]
            elif isinstance(value, (str, int, float, bool, dict, list)):
                save_state[key] = value

        filename = f"{trade_date}_{datetime.now().strftime('%H%M%S')}.json"
        with open(results_path / filename, "w") as f:
            json.dump(save_state, f, indent=2, default=str)

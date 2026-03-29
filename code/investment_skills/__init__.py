"""
Investment Skills Module - Multi-Agent LLM Trading Analysis Framework

Inspired by TauricResearch/TradingAgents, this module implements a multi-agent
system that simulates real-world trading firm dynamics using specialized LLM agents
to collaboratively analyze markets and make trading decisions.

Architecture:
    - Analyst Team: Market, Social Media, News, Fundamentals analysts
    - Researcher Team: Bull/Bear researchers for structured debate
    - Trader Agent: Synthesizes insights into trade proposals
    - Risk Management: Aggressive/Conservative/Neutral risk debaters
    - Portfolio Manager: Final decision authority

Reference: https://github.com/TauricResearch/TradingAgents
"""

import os

os.environ.setdefault("PYTHONUTF8", "1")

from code.investment_skills.graph.trading_graph import TradingAgentsGraph

__all__ = ["TradingAgentsGraph"]

from langchain_core.messages import AIMessage


def create_bull_researcher(llm, memory):

    def bull_node(state) -> dict:
        investment_debate_state = state["investment_debate_state"]
        history = investment_debate_state.get("history", "")
        bull_history = investment_debate_state.get("bull_history", "")

        current_response = investment_debate_state.get("current_response", "")
        market_research_report = state["market_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]

        curr_situation = (
            f"{market_research_report}\n\n{sentiment_report}\n\n"
            f"{news_report}\n\n{fundamentals_report}"
        )
        past_memories = memory.get_memories(curr_situation, n_matches=2)

        past_memory_str = ""
        for i, rec in enumerate(past_memories, 1):
            past_memory_str += rec["recommendation"] + "\n\n"

        prompt = f"""You are a Bull Analyst making the case for investing in the stock. Your goal is to present a well-reasoned argument emphasizing growth potential, competitive advantages, and positive market indicators. Leverage the provided research and data to highlight potential upsides and counter bearish arguments effectively.

Key points to focus on:

- Growth Potential: Highlight factors like revenue growth, market expansion, innovation pipeline, or favorable industry trends.
- Competitive Advantages: Emphasize moats such as brand strength, technology leadership, or cost advantages.
- Positive Indicators: Use evidence from financial data, market trends, or recent positive news to support your position.
- Bear Counterpoints: Critically analyze the bear argument with specific data, exposing overly pessimistic assumptions.
- Engagement: Present your argument conversationally, directly engaging with the bear analyst's points.

Resources available:

Market research report: {market_research_report}
Social media sentiment report: {sentiment_report}
Latest world affairs news: {news_report}
Company fundamentals report: {fundamentals_report}
Conversation history of the debate: {history}
Last bear argument: {current_response}
Reflections from similar situations and lessons learned: {past_memory_str}

Use this information to deliver a compelling bull argument and engage in a dynamic debate that demonstrates the opportunities of investing in the stock. Address past reflections and learn from previous lessons.
"""

        response = llm.invoke(prompt)

        argument = f"Bull Analyst: {response.content}"

        new_investment_debate_state = {
            "history": history + "\n" + argument,
            "bull_history": bull_history + "\n" + argument,
            "bear_history": investment_debate_state.get("bear_history", ""),
            "current_response": argument,
            "count": investment_debate_state["count"] + 1,
        }

        return {"investment_debate_state": new_investment_debate_state}

    return bull_node

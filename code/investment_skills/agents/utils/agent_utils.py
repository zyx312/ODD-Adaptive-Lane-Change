"""Utility functions and tool definitions for trading agents."""

import yfinance as yf
import pandas as pd
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, RemoveMessage


def build_instrument_context(ticker: str) -> str:
    """Describe the exact instrument so agents preserve exchange-qualified tickers."""
    return (
        f"The instrument to analyze is `{ticker}`. "
        "Use this exact ticker in every tool call, report, and recommendation, "
        "preserving any exchange suffix (e.g. `.TO`, `.L`, `.HK`, `.T`)."
    )


@tool
def get_stock_data(ticker: str, period: str = "3mo") -> str:
    """Fetch historical stock price data for a given ticker.

    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL', 'TSLA')
        period: Data period - 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, max
    """
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period)
        if df.empty:
            return f"No data found for {ticker}"
        return df.to_csv()
    except Exception as e:
        return f"Error fetching stock data for {ticker}: {e}"


@tool
def get_indicators(ticker: str, indicators: list[str]) -> str:
    """Calculate technical indicators for a given ticker.

    Args:
        ticker: Stock ticker symbol
        indicators: List of indicator names (e.g., ['rsi', 'macd', 'boll'])
    """
    try:
        from stockstats import StockDataFrame

        stock = yf.Ticker(ticker)
        df = stock.history(period="6mo")
        if df.empty:
            return f"No data found for {ticker}"

        df.columns = [c.lower() for c in df.columns]
        sdf = StockDataFrame.retype(df)

        results = {}
        for ind in indicators:
            try:
                results[ind] = sdf[ind].tail(30).to_dict()
            except Exception as e:
                results[ind] = f"Error: {e}"

        return str(results)
    except Exception as e:
        return f"Error calculating indicators: {e}"


@tool
def get_fundamentals(ticker: str) -> str:
    """Get comprehensive fundamental data for a company.

    Args:
        ticker: Stock ticker symbol
    """
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        key_fields = [
            "marketCap", "trailingPE", "forwardPE", "priceToBook",
            "debtToEquity", "returnOnEquity", "returnOnAssets",
            "revenueGrowth", "earningsGrowth", "profitMargins",
            "operatingMargins", "currentRatio", "quickRatio",
            "dividendYield", "beta", "fiftyTwoWeekHigh", "fiftyTwoWeekLow",
            "sector", "industry", "fullTimeEmployees",
        ]
        fundamentals = {k: info.get(k, "N/A") for k in key_fields}
        return str(fundamentals)
    except Exception as e:
        return f"Error fetching fundamentals: {e}"


@tool
def get_balance_sheet(ticker: str) -> str:
    """Get balance sheet data for a company.

    Args:
        ticker: Stock ticker symbol
    """
    try:
        stock = yf.Ticker(ticker)
        bs = stock.balance_sheet
        if bs.empty:
            return f"No balance sheet data for {ticker}"
        return bs.to_string()
    except Exception as e:
        return f"Error fetching balance sheet: {e}"


@tool
def get_cashflow(ticker: str) -> str:
    """Get cash flow statement for a company.

    Args:
        ticker: Stock ticker symbol
    """
    try:
        stock = yf.Ticker(ticker)
        cf = stock.cashflow
        if cf.empty:
            return f"No cash flow data for {ticker}"
        return cf.to_string()
    except Exception as e:
        return f"Error fetching cash flow: {e}"


@tool
def get_income_statement(ticker: str) -> str:
    """Get income statement for a company.

    Args:
        ticker: Stock ticker symbol
    """
    try:
        stock = yf.Ticker(ticker)
        inc = stock.income_stmt
        if inc.empty:
            return f"No income statement data for {ticker}"
        return inc.to_string()
    except Exception as e:
        return f"Error fetching income statement: {e}"


@tool
def get_news(query: str, start_date: str = "", end_date: str = "") -> str:
    """Search for company-specific news and social media discussions.

    Args:
        query: Search query (company name or ticker)
        start_date: Start date for news search (YYYY-MM-DD)
        end_date: End date for news search (YYYY-MM-DD)
    """
    try:
        stock = yf.Ticker(query)
        news = stock.news
        if not news:
            return f"No news found for {query}"
        results = []
        for item in news[:10]:
            results.append({
                "title": item.get("title", ""),
                "publisher": item.get("publisher", ""),
                "link": item.get("link", ""),
                "providerPublishTime": item.get("providerPublishTime", ""),
            })
        return str(results)
    except Exception as e:
        return f"Error fetching news: {e}"


@tool
def get_global_news(curr_date: str, look_back_days: int = 7, limit: int = 10) -> str:
    """Fetch broader macroeconomic and global market news.

    Args:
        curr_date: Current date (YYYY-MM-DD)
        look_back_days: Number of days to look back
        limit: Maximum number of news items
    """
    try:
        # Use major index tickers as proxy for global news
        tickers = ["^GSPC", "^DJI", "^IXIC"]
        all_news = []
        for t in tickers:
            stock = yf.Ticker(t)
            news = stock.news
            if news:
                all_news.extend(news[:limit])

        results = []
        for item in all_news[:limit]:
            results.append({
                "title": item.get("title", ""),
                "publisher": item.get("publisher", ""),
                "link": item.get("link", ""),
            })
        return str(results)
    except Exception as e:
        return f"Error fetching global news: {e}"


@tool
def get_insider_transactions(ticker: str) -> str:
    """Get insider trading transactions for a company.

    Args:
        ticker: Stock ticker symbol
    """
    try:
        stock = yf.Ticker(ticker)
        insiders = stock.insider_transactions
        if insiders is None or insiders.empty:
            return f"No insider transaction data for {ticker}"
        return insiders.to_string()
    except Exception as e:
        return f"Error fetching insider transactions: {e}"


def create_msg_delete():
    """Create a function to clear messages and add placeholder for compatibility."""

    def delete_messages(state):
        messages = state["messages"]
        removal_operations = [RemoveMessage(id=m.id) for m in messages]
        placeholder = HumanMessage(content="Continue")
        return {"messages": removal_operations + [placeholder]}

    return delete_messages

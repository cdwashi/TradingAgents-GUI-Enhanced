from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from tradingagents.agents.utils.agent_utils import (
    build_instrument_context,
    get_brevity_instruction,
    get_language_instruction,
)
from tradingagents.agents.utils.options_tools import get_options_chain
from tradingagents.agents.utils.swing_context import options_plan_prompt, with_plan_table


def create_options_analyst(llm):

    def options_analyst_node(state):
        current_date = state["trade_date"]
        instrument_context = build_instrument_context(state["company_of_interest"])

        tools = [
            get_options_chain,
        ]

        system_message = (
            """You are a trading assistant specialized in reading the OPTIONS MARKET as a positioning and expectations signal for the underlying stock. Call get_options_chain first (just the ticker; leave expiration empty so near/medium/quarterly expirations are auto-selected). The tool returns pre-computed metrics tables — put/call ratios, ATM implied volatility, IV skew, expected move, max pain, open-interest walls, and ATM greeks. DO NOT attempt to recompute any numbers; interpret them.

Write a detailed report covering:
- **Sentiment positioning**: what the volume and open-interest put/call ratios say about directional bias, and whether flow (volume) confirms or diverges from standing positioning (OI).
- **Volatility expectations**: the ATM IV level and the expected move — is the market pricing a calm drift or a large repricing by each expiration? Compare IV across the expirations for term structure (event premium shows as elevated near-dated IV).
- **Skew**: what the put-call IV skew implies about crash-hedging demand or upside speculation.
- **Price magnets and barriers**: max pain and the open-interest walls as potential support/resistance into expiration.
- **What would change the picture**: which strikes/levels, if crossed, invalidate the current positioning read.

Note honestly that the chain is a live snapshot (options data cannot be backdated), so if the analysis trade date is in the past, frame the reading as current market positioning. Provide specific, actionable insights — avoid simply restating the table."""
            + options_plan_prompt()
            + """ Make sure to append a Markdown table at the end of the report to organize key points in the report, organized and easy to read."""
            + get_language_instruction() + get_brevity_instruction()
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a helpful AI assistant, collaborating with other assistants."
                    " Use the provided tools to progress towards answering the question."
                    " If you are unable to fully answer, that's OK; another assistant with different tools"
                    " will help where you left off. Execute what you can to make progress."
                    " If you or any other assistant has the FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL** or deliverable,"
                    " prefix your response with FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL** so the team knows to stop."
                    " You have access to the following tools: {tool_names}.\n{system_message}"
                    "For your reference, the current date is {current_date}. {instrument_context}",
                ),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )

        prompt = prompt.partial(system_message=system_message)
        prompt = prompt.partial(tool_names=", ".join([tool.name for tool in tools]))
        prompt = prompt.partial(current_date=current_date)
        prompt = prompt.partial(instrument_context=instrument_context)

        chain = prompt | llm.bind_tools(tools)

        result = chain.invoke(state["messages"])

        report = ""

        if len(result.tool_calls) == 0:
            report = with_plan_table(result.content, state["messages"])

        return {
            "messages": [result],
            "options_report": report,
        }

    return options_analyst_node

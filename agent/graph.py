"""Multi-agent investigation team, built with LangGraph.

    goal -> Planner -> Analyst (tool-using agent) -> Critic --approved--> Writer -> report
                          ^                            |
                          +------ issues (once) -------+

Planner : breaks the goal into 3-5 data questions
Analyst : a LangChain agent that calls query_data / lookup_definitions in a loop until it can answer
Critic  : checks the findings against the analysis playbook (RAG) and sends them back once if needed
Writer  : turns approved findings into a short report
"""
import json, operator, os, re
from typing import Annotated, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import ModelFallbackMiddleware, ModelRetryMiddleware, ToolCallLimitMiddleware
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph

from agent import rag
from agent.tools import lookup_definitions, lookup_playbook, query_data

MAX_REVISIONS = 1          # how many times the Critic may send work back
MAX_TOOL_CALLS = 8        # per Analyst run: a cost and safety limit


# ---------- 1. Models ----------
def make_llm(model):
    extra = {} if "lite" in model else {"temperature": 0}        # lite models ignore temperature
    return ChatGoogleGenerativeAI(model=model, google_api_key=os.environ["GEMINI_API_KEY"],
                                  max_output_tokens=8192, max_retries=2, **extra)


PRIMARY = os.getenv("LLM_MODEL", "gemini-3.5-flash")
FALLBACK = os.getenv("LLM_FALLBACK", "gemini-3.5-flash-lite")
llm = make_llm(PRIMARY).with_fallbacks([make_llm(FALLBACK)])   # for Planner, Critic, Writer


def text_of(msg):
    return str(getattr(msg, "text", msg.content)).strip()


def ask(system, user):
    return text_of(llm.invoke([SystemMessage(system), HumanMessage(user)]))


def parse_json(text, default):
    match = re.search(r"(\{.*\}|\[.*\])", text, re.S)
    try:
        return json.loads(match.group(1)) if match else default
    except json.JSONDecodeError:
        return default


# ---------- 2. Shared state ----------
class State(TypedDict, total=False):
    goal: str
    plan: list
    findings: str
    evidence: Annotated[list, operator.add]     # every tool call: appended, never overwritten
    critique: dict
    revisions: int
    report: str


# ---------- 3. Planner ----------
PLANNER = """You are the lead analyst planning an investigation of an e-commerce dataset.
Break the goal into 3 to 5 specific questions that can each be answered with one database query.
Use the business definitions provided. Ask for volumes (order counts) alongside rates.
Return ONLY a JSON list of strings."""


def planner(state: State):
    defs = "\n".join(rag.search(rag.definitions_store, state["goal"], k=5))
    raw = ask(PLANNER, f"GOAL: {state['goal']}\n\nBUSINESS DEFINITIONS:\n{defs}")
    plan = parse_json(raw, [])
    if not isinstance(plan, list) or not plan:
        plan = [line.strip("-* 0123456789.").strip() for line in raw.splitlines() if line.strip()][:5]
    return {"plan": plan[:5], "revisions": 0}


# ---------- 4. Analyst (a tool-using agent) ----------
ANALYST = """You are a data analyst. Investigate the goal by calling tools.
- Use query_data for every number. Ask one clear question per call. Drill down where results look unusual.
- Use lookup_definitions if you are unsure what a metric means.
- Never invent or estimate numbers. Every number you report must come from a tool result.
- Report volumes (order counts) next to rates, and show ratios as percentages.
- Open orders live only in gold_late_risk. Query it directly; never join it to gold_fact_orders for counts or averages.
When done, reply with your findings as 4 to 8 bullet points, each with its numbers."""

analyst_agent = create_agent(
    make_llm(PRIMARY),
    tools=[query_data, lookup_definitions],
    system_prompt=ANALYST,
    middleware=[ModelRetryMiddleware(max_retries=3),                    # model busy or rate-limited -> retry
                ModelFallbackMiddleware(make_llm(FALLBACK)),             # still failing -> lighter model
                ToolCallLimitMiddleware(run_limit=MAX_TOOL_CALLS)],      # hard cap on tool calls
)


def collect_evidence(messages):
    calls, evidence = {}, []
    for m in messages:
        if isinstance(m, AIMessage):
            for c in m.tool_calls:
                calls[c["id"]] = c
        elif isinstance(m, ToolMessage):
            c = calls.get(m.tool_call_id, {})
            evidence.append({"tool": c.get("name", m.name), "input": c.get("args", {}),
                             "output": str(m.content)[:3000]})
    return evidence


def analyst(state: State):
    task = f"GOAL: {state['goal']}\n\nPLAN:\n" + "\n".join(f"- {q}" for q in state["plan"])
    if state.get("critique"):
        task += ("\n\nYour previous findings:\n" + state["findings"] +
                 "\n\nA reviewer found these issues. Fix them with new queries where needed:\n" +
                 "\n".join(f"- {i}" for i in state["critique"].get("issues", []) +
                           state["critique"].get("follow_up", [])))
    print("\n===== ANALYST (working: each tool call prints as it happens) =====", flush=True)
    result = analyst_agent.invoke({"messages": [HumanMessage(task)]})
    return {"findings": text_of(result["messages"][-1]), "evidence": collect_evidence(result["messages"])}


# ---------- 5. Critic (RAG over the analysis playbook) ----------
CRITIC = """You are a strict reviewer of analysis. Check the findings against the ANALYSIS RULES and the EVIDENCE.
First, check EVERY number in the findings: find it (or the values it is computed from) in the EVIDENCE.
Any number you cannot find is an issue: "Unsupported number: <number> (<what it claims>)".
Only raise an issue about the data if you can quote the evidence that shows it.
Look for: numbers not supported by the evidence, small-base growth, full-year comparisons with partial years,
treating incomplete recent data as a decline, rates without volumes, ratios not shown as percentages,
causal claims that are only associations, and late_risk scores presented as real probabilities of being late
(they are inflated rankings; about 8% of orders are actually late).
Return ONLY JSON: {"approved": true or false, "issues": ["..."], "follow_up": ["query to run, if any"]}.
Approve if the findings are sound, even if minor wording could improve."""


def critic(state: State):
    rules = "\n\n".join(rag.rules_for(state["goal"] + "\n" + state["findings"]))
    evidence = "\n\n".join(f"[{e['tool']}] {e['input']}\n{e['output'][:2000]}" for e in state["evidence"][-16:])
    raw = ask(CRITIC, f"GOAL: {state['goal']}\n\nFINDINGS:\n{state['findings']}\n\n"
                      f"ANALYSIS RULES:\n{rules}\n\nEVIDENCE:\n{evidence}")
    review = parse_json(raw, {"approved": True, "issues": [], "follow_up": []})
    if not isinstance(review, dict):
        review = {"approved": True, "issues": [], "follow_up": []}
    return {"critique": review, "revisions": state.get("revisions", 0) + (0 if review.get("approved") else 1)}


def after_critic(state: State):
    if state["critique"].get("approved") or state["revisions"] > MAX_REVISIONS:
        return "writer"
    return "analyst"


# ---------- 6. Writer ----------
WRITER = """Write a short investigation report in Markdown for a business manager.
Sections: ## Summary (3 bullets), ## Findings (with numbers and order counts), ## Caveats, ## Recommended actions.
Each Summary bullet must state a result with its number (for example "529 of 1,732 open orders are high-risk"),
never describe the process ("we analysed...").
Use the ANALYSIS RULES to write accurate caveats, and do not describe a number in a way those rules say is misleading.
Use ONLY numbers that appear in the findings. Leave out any number the reviewer marked as unsupported.
Show ratios as percentages. Keep it under 300 words."""


def writer(state: State):
    caveats = state.get("critique", {}).get("issues", [])
    rules = "\n\n".join(rag.rules_for(state["goal"] + "\n" + state["findings"], k=2))
    report = ask(WRITER, f"GOAL: {state['goal']}\n\nFINDINGS:\n{state['findings']}\n\n"
                         f"ANALYSIS RULES:\n{rules}\n\n"
                         f"REVIEWER NOTES (use as caveats if still relevant):\n" + "\n".join(caveats))
    return {"report": report}


# ---------- 7. The graph ----------
g = StateGraph(State)
g.add_node("planner", planner)
g.add_node("analyst", analyst)
g.add_node("critic", critic)
g.add_node("writer", writer)
g.add_edge(START, "planner")
g.add_edge("planner", "analyst")
g.add_edge("analyst", "critic")
g.add_conditional_edges("critic", after_critic, {"analyst": "analyst", "writer": "writer"})
g.add_edge("writer", END)
team = g.compile()

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from tavily import TavilyClient
from langchain.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

model = ChatOpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
    model="deepseek-flash",
    temperature=0,
)


class AgentState(MessagesState):
    task: str
    plan: str
    draft: str
    critique: str
    content: list[str]
    revision_number: int
    max_revisions: int


PLAN_PROMPT = """\
You are an expert writer tasked with writing a high level outline of an essay. Write such an outline for the user provided topic. Give an outline of the essay along with any relevant notes or instructions for the sections.
"""

WRITER_PROMPT = """\
You are an essay assistant tasked with writing excellent 5-paragraph essays. Generate the best essay possible for the user's request and the initial outline. If the user provides critique, respond with a revised version of your previous attempts.

------

{content}
"""

REFLECTION_PROMPT = """\
You are a teacher grading an essay submission. Generate critique and recommendations for the user's submission. Provide detailed recommendations, including requests for length, depth, style, etc.
"""

RESEARCH_PLAN_PROMPT = """\
You are a researcher charged with providing information that can be used when writing the following essay. Generate a list of search queries that will gather any relevant information. Only generate 3 queries max.

Return JSON format.
"""

RESEARCH_CRITIQUE_PROMPT = """\
You are a researcher charged with providing information that can be used when making any requested revisions (as outlined below). Generate a list of search queries that will gather any relevant information. Only generate 3 queries max.

Return JSON format.
"""


class Queries(BaseModel):
    queries: list[str] = Field(
        description="Relevant web search queries for researching the essay topic or requested revisions."
    )


tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


def plan_node(state: AgentState):
    messages = [
        SystemMessage(content=PLAN_PROMPT),
        HumanMessage(content=state.get("task")),
    ]
    response = model.invoke(messages)
    return {"plan": response.content}


def research_plan_node(state: AgentState):
    queries: Queries = model.with_structured_output(Queries, method="json_mode").invoke(
        [
            SystemMessage(content=RESEARCH_PLAN_PROMPT),
            HumanMessage(content=state.get("task")),
        ]
    )
    content = state.get("content") or []
    for q in queries.queries:
        response = tavily.search(query=q, max_results=2)
        for r in response.get("results"):
            content.append(r.get("content"))
    return {"content": content}


def generation_node(state: AgentState):
    content = "\n\n".join(state.get("content") or [])
    messages = [
        SystemMessage(content=WRITER_PROMPT.format(content=content)),
        HumanMessage(
            content=f"{state.get('task')}\n\nHere is my plan:\n\n{state.get('plan')}"
        ),
    ]
    response = model.invoke(messages)
    return {
        "draft": response.content,
        "revision_number": state.get("revision_number", 1) + 1,
    }


def reflection_node(state: AgentState):
    messages = [
        SystemMessage(content=REFLECTION_PROMPT),
        HumanMessage(content=state.get("draft")),
    ]
    response = model.invoke(messages)
    return {"critique": response.content}


def research_critique_node(state: AgentState):
    queries: Queries = model.with_structured_output(Queries, method="json_mode").invoke(
        [
            SystemMessage(content=RESEARCH_CRITIQUE_PROMPT),
            HumanMessage(content=state.get("critique")),
        ]
    )
    content = state.get("content") or []
    for q in queries.queries:
        response = tavily.search(query=q, max_results=2)
        for r in response.get("results"):
            content.append(r.get("content"))
    return {"content": content}


def should_continue(state: AgentState):
    if state.get("revision_number") > state.get("max_revisions"):
        return END
    return "reflect"


builder = StateGraph(AgentState)
builder.add_node("planner", plan_node)
builder.add_node("generate", generation_node)
builder.add_node("reflect", reflection_node)
builder.add_node("research_plan", research_plan_node)
builder.add_node("research_critique", research_critique_node)

builder.add_edge(START, "planner")
builder.add_edge("planner", "research_plan")
builder.add_edge("research_plan", "generate")
builder.add_conditional_edges(
    "generate",
    should_continue,
    {END: END, "reflect": "reflect"},
)
builder.add_edge("reflect", "research_critique")
builder.add_edge("research_critique", "generate")

memory = InMemorySaver()
graph = builder.compile(checkpointer=memory)

thread = {"configurable": {"thread_id": "1"}}
for s in graph.stream(
    {
        "task": "what is the difference between langchain and langsmith",
        "max_revisions": 2,
        "revision_number": 1,
    },
    thread,
):
    print(s)

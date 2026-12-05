from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages


class Evidence(TypedDict):
    tool : str  # web_search or retrieve_doc
    source: str   # URL or file_path
    snippet: str


class AgentState(TypedDict):
    message: Annotated[list, add_messages]# Chat history
    evidence: list[Evidence]   # Evidence
    iteration: int # research loops this turn
    enough: bool # Enough Info?
    error : str | None # Error



def planner_agent():
    # plan step by step what need to be done, is tools called needed, what tools call require
    return 


def research_agent():
    # call tools
    return


def evaluator_agent():
    # who determine if we have enough info? LLM? or lexical analysis?
    return


def responder_agent():
    return


def tools():
    # web_search & retrieve_doc
    return


def main():
    return


if __name__ == main:
    main()
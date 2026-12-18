from typing import TypedDict
from time import perf_counter
import streamlit as st
from langgraph.graph import StateGraph, END
from loguru import logger


class AgentState(TypedDict):
    question:     str
    intent:       str
    route:        str
    context:      str
    answer:       str
    chat_history: str
    file_path:    str
    file_bytes:   bytes
    doc_text:     str
    evidence:     list
    answer_mode:  str
    document_index: object
    history_messages: list
    skill: object


def _intent_node(state: AgentState) -> AgentState:
    from agents.intent_agent import classify_intent
    state["intent"] = classify_intent(state["question"])
    return state


def _planner_node(state: AgentState) -> AgentState:
    from agents.planner_agent import plan_route
    state["route"] = plan_route(state["intent"], state.get("file_path", ""))
    return state


def _retriever_node(state: AgentState) -> AgentState:
    from agents.retriever_agent import contextualize_query, retrieve_context
    query = contextualize_query(state["question"], state.get("history_messages"))
    state["context"] = retrieve_context(query, document_index=state.get("document_index"))
    return state


def _qa_node(state: AgentState) -> AgentState:
    from agents.qa_agent import generate_answer
    result = generate_answer(
        question=state["question"],
        context=state["context"],
        chat_history=state["chat_history"],
        answer_mode=state.get("answer_mode", "detailed"),
        doc_text=state.get("doc_text", ""),
        skill=state.get("skill"),
    )
    state["answer"]   = result["answer"]
    state["evidence"] = result["evidence"]
    return state


def _dataframe_node(state: AgentState) -> AgentState:
    from agents.dataframe_agent import run_dataframe_agent
    try:
        state["answer"] = run_dataframe_agent(
            question=state["question"],
            file_path=state["file_path"],
            file_bytes=state.get("file_bytes"),
        )
    except Exception as e:
        logger.error(f"Dataframe node error: {type(e).__name__}")
        # Fallback to retrieval
        from agents.retriever_agent import retrieve_context
        from agents.qa_agent import generate_answer
        ctx    = retrieve_context(state["question"], document_index=state.get("document_index"))
        result = generate_answer(
            question=state["question"], context=ctx,
            chat_history=state["chat_history"],
            answer_mode=state.get("answer_mode", "detailed"),
            doc_text=state.get("doc_text", ""),
            skill=state.get("skill"),
        )
        state["answer"]   = result["answer"]
        state["evidence"] = result.get("evidence", [])
    state.setdefault("evidence", [])
    return state


def _route_decision(state: AgentState) -> str:
    return "dataframe" if state["route"] == "dataframe" else "retriever"


def _compiled_app():
    """Compiled fresh per session — always picks up latest agent code."""
    logger.debug("Compiling LangGraph workflow...")
    wf = StateGraph(AgentState)
    wf.add_node("intent",    _intent_node)
    wf.add_node("planner",   _planner_node)
    wf.add_node("retriever", _retriever_node)
    wf.add_node("qa",        _qa_node)
    wf.add_node("dataframe", _dataframe_node)
    wf.set_entry_point("intent")
    wf.add_edge("intent", "planner")
    wf.add_conditional_edges(
        "planner", _route_decision,
        {"retriever": "retriever", "dataframe": "dataframe"},
    )
    wf.add_edge("retriever", "qa")
    wf.add_edge("dataframe", END)
    wf.add_edge("qa", END)
    return wf.compile()


@st.cache_resource(show_spinner=False)
def _get_app(_sid: str = "default"):
    """One compiled graph per Streamlit session."""
    return _compiled_app()


def run_workflow(
    question: str,
    memory=None,
    file_path: str = "",
    file_bytes: bytes | None = None,
    answer_mode: str = "detailed",
    doc_text: str = "",
    document_index=None,
    skill=None,
    trace=None,
) -> dict:
    logger.debug("Document workflow started")
    app = _get_app()

    chat_history = ""
    if memory and not memory.is_empty():
        import inspect
        history_method = memory.get_history_as_text
        chat_history = (history_method(question)
                        if "question" in inspect.signature(history_method).parameters
                        else history_method())

    initial = AgentState(
        question=question, intent="", route="", context="", answer="",
        chat_history=chat_history, file_path=file_path, file_bytes=file_bytes, doc_text=doc_text,
        evidence=[], answer_mode=answer_mode, document_index=document_index,
        history_messages=memory.get_history() if memory else [],
        skill=skill,
    )

    started = perf_counter()
    try:
        final = app.invoke(initial)
    except Exception as e:
        if trace is not None:
            trace.record("workflow", (perf_counter() - started) * 1000, outcome="error")
        logger.error(f"Workflow invoke error: {type(e).__name__}")
        return {"answer": "", "evidence": []}

    answer   = final.get("answer", "") or ""
    evidence = final.get("evidence", []) or []
    if trace is not None:
        trace.record("workflow", (perf_counter() - started) * 1000,
                     outcome="ok" if answer.strip() else "empty")

    if answer.strip() and memory is not None:
        memory.add_human_message(question)
        memory.add_ai_message(answer)

    return {"answer": answer, "evidence": evidence,
            "skill_applied": final.get("route") != "dataframe"}

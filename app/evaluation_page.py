"""Local, session-only UI for the synthetic agent and RAG benchmark."""

import os

import streamlit as st

from app import workspace_identity
from evaluation.agent_eval import CASES, DATASET_VERSION, compare_to_baseline, evaluate


METRIC_LABELS = {
    "intent": "Agent intent",
    "route": "Agent route",
    "hit_at_3": "Retrieval hit @ 3",
    "recall_at_3": "Retrieval recall @ 3",
    "mrr_at_3": "Retrieval rank @ 3",
    "precision_at_3": "Retrieval precision @ 3",
    "retrieval_has_no_gold": "Missing-fact case",
    "answer": "Answer facts",
    "abstention": "Safe abstention",
    "evidence_precision": "Evidence precision",
    "evidence_recall": "Evidence recall",
    "judge_correctness": "AI judge: correctness",
    "judge_groundedness": "AI judge: grounding",
}

EXPLANATIONS = {
    "Agent intent": "Did the classifier identify the intended question type?",
    "Agent route": "Did the planner choose document retrieval or spreadsheet analysis?",
    "Retrieval hit @ 3": "Did at least one expected passage appear in the first three results?",
    "Retrieval recall @ 3": "What fraction of expected passages appeared in the first three results?",
    "Retrieval rank @ 3": "How high did the first expected passage rank? Higher is better.",
    "Retrieval precision @ 3": "What fraction of retrieved passages were marked relevant?",
    "Answer facts": "Did the answer contain required facts and avoid known distractor facts?",
    "Safe abstention": "Did the answer say when the document did not provide the fact?",
    "Evidence precision": "What fraction of returned evidence excerpts matched expected passages?",
    "Evidence recall": "What fraction of expected passages appeared in returned evidence?",
    "AI judge: correctness": "Optional model score for answering the question correctly.",
    "AI judge: grounding": "Optional model score for claims supported by retrieved excerpts.",
}


def _provider_available():
    keys = (os.getenv("GROQ_API_KEY", ""), os.getenv("GOOGLE_API_KEY", ""))
    return any(key and not key.startswith("your_") for key in keys)


def _run(live, judge):
    from evaluation.agent_eval import _live_answer, _live_judge

    with st.spinner("Evaluating synthetic cases…"):
        try:
            report = evaluate(answerer=_live_answer if live else None,
                              judge=_live_judge if judge else None)
        except Exception:
            st.error("Evaluation could not finish. Check the local app setup and try again.")
            return
    st.session_state["evaluation_report"] = report
    st.session_state["evaluation_mode"] = "AI answers + judge" if judge else "AI answers" if live else "Offline"


def _metric(name, value, baseline):
    previous = baseline.get("metrics", {}).get(name) if baseline else None
    delta = round((value - previous) * 100, 1) if previous is not None else None
    st.metric(METRIC_LABELS.get(name, name), f"{value:.0%}",
              delta=f"{delta:+.1f} points" if delta is not None else None)


def _results(report):
    st.divider()
    st.subheader("Results")
    st.caption(f"{st.session_state.get('evaluation_mode', 'Offline')} · "
               f"{report['case_count']} synthetic cases · {report['dataset_version']}")
    baseline = st.session_state.get("evaluation_baseline")
    comparable = False
    if baseline:
        try:
            regressions = compare_to_baseline(report, baseline)
            comparable = True
            if regressions:
                st.error("More than five percentage points below this session's baseline: "
                         + ", ".join(METRIC_LABELS.get(name, name) for name in regressions))
            else:
                st.success("No metric fell more than five percentage points below the session baseline.")
        except ValueError:
            st.info("Baseline uses a different dataset or run mode. Run the same mode to compare.")

    primary = ("intent", "route", "recall_at_3", "mrr_at_3")
    for column, name in zip(st.columns(4), primary):
        with column:
            _metric(name, report["metrics"].get(name, 0), baseline if comparable else None)
    remaining = [name for name in report["metrics"] if name not in primary]
    if remaining:
        with st.expander("All metrics", expanded=True):
            columns = st.columns(2)
            for index, name in enumerate(remaining):
                with columns[index % 2]:
                    _metric(name, report["metrics"][name], baseline if comparable else None)

    st.subheader("Inspect cases")
    case_by_id = {case.id: case for case in CASES}
    for row in report["cases"]:
        case = case_by_id.get(row["case"])
        if case is None:
            continue
        with st.expander(f"{case.id} · {case.question}"):
            st.caption(f"Expected agent decision: {case.expected_intent} → {case.expected_route}")
            st.table([{"Metric": METRIC_LABELS.get(name, name), "Score": f"{value:.0%}"}
                      for name, value in row["scores"].items()])

    left, right = st.columns(2)
    if left.button("Use this run as session baseline", use_container_width=True):
        st.session_state["evaluation_baseline"] = report
        st.rerun()
    if right.button("Clear session results", use_container_width=True):
        for key in ("evaluation_report", "evaluation_baseline", "evaluation_mode"):
            st.session_state.pop(key, None)
        st.rerun()


def render():
    """Render a separate page without reading chats, uploads, or documents."""
    if workspace_identity.public_enabled():
        st.error("Evaluation is available in the local workspace only.")
        return
    with st.sidebar:
        st.markdown("### DocuMind AI")
        workspace_identity.render_workspace_navigation()
        st.caption("Evaluation results and baselines stay in this browser session.")

    st.title("Agent evaluation")
    st.write("Measure how DocuMind routes questions, retrieves evidence, and answers "
             "against a reviewed set of invented documents.")
    st.caption(f"Dataset: {DATASET_VERSION} · {len(CASES)} cases · No uploaded documents or chat history are used.")

    with st.expander("What the scores mean"):
        for label, explanation in EXPLANATIONS.items():
            st.write(f"**{label}:** {explanation}")
        st.caption("Evidence scores check excerpts returned by the QA agent. They do not verify "
                   "a citation for every sentence. AI judge scores are advisory.")

    st.subheader("Run benchmark")
    live = st.checkbox("Include generated answers (uses your configured AI provider)",
                       key="evaluation_live", value=False)
    judge = st.checkbox("Also ask an AI judge to score correctness and grounding",
                        key="evaluation_judge", disabled=not live)
    if live:
        st.info("Only invented test questions and excerpts are sent to the provider. "
                "This run makes provider calls and may use your quota.")
    if st.button("Run evaluation", type="primary", use_container_width=True):
        if live and not _provider_available():
            st.error("Configure a Groq or Google API key locally before running answer checks.")
        else:
            _run(live, live and judge)

    report = st.session_state.get("evaluation_report")
    if report:
        _results(report)
    else:
        st.info("Select Run evaluation to see results here. Offline evaluation needs no API key.")

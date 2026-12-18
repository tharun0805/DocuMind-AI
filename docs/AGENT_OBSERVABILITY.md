# Session diagnostics

In either Chat or Documents, turn on **Session diagnostics** in the sidebar.
The **Recent agent activity** panel then shows timings, result counts, provider
names, and success or failure for the active session. It covers general-chat
retrieval, optional web search and provider calls, ordinary document retrieval
and streaming answers, and document workflow calls. Some special actions such
as quiz and export are not yet timed separately.

Diagnostics are off by default. The last 50 requests, with at most 12 events
per request, are kept in that Streamlit session's memory. They are not written
to project files or sent to a telemetry service. The panel has a **Clear
diagnostics** button. Ending the session or restarting the server removes them.

Only fixed fields are accepted: stage, outcome, duration, result count, and
provider. Questions, prompts, answers, document names, document text, API keys,
exception messages, and custom Skills are not stored in these traces. The
existing application may still send document excerpts to the selected LLM
provider to answer a question; diagnostics do not change that behavior.

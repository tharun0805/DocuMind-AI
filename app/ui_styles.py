"""Small layout refinements for the active document workspace."""

WORKSPACE_CSS = """<style>
div[data-testid="stMainBlockContainer"] {
    max-width: 1120px !important;
    padding: 2.5rem 2.25rem 6rem !important;
}
.workspace-heading {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 1rem;
    padding: 0 0 1.3rem;
    margin: 0 0 1.7rem;
    border-bottom: 1px solid rgba(148,163,184,.18);
}
.workspace-heading h1 {
    color: #f8fafc;
    font-size: clamp(1.55rem, 3vw, 2.2rem);
    letter-spacing: -.035em;
    line-height: 1.15;
    margin: .15rem 0 .5rem;
}
.workspace-heading p { color: #a7b4cb; font-size: .88rem; margin: 0; }
.workspace-eyebrow { color: #7dd3fc; font-size: .68rem; font-weight: 800; letter-spacing: .15em; text-transform: uppercase; }
.workspace-status { color: #86efac; border: 1px solid rgba(134,239,172,.25); background: rgba(22,163,74,.10); border-radius: 999px; padding: .4rem .8rem; font-size: .75rem; white-space: nowrap; }
div[class*="st-key-sp_"] button {
    min-height: 3rem !important;
    padding: .7rem 1rem !important;
    text-align: left !important;
    justify-content: flex-start !important;
    background: #111827 !important;
    color: #dbeafe !important;
    border: 1px solid rgba(148,163,184,.2) !important;
    box-shadow: none !important;
    font-size: .84rem !important;
}
div[class*="st-key-sp_"] button:hover { background: #1e293b !important; border-color: #818cf8 !important; transform: none !important; }
div[data-testid="stChatMessage"] { padding: 1rem 1.15rem !important; margin: .45rem 0 !important; background: rgba(15,23,42,.55) !important; border: 1px solid rgba(148,163,184,.11); }
section[data-testid="stSidebar"] .doc-name { color: #dbeafe !important; }
section[data-testid="stSidebar"] .doc-size,
section[data-testid="stSidebar"] .mc-l { color: #94a3b8 !important; }
@media (max-width: 800px) {
    div[data-testid="stMainBlockContainer"] { padding: 1.5rem 1rem 5rem !important; }
    .workspace-heading { display: block; }
    .workspace-status { display: inline-block; margin-top: .8rem; }
}
</style>"""

"""Styles for the document workspace."""

WORKSPACE_CSS = """<style>
div[data-testid="stMainBlockContainer"] {
    max-width: 1180px !important;
    padding: 2.5rem 2.5rem 7rem !important;
}
.workspace-heading {
    display: flex; justify-content: space-between; align-items: flex-start;
    gap: 1.5rem; padding: 1.5rem 1.7rem; margin-bottom: 1.5rem;
    border: 1px solid rgba(125, 150, 190, .22); border-radius: 22px;
    background: radial-gradient(circle at 95% 5%, rgba(84, 91, 230, .22), transparent 34%),
                linear-gradient(140deg, #141b32, #0c1223 74%);
    box-shadow: 0 18px 48px rgba(0, 0, 0, .16);
}
.workspace-heading h1 {
    color: #f8fafc; font-size: clamp(1.8rem, 3vw, 2.6rem);
    letter-spacing: -.045em; line-height: 1.12; margin: .35rem 0 .7rem;
}
.workspace-heading p { color: #b4c5df; font-size: .9rem; margin: 0; }
.workspace-file {
    display: inline-block; max-width: min(640px, 75vw); overflow: hidden;
    text-overflow: ellipsis; white-space: nowrap; vertical-align: bottom;
    color: #c7d2fe; font-weight: 650;
}
.workspace-eyebrow { color: #8fb9ff; font-size: .7rem; font-weight: 800; letter-spacing: .16em; text-transform: uppercase; }
.workspace-status {
    color: #a7f3d0; border: 1px solid rgba(110, 231, 183, .28);
    background: rgba(5, 150, 105, .13); border-radius: 999px;
    padding: .42rem .82rem; font-size: .75rem; white-space: nowrap;
}
.section-heading { display: flex; align-items: baseline; justify-content: space-between; gap: 1rem; margin: 1.8rem 0 .8rem; }
.section-heading span { color: #f3f6ff; font-size: 1.08rem; font-weight: 750; letter-spacing: -.02em; }
.section-heading small { color: #91a5c5; font-size: .75rem; }
div[class*="st-key-sp_"] button {
    min-height: 3.5rem !important; padding: .75rem 1rem !important;
    text-align: left !important; justify-content: flex-start !important;
    white-space: normal !important; line-height: 1.35 !important;
    background: #151e33 !important; color: #e7edff !important;
    border: 1px solid #344463 !important; border-radius: 12px !important;
    box-shadow: none !important; font-size: .9rem !important;
    transition: border-color .18s ease, background .18s ease, transform .18s ease !important;
}
div[class*="st-key-sp_"] button:hover { background: #202d49 !important; border-color: #a5b4fc !important; transform: translateY(-2px) !important; }
div[data-testid="stChatMessage"] {
    padding: 1.05rem 1.2rem !important; margin: .55rem 0 !important;
    background: rgba(16, 25, 44, .78) !important;
    border: 1px solid rgba(148, 163, 184, .16); border-radius: 16px !important;
}
div[data-testid="stChatInput"] { border-radius: 15px !important; }
section[data-testid="stSidebar"] .doc-name { color: #dbeafe !important; }
section[data-testid="stSidebar"] .doc-size,
section[data-testid="stSidebar"] .mc-l { color: #94a3b8 !important; }
@media (max-width: 800px) {
    div[data-testid="stMainBlockContainer"] { padding: 1.2rem .8rem 5rem !important; }
    .workspace-heading { display: block; padding: 1.2rem; }
    .workspace-status { display: inline-block; margin-top: .9rem; }
    .section-heading { display: block; }
    .section-heading small { display: block; margin-top: .2rem; }
}
</style>"""

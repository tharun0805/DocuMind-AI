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
.stApp { background: #0b1020 !important; }
section[data-testid="stSidebar"] { background: #0d1424 !important; border-right: 1px solid #25324b !important; }
.stButton > button {
    background: #1a2740 !important; color: #e6edfb !important;
    border: 1px solid #354665 !important; border-radius: 10px !important;
    box-shadow: none !important; font-size: .86rem !important;
    transition: background .15s ease, border-color .15s ease !important;
}
.stButton > button:hover {
    background: #253858 !important; border-color: #7489b2 !important;
    transform: none !important; box-shadow: none !important;
}
.stButton > button[kind="primary"] {
    background: #5158d6 !important; border-color: #6972ea !important; color: white !important;
}
div[data-testid="stChatMessage"] {
    width: 100% !important; max-width: 860px !important; min-width: 0 !important;
    margin: .7rem 0 !important; padding: 1.15rem 1.3rem !important;
    background: #121c2e !important; border: 1px solid #2b3954 !important;
    box-shadow: none !important;
}
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    margin-left: auto !important; max-width: 720px !important;
    background: #1b2943 !important;
}
div[data-testid="stChatMessage"] [data-testid="stChatMessageContent"] { min-width: 0 !important; overflow-wrap: anywhere !important; }
div[data-testid="stChatMessage"] p { line-height: 1.65 !important; margin: .35rem 0 .7rem !important; }
div[data-testid="stChatMessage"] ul, div[data-testid="stChatMessage"] ol { padding-left: 1.4rem !important; margin: .55rem 0 !important; }
div[data-testid="stChatMessage"] li { margin: .3rem 0 !important; }
div[data-testid="stChatMessage"] pre, div[data-testid="stChatMessage"] table { max-width: 100%; overflow-x: auto; }
div[class*="st-key-sp_"] button p { white-space: normal !important; overflow: visible !important; text-overflow: clip !important; text-align: left !important; }
.source-passage { white-space: pre-wrap; overflow-wrap: anywhere; max-height: 190px; overflow-y: auto;
    color: #c6d2e9; background: #0b1425; border-left: 3px solid #6972ea;
    padding: .8rem 1rem; border-radius: 5px; font-size: .86rem; line-height: 1.55; }
.jump-latest {
    position: fixed; right: 2rem; bottom: 7.1rem; z-index: 1000;
    display: inline-flex; align-items: center; padding: .58rem .85rem;
    background: #273858; color: #eef3ff !important; border: 1px solid #58719a;
    border-radius: 999px; box-shadow: 0 8px 24px rgba(0, 0, 0, .32);
    font-size: .79rem; font-weight: 650; text-decoration: none !important;
}
.jump-latest:hover { background: #354b73; border-color: #88a4d0; }
#latest-conversation { scroll-margin-bottom: 7rem; }
.multi-document-list { display: flex; flex-wrap: wrap; gap: .7rem; margin: 1.2rem 0 1rem; }
.multi-document-card {
    min-width: 0; max-width: min(100%, 430px); flex: 1 1 260px;
    padding: .75rem .95rem; border: 1px solid #344663; border-radius: 11px;
    background: #141f33;
}
.multi-document-card span { display: block; color: #9bb0cf; font-size: .71rem; margin-bottom: .3rem; }
.multi-document-card strong { display: block; overflow: hidden; text-overflow: ellipsis;
    white-space: nowrap; color: #e4edff; font-size: .84rem; font-weight: 600; }
div[data-testid="stExpander"] { background: #101a2c !important; border-color: #2d3a52 !important; }
section[data-testid="stSidebar"] .doc-name { color: #dbeafe !important; }
section[data-testid="stSidebar"] .doc-size,
section[data-testid="stSidebar"] .mc-l { color: #94a3b8 !important; }
@media (max-width: 800px) {
    .jump-latest { right: 1rem; bottom: 6.5rem; }
    div[data-testid="stMainBlockContainer"] { padding: 1.2rem .8rem 5rem !important; }
    .workspace-heading { display: block; padding: 1.2rem; }
    .workspace-status { display: inline-block; margin-top: .9rem; }
    .section-heading { display: block; }
    .section-heading small { display: block; margin-top: .2rem; }
}
</style>"""

# Document chat improvements

## Product patterns reviewed

- [Gemini Notebook chat](https://support.google.com/gemininotebook/answer/16179559) keeps source selection, citations, response length, and private chat history visible as part of the document workflow.
- [ChatGPT Projects](https://help.openai.com/en/articles/10169521-projects-in-chatgpt) keeps related files and conversations together and lets project context inform later turns.
- [Adobe Acrobat AI Assistant](https://helpx.adobe.com/acrobat/desktop/use-acrobat-ai/generative-ai-features/ai-get-answers.html) offers suggested and follow-up questions together with source navigation.
- [Acrobat AI Assistant on mobile](https://helpx.adobe.com/acrobat/mobile/acrobat-ai/ask-questions.html) puts voice questions in the same document conversation.
- [Streamlit `st.write_stream`](https://docs.streamlit.io/develop/api-reference/write-magic/st.write_stream) renders a generator incrementally in a chat response.

## Changes in this iteration

1. Suggested questions are prepared in the background and shown once complete. The AI request asks for four distinct questions grounded in samples from the start, middle, and end of the document. If the provider fails, section-based fallback questions are shown.
2. Ordinary text document questions and summary actions now stream chunks to the chat. Provider fallback occurs before the first visible chunk.
3. Short or referential follow-ups search using the prior question as context. Each document retains its own visible chat and memory while the Streamlit session is open.
4. The workspace shows the filename without letting it dominate the page, plus quick actions and a question-specific answer expansion control.
5. PDF dependencies are declared and installed locally; the loader uses the current `pymupdf` import. Cached embedding snapshots are loaded locally when available.

## Current limits

- Conversation memory lives in the current Streamlit browser session. Closing the session clears it. Custom Skills alone persist between sessions: in local files for private deployments, or in the visitor's browser for anonymous public deployments.
- Special outputs such as quizzes, exports, structured data queries, and multi-document comparisons still use their existing non-streaming paths.
- Suggested questions depend on AI provider availability for their best quality. If both providers fail, section-based questions remain available.
- Evidence is shown from retrieved text, but responses do not yet provide page-level citations into the original PDF.

## Follow-up repair after hands-on testing

The earlier interface still reran immediately after a streamed reply, which could make the answer appear all at once and move the page during generation. Questions now enter a single chat queue and normal answers stream without a final page rerun. Suggested questions stay hidden until the background generation completes, so they appear once and remain stable.

The prior intent check matched `graph` inside `cryptography`, creating unrelated charts. Chart generation now requires an explicit request for a chart or plot. Source passages are attached to each answer, while **Expand this answer** refers to the exact question that produced the answer. Quiz requests such as **more difficult** generate a harder quiz when a quiz is the previous result.

The chat input now includes a microphone button on localhost, and every answer has its own **Listen to answer** control. Document chats and quizzes use the document's state directly, so switching documents and reprocessing an unchanged file keeps the conversation. The chat and buttons have a quieter layout.

The raw text preview has been removed from the conversation workspace. The sidebar now presents answer styles in plain language, and a floating **Latest message** link helps navigate long conversations. Checked quiz answers and the current score are included in the context for quiz follow-up questions, enabling specific study suggestions.

When two or more documents are loaded, the sidebar offers **Open multi-document chat**. It opens a full-width conversation on the main screen with microphone input and a comparison action. **Back to document chat** restores the current file's conversation. Each conversation keeps separate history; the sidebar contains navigation rather than a narrow answer panel.

Voice recordings are sent to the configured [Groq transcription service](https://console.groq.com/docs/speech-to-text) when a Groq key is present, with the existing Google speech recognition path as a fallback. The recording is used to turn the voice question into chat text.

## Retest

1. Restart the Streamlit process so the new Python code and dependencies load.
2. Upload two different PDFs. Check that each set of suggested questions appears once and refers to concrete concepts in that PDF.
3. Ask a question, expand its **Source passages**, and select **Expand this answer**. Verify that the response arrives incrementally and uses the earlier topic.
4. Switch between documents and verify that each chat reappears with its own history.
5. Generate a quiz and test exports separately; those paths have not been converted to streaming.

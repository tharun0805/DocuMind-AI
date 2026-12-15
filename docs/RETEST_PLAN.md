# Manual retest before merging PR #1

The earlier servers on ports 8501 and 8502 were started before some of these edits. Start one fresh server from the updated branch on a known port:

```powershell
.\venv\Scripts\streamlit.exe run app/main.py --server.port 8503 --server.fileWatcherType none
```

Open `http://localhost:8503` in a normal window and a Private or Incognito window. Use two different documents with clearly different topics.

1. Process one file in each window. The active filename and suggested questions should differ by document. Ask a question unique to each file and confirm the answers stay with the right document.
2. Remove the only file from the upload widget. The active document, suggested questions, and chat should disappear. Reuploading the same filename with different content should start a fresh conversation.
3. Note the time from pressing **Process Document** until the question box is ready. Document-specific suggestions should appear without an AI loading spinner.
4. Ask for a quiz. Expect multiple choice questions. If the AI provider fails, the page should show a reason rather than a generic “try again” warning.
5. Ask for a short summary. Expect an answer or a specific provider error. The app should not wait through repeated 30/60/90-second rate-limit delays.
6. Check the active workspace at desktop and narrow browser widths. The document heading should identify the active file, suggested questions should be readable, and the chat input should stay at the bottom.

The automated suite also covers document index isolation, state reset, distinct suggestions, quiz parsing, and provider fallback. A live Groq request and a live quiz generation with synthetic content succeeded. Real-document quality and visual layout still require the manual checks above.

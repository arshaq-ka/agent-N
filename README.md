# YTI Founder Support Agent

A retrieval-grounded chat service for founders exploring Yenepoya Technology
Incubator (YTI) programs and facilities. It indexes public YTI website pages in
ChromaDB, answers questions using retrieved content, and emails a lead summary
only after the founder explicitly confirms it.

## Setup

Requires Python 3.11. Create and activate a virtual environment, then install
dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy the environment template and fill in the required values:

```powershell
Copy-Item .env.example .env
```

Create a Google AI Studio API key and set it as `GOOGLE_API_KEY`. `GEMINI_MODEL`
is optional; it defaults to `gemini-2.5-flash`.

## Switching models

Set `LLM_PROVIDER=gemini` to use Google Gemini, or `LLM_PROVIDER=groq` to use
Groq. Set `GOOGLE_API_KEY` for Gemini or `GROQ_API_KEY` for Groq; only the
selected provider's key is required. `GEMINI_MODEL` and `GROQ_MODEL` select the
provider's model, with `gemini-2.5-flash` and `llama-3.3-70b-versatile` as
defaults.

Set `LEAD_EMAIL_TO` to the team's lead-inbox address and `YTI_CONTACT_EMAIL` to
the contact address used for fallback answers. `DRY_RUN=true` is the safe
default and writes confirmed email messages to `data/outbox/` instead of sending
them; set it to `false` to send via SMTP. Never commit `.env`.

## Ingest website content

```powershell
python -m app.ingest
```

The scraper fetches the configured YTI page list, waits one second between
requests, and saves each successful page as `data/pages/<slug>.json`. Failed
requests are logged and do not stop the remaining pages.

Build the persistent ChromaDB collection from those saved pages:

```powershell
python -m app.knowledge
```

The index is stored in the `yti` collection under `data/chroma` by default.

## Run the API

```powershell
uvicorn app.main:app --reload
```

`POST /chat` accepts `{"session_id":"...","message":"..."}`. The graph remembers
conversation state per session, asks for missing lead details, and asks before
sharing them. Reply with a clear yes to send only after the required name, email,
and startup summary are collected. `POST /leads/confirm` with
`{"session_id":"...","confirmed":true}` is also available for explicit approval;
use `confirmed:false` to decline.

`GET /health` checks API liveness. Interactive API documentation is at `/docs`.

## Running the frontend

Start the API with `uvicorn app.main:app --reload` in one terminal. In a second
terminal, serve the static frontend from the project root:

```powershell
python -m http.server 5500 --directory frontend
```

Open <http://localhost:5500>. The frontend talks to `http://localhost:8000`,
which is allowed by the API's CORS configuration.

## Embed the chat widget

The self-contained widget in `widget/chat.js` includes its own styles and keeps
the conversation session ID in `sessionStorage`. Embed it with the API base URL:

```html
<script src="/widget/chat.js" data-api-url="https://your-api.example"></script>
```

See `widget/demo.html` for a small demo. For cross-origin embedding, configure
the API to allow the page's origin through CORS.

## Tests

```powershell
pytest
```
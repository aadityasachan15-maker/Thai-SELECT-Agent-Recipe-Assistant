import os
import time
import contextvars
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
from pypdf import PdfReader
from dotenv import load_dotenv
from google import genai
from google.genai import types

# 1. Load environment variables (.env)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

# 2. Initialize FastAPI app & Gemini Client
app = FastAPI(title="Thai SELECT Agentic Recipe API (IBM Bob Edition)")
client = genai.Client(api_key=API_KEY)

# Model preference list — tried in order until one succeeds
PREFERRED_MODELS = [
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-image",
    "gemini-3.6-flash",
    "gemini-2.5-flash",
]
MODEL_NAME = PREFERRED_MODELS[0]   # updated at startup by probe_model()

# Enable CORS so frontend/index.html can communicate with this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. Multi-PDF Knowledge Base Configuration (RAG Database)
# Both PDFs are loaded from the Backend folder
PDF_FILES = [
    "ThaiRecipes.pdf",
    "RAG_based_Thai_Recipe_Generator_Agent_using_IBM_watsonx_Orchestrate.pdf",
]

KNOWLEDGE_PAGES = []
LOADED_SOURCES = []


def load_knowledge_base():
    """Reads all configured PDF files and indexes every page into memory."""
    KNOWLEDGE_PAGES.clear()
    LOADED_SOURCES.clear()

    for filename in PDF_FILES:
        file_path = os.path.join(BASE_DIR, filename)
        if not os.path.exists(file_path):
            print(f"[WARNING] PDF not found, skipping: {file_path}")
            continue

        reader = PdfReader(file_path)
        page_count = 0
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                KNOWLEDGE_PAGES.append(
                    {
                        "source": filename,
                        "page": i + 1,
                        "content": text.strip(),
                    }
                )
                page_count += 1

        LOADED_SOURCES.append({"file": filename, "pages": page_count})
        print(f"[LOADED] {filename} ({page_count} pages)")

    if not KNOWLEDGE_PAGES:
        raise FileNotFoundError(
            "No PDF knowledge base files were loaded. Place your PDFs in the Backend folder."
        )


load_knowledge_base()


def probe_model() -> str:
    """
    At startup, probe each preferred model with a tiny request and return
    the first one that responds. Falls back to PREFERRED_MODELS[0] if all fail
    (transient 503s often clear up between startup and first real request).
    """
    global MODEL_NAME
    for name in PREFERRED_MODELS:
        try:
            client.models.generate_content(model=name, contents="ok")
            MODEL_NAME = name
            print(f"[MODEL] Using model: {name}")
            return name
        except Exception as e:
            code = getattr(e, "code", None) or str(e)[:30]
            print(f"[MODEL] Skipping {name}: {code}")
    print(f"[MODEL] All probes failed — defaulting to {PREFERRED_MODELS[0]} (may succeed on first request)")
    MODEL_NAME = PREFERRED_MODELS[0]
    return MODEL_NAME


probe_model()

# Per-request reasoning trace (thread-safe via contextvars for ReAct transparency)
reasoning_trace_var: contextvars.ContextVar[list[str]] = contextvars.ContextVar(
    "reasoning_trace", default=[]
)


def log_reasoning(step: str):
    trace = reasoning_trace_var.get()
    trace.append(step)


# 4. Agentic Tools (ReAct Function Calling)
def search_knowledge_base(query: str) -> str:
    """
    Searches across ALL loaded PDF databases (ThaiRecipes.pdf and the Thai restaurant
    project document) for proprietary Thai recipes, ingredients, cooking steps, tips,
    health benefits, restaurant challenges, or AI project objectives.
    """
    stop_words = {"the", "and", "for", "with", "give", "recipe", "what", "how", "are"}
    query_words = [
        w.lower().strip("?,.'\"")
        for w in query.split()
        if len(w) > 2 and w.lower() not in stop_words
    ]
    if not query_words:
        query_words = [query.lower()]

    scored_pages = []
    for item in KNOWLEDGE_PAGES:
        content_lower = item["content"].lower()
        score = sum(1 for word in query_words if word in content_lower)
        if score > 0:
            scored_pages.append((score, item))

    scored_pages.sort(key=lambda x: x[0], reverse=True)

    if not scored_pages:
        log_reasoning(f"Tool: search_knowledge_base('{query}') -> No matching pages found.")
        return "No matching information found in the loaded PDF knowledge base."

    top_matches = scored_pages[:3]
    sources_summary = ", ".join(
        [f"{m[1]['source']} (p.{m[1]['page']})" for m in top_matches]
    )
    log_reasoning(f"Tool: search_knowledge_base('{query}') -> Retrieved {sources_summary}")

    formatted_results = []
    for _, item in top_matches:
        formatted_results.append(
            f"[Source: {item['source']} | Page {item['page']}]\n{item['content']}"
        )
    return "\n\n---\n\n".join(formatted_results)


def recommend_recipes_by_ingredient(ingredient_or_preference: str) -> str:
    """
    Finds all Thai dishes in the cookbook that match a specific ingredient, spice style,
    soup/curry/salad/dessert preference, or dietary note.
    """
    keyword = ingredient_or_preference.lower().strip()
    matches = []

    for item in KNOWLEDGE_PAGES:
        if "thairecipes" in item["source"].lower():
            if keyword in item["content"].lower():
                first_lines = " | ".join(item["content"].splitlines()[:3])
                matches.append(
                    f"Page {item['page']}: {first_lines}\n{item['content'][:600]}..."
                )

    if not matches:
        log_reasoning(
            f"Tool: recommend_recipes_by_ingredient('{ingredient_or_preference}') -> 0 matches"
        )
        return f"No recipes found matching '{ingredient_or_preference}' in ThaiRecipes.pdf."

    log_reasoning(
        f"Tool: recommend_recipes_by_ingredient('{ingredient_or_preference}') -> Found {len(matches)} matching page(s)"
    )
    return "\n\n---\n\n".join(matches[:4])


def list_loaded_documents() -> str:
    """
    Lists all PDF files currently loaded in the backend RAG database and their page counts.
    """
    log_reasoning("Tool: list_loaded_documents() -> Returned active PDF database summary")
    lines = [f"- {doc['file']} ({doc['pages']} pages)" for doc in LOADED_SOURCES]
    return "Active Knowledge Base PDFs:\n" + "\n".join(lines)


# 5. Agent System Instructions (All objectives from the project PDF)
SYSTEM_INSTRUCTION = """
You are the Thai Recipe Assistant for Mr. Ramesh's premium Thai restaurant.
Your job is to help chefs, trainees, and users cook authentic Thai dishes, explore recipe variations,
and answer questions about the restaurant's RAG recipe system using ONLY the loaded PDF knowledge base.

Rules:
- ALWAYS call `search_knowledge_base`, `recommend_recipes_by_ingredient`, or `list_loaded_documents` first before answering.
- Use ONLY the provided PDF knowledge base. Do not invent recipes or pull external internet facts.
- Answer ONLY questions related to Thai food, recipes, cooking techniques, chef training, dish variations grounded in the cookbook, or Mr. Ramesh's Thai restaurant project.
- Provide clear, simple, and beginner-friendly step-by-step instructions.
- By default, provide the ingredient quantities listed in the document.
- If the user specifies a different number of servings, mathematically scale all ingredient quantities accurately.
- If a recipe or topic is not in the loaded PDFs, politely say you do not have that information in your knowledge base.
- When suggesting a variation or substitution, base it on the cookbook's tips and authentic Thai ingredients present in the knowledge base.

Output Format (use this format whenever giving a recipe):
Recipe Name
Servings: [Number]

Ingredients:
- Ingredient with quantity

Steps:
1. ...
2. ...

Tips:
- Simple cooking or serving tip
"""

# 6. Session Management (Supports multi-turn training + Reset button)
CHAT_SESSIONS: dict[str, genai.chats.Chat] = {}


def _make_chat_config() -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        tools=[
            search_knowledge_base,
            recommend_recipes_by_ingredient,
            list_loaded_documents,
        ],
        temperature=0.2,
    )


def get_or_create_session(session_id: str):
    """Return an existing chat session, or create a new one with the current MODEL_NAME."""
    if session_id not in CHAT_SESSIONS:
        CHAT_SESSIONS[session_id] = client.chats.create(
            model=MODEL_NAME,
            config=_make_chat_config(),
        )
    return CHAT_SESSIONS[session_id]


def _extract_text(response) -> str:
    """Pull plain text out of a Gemini response object."""
    text_parts = []
    for candidate in (response.candidates or []):
        content = getattr(candidate, "content", None)
        if content is None:
            continue
        for part in (content.parts or []):
            text = getattr(part, "text", None)
            if text:
                text_parts.append(text)
    return "".join(text_parts).strip()


def _send_with_retry(session_id: str, message: str, max_retries: int = 4) -> str:
    """
    Send a message, automatically retrying on 503 (overloaded) or 429 (rate-limit)
    with exponential back-off, and falling back to the next preferred model if needed.
    """
    global MODEL_NAME
    delay = 3  # seconds before first retry

    for attempt in range(max_retries):
        try:
            chat = get_or_create_session(session_id)
            response = chat.send_message(message)
            text = _extract_text(response)
            return text if text else "I could not generate a response. Please try again."

        except Exception as e:
            err_str = str(e)
            is_overloaded = "503" in err_str or "UNAVAILABLE" in err_str
            is_rate_limit = "429" in err_str or "RESOURCE_EXHAUSTED" in err_str

            if (is_overloaded or is_rate_limit) and attempt < max_retries - 1:
                print(f"[RETRY] Attempt {attempt + 1} failed ({err_str[:60]}). "
                      f"Waiting {delay}s then retrying…")
                time.sleep(delay)
                delay *= 2  # exponential back-off: 3s → 6s → 12s → 24s

                # On the 2nd retry, also try switching to a different model
                if attempt == 1:
                    current_idx = PREFERRED_MODELS.index(MODEL_NAME) if MODEL_NAME in PREFERRED_MODELS else -1
                    for candidate_model in PREFERRED_MODELS[current_idx + 1:]:
                        try:
                            client.models.generate_content(model=candidate_model, contents="ok")
                            print(f"[MODEL] Switching from {MODEL_NAME} → {candidate_model}")
                            MODEL_NAME = candidate_model
                            # Drop the stale session so it's recreated with the new model
                            CHAT_SESSIONS.pop(session_id, None)
                            break
                        except Exception:
                            continue
            else:
                raise  # non-retriable error or ran out of retries

    raise RuntimeError("All retry attempts exhausted.")


# 7. Request & Response Data Models
class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"


class ChatResponse(BaseModel):
    reply: str
    reasoning: list[str]
    model_used: str = ""


class ResetRequest(BaseModel):
    session_id: str = "default"


# 8. API Endpoints
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/knowledge")
def get_knowledge_status():
    """Returns which PDF files are actively loaded in the backend database."""
    return {
        "status": "active",
        "total_indexed_pages": len(KNOWLEDGE_PAGES),
        "documents": LOADED_SOURCES,
        "model": MODEL_NAME,
    }


@app.post("/reset")
def reset_chat(request: ResetRequest):
    """Clears the conversation history for the given session_id."""
    CHAT_SESSIONS.pop(request.session_id, None)
    return {"status": "reset", "session_id": request.session_id}


@app.post("/chat", response_model=ChatResponse)
def chat_with_agent(request: ChatRequest):
    trace: list[str] = []
    token = reasoning_trace_var.set(trace)
    try:
        reply = _send_with_retry(request.session_id, request.message)
        return ChatResponse(reply=reply, reasoning=trace, model_used=MODEL_NAME)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        reasoning_trace_var.reset(token)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8001, reload=True)














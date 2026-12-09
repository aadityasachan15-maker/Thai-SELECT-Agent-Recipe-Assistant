import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pypdf import PdfReader
from dotenv import load_dotenv
from google import genai
from google.genai import types

# 1. Load environment variables (.env)
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

# 2. Initialize FastAPI app & Gemini Client
app = FastAPI(title="Thai SELECT Agentic Recipe API")
client = genai.Client(api_key=API_KEY)

# Enable CORS so the frontend (index.html) can talk to this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. Load and index the PDF Knowledge Base (RAG)
PDF_PATH = "ThaiRecipes.pdf"
RECIPE_PAGES = []

def load_knowledge_base():
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"{PDF_PATH} not found in the backend folder.")
    reader = PdfReader(PDF_PATH)
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            RECIPE_PAGES.append({"page": i + 1, "content": text})

    load_knowledge_base()

# 4. Define the Agent's Tool (Function Calling for ReAct behavior)
def search_thai_cookbook(query: str) -> str:
    """
    Searches the proprietary Thai SELECT Cookbook PDF for recipes, ingredients,
    cooking steps, spice levels, or tips matching the user's query.
    """
    query_words = [w.lower() for w in query.split() if len(w) > 2]
    scored_pages = []

    for item in RECIPE_PAGES:
        content_lower = item["content"].lower()
        score = sum(1 for word in query_words if word in content_lower)
        if score > 0:
            scored_pages.append((score, item["content"]))

    # Sort by highest keyword match and return top 2 relevant pages
    scored_pages.sort(key=lambda x: x[0], reverse=True)
    if not scored_pages:
        return "No matching recipe found in the Thai SELECT Cookbook."

    top_results = "\n\n---\n\n".join([page[1] for page in scored_pages[:2]])
    return top_results

# 5. Agent System Instructions (Directly from IBM watsonx Orchestrate rules)
SYSTEM_INSTRUCTION = """
You are a Thai Recipe Assistant.
Your job is to help users cook authentic Thai dishes using information from the provided knowledge base ONLY.

Rules:
- ALWAYS use the `search_thai_cookbook` tool first to look up recipes before answering.
- Answer ONLY Thai food and recipe-related questions.
- Use ONLY the provided knowledge base. Do not use external knowledge.
- Provide clear, simple, and beginner-friendly instructions.
- By default, provide ingredient quantities from the document.
- If the user specifies a different number of servings, mathematically adjust all ingredient quantities accurately.
- If a recipe is not available in the knowledge base, politely say you do not have that information.

Output Format:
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

# 6. Request & Response Data Models
class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    reply: str

# 7. API Endpoint
@app.post("/chat", response_model=ChatResponse)
async def chat_with_agent(request: ChatRequest):
    try:
        # Gemini automatically handles the ReAct loop (deciding to call the tool,
        # reading the retrieved PDF text, and generating the final formatted answer)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=request.message,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                tools=[search_thai_cookbook],
                temperature=0.2,  # Low temperature keeps it strictly factual to the PDF
            ),
        )
        return ChatResponse(reply=response.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
        if __name__ == "__main__":
         import uvicorn
         uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
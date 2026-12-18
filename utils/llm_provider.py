import os
from functools import lru_cache
from dotenv import load_dotenv
from loguru import logger
 
load_dotenv()
 
# ── Retry configuration ───────────────────────────────────────────
class LLMServiceError(RuntimeError):
    """An error safe to show to the user without exposing provider details."""


def invoke_with_fallback(prompt_template: str, inputs: dict, temp: float = 0.3) -> str:
    """Try each configured provider once, without blocking the UI on long retries."""
    from langchain_core.prompts import PromptTemplate

    prompt = PromptTemplate(input_variables=list(inputs.keys()), template=prompt_template)
    providers = [("Groq", _groq_llm(temp)), ("Gemini", _gemini_llm(temp))]
    available = [(name, llm) for name, llm in providers if llm is not None]
    if not available:
        raise LLMServiceError("No AI provider is configured. Add a valid Groq or Google API key.")

    failures = []
    for name, llm in available:
        try:
            result = (prompt | llm).invoke(inputs)
            content = result.content if hasattr(result, "content") else str(result)
            if isinstance(content, list):
                content = "\n".join(str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in content)
            if str(content).strip():
                return str(content).strip()
            raise ValueError("empty response")
        except Exception as exc:
            log = logger.debug if str(exc) == "empty response" else logger.warning
            log(f"{name} request failed: {type(exc).__name__}")
            failures.append(str(exc).lower())

    if any(any(token in error for token in ("401", "403", "invalid api key", "authentication")) for error in failures):
        raise LLMServiceError("The AI provider rejected an API key. Check the keys in your .env file.")
    if any(any(token in error for token in ("429", "quota", "rate limit", "rate_limit", "resource_exhausted")) for error in failures):
        raise LLMServiceError("The AI provider is rate limited or out of quota. Please try later or check your API quotas.")
    raise LLMServiceError("The AI provider could not complete the request. Check your connection and the app logs.")


def stream_with_fallback(prompt_text: str, temp: float = 0.2):
    """Yield provider tokens as they arrive; fall back before the first token."""
    providers = [("Groq", _groq_llm(temp)), ("Gemini", _gemini_llm(temp))]
    available = [(name, llm) for name, llm in providers if llm is not None]
    if not available:
        raise LLMServiceError("No AI provider is configured. Add a valid Groq or Google API key.")
    errors = []
    for name, llm in available:
        emitted = False
        try:
            for chunk in llm.stream(prompt_text):
                content = chunk.content if hasattr(chunk, "content") else str(chunk)
                if isinstance(content, list):
                    content = "".join(str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in content)
                if content:
                    emitted = True
                    yield str(content)
            if emitted:
                return
            raise ValueError("empty response")
        except Exception as exc:
            log = logger.debug if str(exc) == "empty response" else logger.warning
            log(f"{name} streaming request failed: {type(exc).__name__}")
            if emitted:
                raise LLMServiceError("The AI connection stopped during this answer. Please try again.") from exc
            errors.append(str(exc).lower())
    if any(any(token in error for token in ("401", "403", "invalid api key", "authentication")) for error in errors):
        raise LLMServiceError("The AI provider rejected an API key. Check the keys in your .env file.")
    if any(any(token in error for token in ("429", "quota", "rate limit", "rate_limit", "resource_exhausted")) for error in errors):
        raise LLMServiceError("The AI provider is rate limited or out of quota. Please try later or check your API quotas.")
    raise LLMServiceError("The AI provider could not complete the request. Check your connection and the app logs.")
 
 
# ── Cached LLM instances ──────────────────────────────────────────
 
@lru_cache(maxsize=8)
def _groq_llm(temperature: float = 0.3):
    key = os.getenv("GROQ_API_KEY", "")
    if not key or key in ["your_groq_key_here", ""]:
        return None
    try:
        from langchain_groq import ChatGroq
        llm = ChatGroq(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
            groq_api_key=key,
            temperature=temperature,
            max_tokens=3072,
        )
        logger.info("[LLM] Groq instance cached")
        return llm
    except Exception as e:
        logger.warning(f"[LLM] Groq init failed: {type(e).__name__}")
        return None
 
 
@lru_cache(maxsize=8)
def _gemini_llm(temperature: float = 0.3):
    key = os.getenv("GOOGLE_API_KEY", "")
    if not key or key == "your_google_api_key_here":
        return None
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
        llm = ChatGoogleGenerativeAI(
            model="models/gemini-2.5-flash",
            google_api_key=key,
        )
        logger.info("[LLM] Gemini 2.5 Flash instance cached")
        return llm
    except Exception as e:
        logger.warning(f"[LLM] Gemini init failed: {type(e).__name__}")
        return None
 
 
def get_shared_llm(temperature: float = 0.3):
    """
    Return the best available cached LLM.
    Priority: Groq → Gemini → raise error.
    """
    groq = _groq_llm(temperature)
    if groq is not None:
        logger.debug("[LLM] Using Groq")
        return groq
 
    gemini = _gemini_llm(temperature)
    if gemini is not None:
        logger.debug("[LLM] Using Gemini fallback")
        return gemini
 
    raise RuntimeError(
        "No LLM available. Please set GROQ_API_KEY or GOOGLE_API_KEY in your .env file."
    )
 
 
# ── Retry wrapper ─────────────────────────────────────────────────
 
def llm_call(prompt_template: str, inputs: dict, temp: float = 0.3) -> str:
    """Run a prompt through the first available provider, then the fallback."""
    return invoke_with_fallback(prompt_template, inputs, temp)

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str = Field(..., description="Conversation/session id")
    message: str
    system: Optional[str] = None
    max_tokens: int = 256
    temperature: float = 0.3
    top_p: float = 0.9
    max_history_turns: int = 8


class OpenAIChatRequest(BaseModel):
    model: str = "CoreLLM Small"
    messages: List[Dict[str, Any]]
    stream: bool = True
    max_tokens: int = 256
    temperature: float = 0.3
    top_p: float = 0.9

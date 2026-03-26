# ╔══════════════════╗
# ║  Created by G/C  ║
# ╚══════════════════╝
from typing import Dict, List


def _render_phi3(messages: List[Dict[str, str]]) -> str:
    parts = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        parts.append(f"<|{role}|>{content}<|end|>")
    parts.append("<|assistant|>")
    return "\n".join(parts)


def _render_generic(messages: List[Dict[str, str]]) -> str:
    parts = []
    for msg in messages:
        role = msg.get("role", "user").capitalize()
        content = msg.get("content", "")
        parts.append(f"{role}: {content}")
    parts.append("Assistant:")
    return "\n".join(parts)


def _render(messages: List[Dict[str, str]], template: str) -> str:
    if template == "phi3":
        return _render_phi3(messages)
    return _render_generic(messages)


def build_prompt(system: str, history: List[Dict[str, str]], user_message: str, template: str) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})
    return _render(messages, template)


def build_prompt_from_messages(messages: List[dict], template: str) -> str:
    return _render(messages, template)

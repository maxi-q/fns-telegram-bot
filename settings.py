import os

from langchain_mistralai import ChatMistralAI


def configure_model():
    if not os.getenv("MISTRAL_API_KEY"):
        raise RuntimeError("Укажи MISTRAL_API_KEY в локальном .env.")
    return ChatMistralAI(
        model=os.getenv("MISTRAL_MODEL", "mistral-small-latest"),
        temperature=0,
        max_tokens=260,
        timeout=35,
        max_retries=1,
    )

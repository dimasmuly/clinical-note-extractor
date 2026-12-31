"""Interchangeable models behind one method: complete(note_id, messages) -> Reply."""
import json
import os
from dataclasses import dataclass
from pathlib import Path

import openai
from dotenv import load_dotenv

from prompt import SYSTEM_PROMPT
from schema import ClinicalExtraction

load_dotenv(Path(__file__).parent / ".env")  # API keys live here, never in git

GROQ_MODEL = "openai/gpt-oss-120b"  # open-weight, Apache 2.0
# USD per 1M tokens (input, output). Cached list prices; check before relying on them.
PRICES = {
    GROQ_MODEL: (0.33, 0.71),  # list price; the free plan is not billed
}


class ModelError(Exception):
    """The model gave no usable answer (refusal, cut-off, API failure)."""


@dataclass
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    stop_reason: str = "end_turn"


class GroqBackend:
    """Open-weight model through Groq's OpenAI-compatible API (free plan is enough)."""
    name = "groq"
    model = GROQ_MODEL

    def __init__(self) -> None:
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise SystemExit("GROQ_API_KEY is missing. Copy .env.example to .env and fill it in.")
        self.client = openai.OpenAI(
            api_key=key, base_url="https://api.groq.com/openai/v1", max_retries=5
        )
        self.schema = ClinicalExtraction.model_json_schema()

    def complete(self, note_id: str, messages: list[dict]) -> Reply:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}, *messages],
                temperature=0,
                max_completion_tokens=3000,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "extraction", "strict": True, "schema": self.schema},
                },
            )
        except (openai.AuthenticationError, openai.BadRequestError):
            raise  # our setup is wrong: stop loudly
        except openai.APIError as error:
            raise ModelError(f"API failure: {type(error).__name__}") from error

        choice, usage = response.choices[0], response.usage
        stop_reason = "end_turn" if choice.finish_reason == "stop" else choice.finish_reason
        return Reply(choice.message.content or "", usage.prompt_tokens,
                     usage.completion_tokens, stop_reason)


class MockBackend:
    """Replays hand-written replies from data/mock_replies.json. It is NOT a model.

    note_05 deliberately starts with a hallucination ("Metformin 1000 mg"), so an
    offline run shows the grounding check rejecting it and the retry correcting it.
    """
    name = "mock"
    model = GROQ_MODEL  # only used to price the estimated tokens

    def __init__(self) -> None:
        path = Path(__file__).parent / "data" / "mock_replies.json"
        self.replies = json.loads(path.read_text(encoding="utf-8"))

    def complete(self, note_id: str, messages: list[dict]) -> Reply:
        if note_id not in self.replies:
            raise ModelError(f"mock has no reply for {note_id}")
        attempt = sum(m["role"] == "user" for m in messages) - 1
        options = self.replies[note_id]
        text = json.dumps(options[min(attempt, len(options) - 1)], ensure_ascii=False)
        prompt_chars = len(SYSTEM_PROMPT) + sum(len(m["content"]) for m in messages)
        return Reply(text, prompt_chars // 4, len(text) // 4)  # rough: 4 chars per token


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICES[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000

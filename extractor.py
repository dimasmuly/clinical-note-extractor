"""Core loop: ask -> validate schema -> check grounding -> retry with feedback -> fallback."""
import time
from dataclasses import dataclass, field

from pydantic import ValidationError

from backends import ModelError, cost_usd
from grounding import find_problems
from prompt import retry_message, user_message
from schema import ClinicalExtraction

MAX_ATTEMPTS = 3


@dataclass
class Outcome:
    extraction: ClinicalExtraction
    used_fallback: bool = False
    attempts: int = 0
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    rejections: list[list[str]] = field(default_factory=list)  # why each attempt failed


def fallback() -> ClinicalExtraction:
    """Safe result when nothing passed: empty, and loudly marked for a human."""
    return ClinicalExtraction(
        symptoms=[], medications=[], allergies_or_warnings=[], follow_up_actions=[],
        uncertainty_flags=[
            "AUTOMATISCHE EXTRAKTION FEHLGESCHLAGEN - Notiz manuell durch Arzt pruefen"
        ],
    )


def check(raw: str, note_text: str) -> tuple[ClinicalExtraction | None, list[str]]:
    """Return (extraction, problems). It is only acceptable if problems is empty."""
    try:
        extraction = ClinicalExtraction.model_validate_json(raw)
    except ValidationError as error:
        return None, [f"{'.'.join(map(str, e['loc'])) or 'JSON'}: {e['msg']}" for e in error.errors()]
    return extraction, find_problems(extraction, note_text)


def extract(note: dict, backend) -> Outcome:
    outcome = Outcome(extraction=fallback(), used_fallback=True)
    messages = [{"role": "user", "content": user_message(note["text"])}]
    start = time.perf_counter()

    while outcome.attempts < MAX_ATTEMPTS:
        outcome.attempts += 1
        try:
            reply = backend.complete(note["id"], messages)
        except ModelError as error:
            outcome.rejections.append([str(error)])
            break  # the SDK already retried network errors

        outcome.input_tokens += reply.input_tokens
        outcome.output_tokens += reply.output_tokens

        if reply.stop_reason != "end_turn":  # refusal, max_tokens, schema failure
            outcome.rejections.append([f"stopped early: {reply.stop_reason}"])
            continue  # discard the partial text and ask again

        extraction, problems = check(reply.text, note["text"])
        if not problems:
            outcome.extraction, outcome.used_fallback = extraction, False
            break

        outcome.rejections.append(problems)
        messages += [
            {"role": "assistant", "content": reply.text or "(empty)"},
            {"role": "user", "content": retry_message(problems)},
        ]

    outcome.latency_s = time.perf_counter() - start
    outcome.cost_usd = cost_usd(backend.model, outcome.input_tokens, outcome.output_tokens)
    return outcome

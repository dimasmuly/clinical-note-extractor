"""Extract all notes: python run.py [--backend mock|groq]"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

from backends import GroqBackend, MockBackend
from extractor import extract

ROOT = Path(__file__).parent
NOTES = ROOT / "data" / "clinical_notes.json"
BACKENDS = {"mock": MockBackend, "groq": GroqBackend}
RESULTS = ROOT / "outputs" / "results.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, default="mock")
    args = parser.parse_args()
    backend = BACKENDS[args.backend]()

    notes = json.loads(NOTES.read_text(encoding="utf-8"))
    results = []
    print(f"backend={backend.name}  priced as {backend.model}")
    if backend.name == "mock":
        print("Replies are hand-written; tokens/cost are estimates and latency is not a model's.")
    print(f"\n{'note':<9}{'result':<10}{'tries':<7}{'latency':<11}{'tokens in/out':<16}cost")

    for note in notes:
        outcome = extract(note, backend)
        result = "FALLBACK" if outcome.used_fallback else "ok"
        tokens = f"{outcome.input_tokens}/{outcome.output_tokens}"
        print(f"{note['id']:<9}{result:<10}{outcome.attempts:<7}"
              f"{outcome.latency_s:<11.3f}{tokens:<16}${outcome.cost_usd:.5f}")
        for number, problems in enumerate(outcome.rejections, start=1):
            for problem in problems:
                print(f"    attempt {number} rejected: {problem}")

        record = asdict(outcome)
        record["extraction"] = outcome.extraction.model_dump()
        results.append({"note_id": note["id"], **record})

    print(f"\ntotal cost: ${sum(r['cost_usd'] for r in results):.5f}")
    RESULTS.parent.mkdir(exist_ok=True)
    payload = {"backend": backend.name, "model": backend.model, "results": results}
    RESULTS.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written to {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

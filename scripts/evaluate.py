"""Evalúa si el chatbot responde solo con la información guardada.

Uso (desde la raíz del proyecto):
    python scripts/evaluate.py                       # evaluación completa
    python scripts/evaluate.py --output eval_results.json
    python scripts/evaluate.py --calibrate           # solo búsqueda: sugiere el umbral

Métricas:
    - out_of_domain: % de preguntas fuera del tema que reciben el mensaje de
      "no tengo información" (lo ideal es 100 %).
    - in_domain / followup / fixed: % de respuestas correctas (contienen los
      datos esperados y no rechazan la pregunta).
    - falsos rechazos: preguntas del tema que el bot rechazó.

El script también funciona con la versión anterior del pipeline, para comparar
antes y después (ver README).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import unicodedata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

DEFAULT_QUESTIONS = PROJECT_ROOT / "tests" / "eval_questions.jsonl"
FALLBACK_MARKERS = ["no tengo informacion", "no cuento con informacion suficiente"]


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFD", (text or "").lower())
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def is_fallback(answer: str) -> bool:
    normalized = normalize(answer)
    return any(marker in normalized for marker in FALLBACK_MARKERS)


def load_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def grade(item: dict, answer: str) -> tuple[bool, str]:
    normalized = normalize(answer)
    for banned in item.get("must_not_include", []):
        if normalize(banned) in normalized:
            return False, f"menciona «{banned}»"

    if item["expect"] == "fallback":
        return (True, "rechazó") if is_fallback(answer) else (False, "respondió algo fuera de la base")

    if is_fallback(answer):
        return False, "rechazó una pregunta del tema"
    for alternatives in item.get("must_include", []):
        if not any(normalize(option) in normalized for option in alternatives):
            return False, f"falta «{' / '.join(alternatives)}»"
    return True, "correcta"


def ask(item: dict) -> dict:
    from rag import pipeline

    if hasattr(pipeline, "chatbot_response_with_sources"):
        return pipeline.chatbot_response_with_sources(item["question"], history=item.get("history", []))
    # Versión anterior del pipeline: solo devuelve texto.
    return {"answer": pipeline.chatbot_response(item["question"], history=item.get("history", [])), "sources": []}


def run_evaluation(questions: list[dict], output: Path | None) -> None:
    results = []
    for item in questions:
        start = time.perf_counter()
        response = ask(item)
        elapsed = time.perf_counter() - start
        passed, reason = grade(item, response["answer"])
        results.append({**item, "answer": response["answer"], "sources": response.get("sources", []),
                        "passed": passed, "reason": reason, "seconds": round(elapsed, 2)})
        mark = "✅" if passed else "❌"
        print(f"{mark} [{item['id']}] {item['question']}\n    → {response['answer'][:160]!r} ({reason}, {elapsed:.1f}s)")

    print("\n─── Resumen ───")
    for category in ["in_domain", "followup", "fixed", "out_of_domain"]:
        subset = [r for r in results if r["category"] == category]
        if subset:
            ok = sum(r["passed"] for r in subset)
            print(f"{category:14} {ok}/{len(subset)}  ({100 * ok / len(subset):.0f} %)")
    false_refusals = [r for r in results if r["expect"] == "answer" and is_fallback(r["answer"])]
    leaks = [r for r in results if r["expect"] == "fallback" and not is_fallback(r["answer"])]
    total_ok = sum(r["passed"] for r in results)
    print(f"{'total':14} {total_ok}/{len(results)}  ({100 * total_ok / len(results):.0f} %)")
    print(f"Falsos rechazos: {len(false_refusals)}  |  Respuestas fuera de la base: {len(leaks)}")

    if output:
        output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Resultados guardados en {output}")


def run_calibration(questions: list[dict]) -> None:
    """Muestra el mejor puntaje de búsqueda por pregunta y sugiere un umbral."""
    from rag.pipeline import get_chatbot

    bot = get_chatbot()
    if not hasattr(bot, "retrieve_scored"):
        raise SystemExit("--calibrate solo funciona con la versión nueva del pipeline.")

    scored = {"answer": [], "fallback": []}
    for item in questions:
        if item["category"] not in {"in_domain", "out_of_domain"}:
            continue
        results = bot.retrieve_scored(item["question"])
        best = results[0] if results else {"score": 0.0, "title": "-"}
        scored[item["expect"]].append(best["score"])
        print(f"{best['score']:.3f}  [{item['id']}] {item['question']}  →  {best.get('title', '')}")

    if not scored["answer"] or not scored["fallback"]:
        return
    lowest_in = min(scored["answer"])
    highest_out = max(scored["fallback"])
    print(f"\nPuntaje más bajo del tema: {lowest_in:.3f} | más alto fuera del tema: {highest_out:.3f}")
    if lowest_in > highest_out:
        print(f"Umbral sugerido: {(lowest_in + highest_out) / 2:.3f} (separa los dos grupos por completo)")
    else:
        print("Los grupos se cruzan: el umbral solo no basta; la instrucción al modelo y la "
              "verificación por frase cubren el resto. Elige un valor que no rechace preguntas del tema.")
    print("Configúralo con la variable de entorno RAG_RERANK_MIN_SCORE (o RAG_DENSE_MIN_SCORE sin reranker).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--only", help="Filtra por categoría (in_domain, out_of_domain, followup, fixed)")
    args = parser.parse_args()

    questions = load_questions(args.questions)
    if args.only:
        questions = [q for q in questions if q["category"] == args.only]

    if args.calibrate:
        run_calibration(questions)
    else:
        run_evaluation(questions, args.output)


if __name__ == "__main__":
    main()

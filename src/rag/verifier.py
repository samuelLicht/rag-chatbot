"""Checks that each sentence of an answer is supported by the retrieved chunks.

Uses a multilingual NLI model: for every sentence we ask "does this chunk
entail this sentence?". Sentences that no chunk supports are removed, so a
made-up detail never reaches the user even if the LLM wrote it.
"""
from __future__ import annotations

import re
import unicodedata

from rag.embeddings import resolve_model_path

# Very short sentences such as "¡Claro!" carry no facts and are kept as they are,
# unless they hold a number or a content word ("70 empresas.", "Dura 6 meses.").
_MIN_FACT_WORDS = 4
# A sentence whose content words and numbers almost all appear in the chunks is
# supported even when the NLI model is unsure (for example a spelling slip).
_LEXICAL_SUPPORT = 0.85
_FILLER_WORDS = {
    "claro", "gracias", "hola", "saludos", "perfecto", "excelente", "supuesto", "listo", "bueno",
    "genial", "encantado", "encantada", "gusto", "ayudarte", "ayudar", "pregunta",
}
_STOPWORDS = {
    "que", "es", "son", "la", "el", "lo", "los", "las", "de", "del", "en", "por", "para", "con", "como",
    "su", "sus", "a", "al", "y", "e", "o", "u", "no", "si", "un", "una", "uno", "unos", "unas", "este",
    "esta", "estos", "estas", "ese", "esa", "se", "le", "les", "mas", "muy", "tambien", "tiene", "tienen",
}


class AnswerVerifier:
    def __init__(self, model_name: str, local_files_only: bool = True, min_entailment: float = 0.5) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as error:
            raise ImportError("Instala torch y transformers para verificar respuestas.") from error

        model_path = resolve_model_path(model_name, local_files_only)
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=local_files_only)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=local_files_only)
        self.model.eval()
        self.min_entailment = min_entailment
        labels = {idx: name.lower() for idx, name in self.model.config.id2label.items()}
        self.entailment_index = next(idx for idx, name in labels.items() if "entail" in name)

    def entailment_scores(self, premises: list[str], hypothesis: str) -> list[float]:
        pairs_premises = premises
        pairs_hypotheses = [hypothesis] * len(premises)
        encoded = self.tokenizer(
            pairs_premises,
            pairs_hypotheses,
            truncation="only_first",
            max_length=512,
            padding=True,
            return_tensors="pt",
        )
        with self._torch.no_grad():
            logits = self.model(**encoded).logits
        probabilities = self._torch.softmax(logits, dim=-1)[:, self.entailment_index]
        return [float(p) for p in probabilities]

    def filter_supported(self, answer: str, chunks: list[str]) -> tuple[str, list[dict]]:
        """Return the answer with unsupported sentences removed, plus a report."""
        return filter_supported_sentences(answer, chunks, self.entailment_scores, self.min_entailment)


def filter_supported_sentences(answer: str, chunks: list[str], score_fn, min_entailment: float) -> tuple[str, list[dict]]:
    """Keep only sentences whose best entailment score reaches min_entailment.

    score_fn(premises, hypothesis) -> list of probabilities. It is a parameter
    so the logic can be tested without downloading a model.
    """
    premises = [c for c in chunks if c.strip()]
    if not premises:
        return "", []

    # Each chunk is checked on its own. Joining chunks would let a sentence borrow a
    # fact from one section and attach it to another ("Comparte Liderazgo dura 12 meses"
    # when only ESTRUCTURA lasts 12 months).

    kept: list[str] = []
    report: list[dict] = []
    has_fact = False
    for sentence in split_answer_sentences(answer):
        if _is_filler(sentence):
            kept.append(sentence)
            report.append({"sentence": sentence, "score": None, "kept": True, "filler": True})
            continue
        if _is_literal_copy(sentence, chunks):
            kept.append(sentence)
            has_fact = True
            report.append({"sentence": sentence, "score": 1.0, "kept": True})
            continue

        if not _numbers_supported(sentence, chunks):
            # A number that no chunk contains is invented, whatever the NLI model says.
            report.append({"sentence": sentence, "score": 0.0, "kept": False})
            continue

        score = max(score_fn(premises, _strip_list_marker(sentence)))
        is_supported = score >= min_entailment or _lexical_support(sentence, chunks) >= _LEXICAL_SUPPORT
        report.append({"sentence": sentence, "score": round(score, 3), "kept": is_supported})
        if is_supported:
            kept.append(sentence)
            has_fact = True

    # Only filler survived: nothing factual was supported.
    if not has_fact:
        return "", report

    return _join_sentences(kept), report


def _content_words(sentence: str) -> list[str]:
    return [w for w in _normalize(_strip_list_marker(sentence)).split()
            if not w.isdigit() and len(w) > 2 and w not in _STOPWORDS]


def _is_filler(sentence: str) -> bool:
    """Short courtesy phrases with no number and no content word, like "¡Claro!"."""
    words = re.findall(r"\w+", sentence)
    if len(words) >= _MIN_FACT_WORDS or re.search(r"\d", sentence):
        return False
    return all(w in _FILLER_WORDS for w in _content_words(sentence))


def _numbers_supported(sentence: str, chunks: list[str]) -> bool:
    """Every number in the sentence must appear in one same chunk."""
    numbers = re.findall(r"\d+(?:[.,]\d+)*", sentence)
    if not numbers:
        return True
    return any(all(number in chunk for number in numbers) for chunk in chunks)


def _lexical_support(sentence: str, chunks: list[str]) -> float:
    words = _content_words(sentence)
    if not words:
        return 0.0
    chunk_words = set(_normalize(" ".join(chunks)).split())
    return sum(1 for w in words if w in chunk_words) / len(words)


def split_answer_sentences(answer: str) -> list[str]:
    """Split by sentence end and by list lines, keeping list markers."""
    sentences: list[str] = []
    for line in answer.split("\n"):
        line = line.strip()
        if not line:
            continue
        if re.match(r"^([-*•]|\d+[.)])\s+", line):
            sentences.append(line)
            continue
        sentences.extend(s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip())
    return sentences


def _join_sentences(sentences: list[str]) -> str:
    result = ""
    for sentence in sentences:
        is_list_item = bool(re.match(r"^([-*•]|\d+[.)])\s+", sentence))
        if not result:
            result = sentence
        elif is_list_item:
            result += "\n" + sentence
        elif re.match(r"^([-*•]|\d+[.)])\s+", result.split("\n")[-1]):
            result += "\n\n" + sentence
        else:
            result += " " + sentence
    return result.strip()


def _strip_list_marker(sentence: str) -> str:
    return re.sub(r"^([-*•]|\d+[.)])\s+", "", sentence).replace("**", "")


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def _is_literal_copy(sentence: str, chunks: list[str]) -> bool:
    """A sentence copied word for word from a chunk is supported by definition."""
    normalized = _normalize(_strip_list_marker(sentence))
    if len(normalized) < 15:
        return False
    return any(normalized in _normalize(chunk) for chunk in chunks)

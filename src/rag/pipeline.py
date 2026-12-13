from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from rag import config
from rag.embeddings import load_embedding_model
from rag.generator import (
    DEFAULT_GENERATION_MODEL,
    FALLBACK_ANSWER,
    NO_ANSWER_TOKEN,
    generate_answer,
    load_generation_model,
    rewrite_question,
)
from rag.retriever import (
    format_context,
    load_chunks,
    load_reranker,
    rerank,
    retrieve_context,
    select_context,
)
from rag.vector_store import load_faiss_index

# ─── Respuestas fijas ─────────────────────────────────────────────────────────
CONTACT_INFO = (
    "Puedes contactar a Latinoamérica Comparte a los teléfonos (+57) 321 230 2138 y "
    "(+57) 316 467 3087. Correo general: comunicaciones@colombiacomparte.com. "
    "Información empresarial: Eduardodelcastillo@colombiacomparte.com. "
    "Sección de contacto: https://colombiacomparte.com/contacto/"
)
DONATION_MSG = (
    "En este momento no cuento con información habilitada sobre procesos de donación. "
    "Te recomiendo comunicarte directamente con el equipo de Latinoamérica Comparte."
)
SELF_INTRO = (
    "Soy un asistente virtual disponible para ti en todo momento. "
    "Estoy aquí para ayudarte a conocer todo sobre Latinoamérica Comparte: "
    "sus líneas como Comparte Academia, Comparte Liderazgo y Comparte Talento, "
    "su historia, impacto y cómo pueden acompañarte en tu proceso de transformación "
    "personal o empresarial. Puedes preguntarme lo que necesites."
)
GREETING_MSG = (
    "¡Hola! Soy el asistente de Latinoamérica Comparte. "
    "Puedo contarte sobre Comparte Academia, Comparte Liderazgo, "
    "Comparte Talento y mucho más. ¿En qué te puedo ayudar?"
)
YOUTUBE_MSG = (
    "El canal oficial de YouTube de Latinoamérica Comparte es: "
    "https://www.youtube.com/@colombiacomparte. "
    "Allí encontrarás testimonios, experiencias y contenido de transformación humana."
)
SOCIAL_MSG = (
    "Latinoamérica Comparte tiene presencia en Facebook, Instagram, TikTok, LinkedIn y YouTube. "
    "El canal oficial de YouTube es: https://www.youtube.com/@colombiacomparte"
)
EMPTY_QUERY_MSG = "Por favor escribe una pregunta sobre Latinoamérica Comparte."

# ─── Palabras clave ───────────────────────────────────────────────────────────
# Todas se comparan como palabras o frases completas (no como subcadenas):
# antes "hi" coincidía con "historia" y "Chile", y "numero" con
# "número de personas", lo que devolvía respuestas fijas equivocadas.
PROGRAMS_LIST_KEYWORDS = [
    "cuales son los programas", "cuales son las lineas", "que programas tienen",
    "los 3 programas", "los tres programas", "3 programas", "tres programas",
    "sus programas", "sus lineas", "lineas de accion", "lineas principales",
    "programas que hay", "cuantos programas", "que programas", "que lineas",
]
PROGRAMS_EXPLAIN_KEYWORDS = [
    "explicame los programas", "explicame las lineas", "describe los programas",
    "describe cada", "explica cada", "en que consiste cada", "habla de cada",
    "que hace cada", "explicame cada",
]
CONTACT_KEYWORDS = [
    "contacto", "contactar", "contactarlos", "telefono", "telefonos", "numero de contacto",
    "numero de telefono", "correo", "email", "llamar", "como los contacto", "datos de contacto",
    "escribirles", "hablar con ellos", "comunicarme con ellos", "whatsapp",
]
DONATION_KEYWORDS = [
    "donar", "donacion", "donaciones", "cuenta bancaria", "transferencia",
    "apoyo economico", "aporte economico", "aportes economicos", "contribucion",
    "quiero apoyar economicamente",
]
GREETING_KEYWORDS = [
    "hola", "buenos dias", "buenas tardes", "buenas noches", "buenas",
    "como estas", "saludos", "hi", "hello", "hey",
]
SELF_INTRO_KEYWORDS = [
    "que haces", "para que sirves", "quien eres", "que eres",
    "como me ayudas", "cual es tu funcion", "que hace el chat",
]
YOUTUBE_KEYWORDS = ["canal de youtube", "canal youtube", "youtube"]
SOCIAL_KEYWORDS = [
    "redes sociales", "instagram", "facebook", "tiktok", "linkedin",
    "redes de latinoamerica", "redes de la organizacion",
]
# Datos que la base de conocimiento no tiene: se responde con el mensaje de
# "no tengo información" sin pasar por el modelo.
SENSITIVE_KEYWORDS = [
    "precio", "precios", "costo", "costos", "cuesta", "cuestan", "valor del", "tarifa", "tarifas",
    "horario", "horarios", "cupo", "cupos", "fecha exacta", "nit", "contrasena", "sede fisica",
    "direccion fisica", "salario", "vacantes", "cobran", "cobra", "cobro",
]

# Indicadores de que la pregunta depende de la conversación anterior.
FOLLOWUP_INDICATORS = [
    "cada uno", "cada una", "ellos", "ellas", "eso", "esto", "ese", "esa", "esos", "esas",
    "dime mas", "cuentame mas", "ampliar", "mas sobre", "y los", "y las", "y el", "y la",
    "en que se diferencian", "diferencia entre", "cuales son esos", "cuales son esas",
    "como son", "en que consisten", "de que tratan", "dime sobre", "dime de", "dime algo",
    "hablame de ellos", "hablame de eso", "el primero", "el segundo", "el tercero",
]
# Verbos en imperativo con pronombre pegado: "explícamelos", "descríbelas"...
_CLITIC_VERB_RE = re.compile(
    r"\b(explica|describe|cuenta|muestra|resume|detalla|amplia|nombra|habla|dime)"
    r"(me|nos)?(los|las|lo|la)?\b"
)

# Expansiones para la búsqueda densa (solo amplían los candidatos; el reranker
# y el modelo siempre ven la pregunta original).
QUERY_EXPANSIONS: list[tuple[list[str], str]] = [
    (
        ["programa", "programas", "lineas", "linea de accion", "lineas de accion",
         "que ofrecen", "que tienen", "cuales son", "cada uno"],
        "Comparte Academia Comparte Liderazgo Comparte Talento tres líneas principales",
    ),
    (["academia", "formacion", "aprendizaje", "capacitacion", "cursos", "deskubre", "estructura"],
     "Comparte Academia DESKUBRE ESTRUCTURA emprendimiento"),
    (["liderazgo", "cultura organizacional", "equipos", "directivos", "empresa", "empresas"],
     "Comparte Liderazgo liderazgo cultura organizacional"),
    (["talento", "speakers", "conferencistas", "conferencia", "conferencias", "eventos corporativos"],
     "Comparte Talento Top Speakers conferencistas"),
    (["fundadores", "fundador", "fundadora", "origen", "como nacio", "quienes fundaron"],
     "fundadores historia cofundadores"),
    (["impacto", "cuantas personas", "cuantas empresas", "mentores", "voluntarios"],
     "impacto personas familias empresas mentores voluntarios"),
]

PROGRAM_TITLES = ["COMPARTE ACADEMIA", "COMPARTE LIDERAZGO", "COMPARTE TALENTO"]


# ─── Utilidades de texto ──────────────────────────────────────────────────────
def _normalize(text: str) -> str:
    t = (text or "").lower()
    t = unicodedata.normalize("NFD", t)
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Mn")
    t = re.sub(r"[^a-z0-9@./:+ -]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _contains_phrase(normalized_text: str, phrase: str) -> bool:
    """True when the phrase appears as whole words (not inside another word)."""
    phrase = _normalize(phrase)
    if not phrase:
        return False
    return re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", normalized_text) is not None


def _matches(query: str, keywords: list[str]) -> bool:
    q = _normalize(query)
    return any(_contains_phrase(q, kw) for kw in keywords)


def _is_greeting_only(query: str) -> bool:
    """Only short messages that are just a greeting get the greeting reply."""
    q = _normalize(query)
    if len(q.split()) > 4:
        return False
    return any(q == _normalize(kw) or q.startswith(_normalize(kw) + " ") for kw in GREETING_KEYWORDS)


def _user_turns(history: list) -> list[str]:
    turns = []
    for message in history or []:
        if isinstance(message, dict) and message.get("role") == "user":
            content = str(message.get("content", "")).strip()
            if content:
                turns.append(content)
    return turns


def _is_followup(query: str, history: list) -> bool:
    """Detecta si la pregunta es una continuación de una conversación previa."""
    if not _user_turns(history):
        return False
    q = _normalize(query)
    words = q.split()
    if len(words) <= 8 and any(_contains_phrase(q, fi) for fi in FOLLOWUP_INDICATORS):
        return True
    if len(words) <= 5 and _CLITIC_VERB_RE.search(q):
        return True
    return False


def _history_mentioned_programs(history: list) -> bool:
    """Verifica si la conversación reciente habló de las 3 líneas principales."""
    markers = ["comparte academia", "comparte liderazgo", "comparte talento", "programas", "lineas"]
    for message in (history or [])[-6:]:
        if isinstance(message, dict) and _matches(str(message.get("content", "")), markers):
            return True
    return False


def _expand_query(query: str) -> str:
    """Agrega términos al query de búsqueda densa para mejorar el recall."""
    q = _normalize(query)
    expansions = [terms for keywords, terms in QUERY_EXPANSIONS if any(_contains_phrase(q, kw) for kw in keywords)]
    return f"{query} {' '.join(expansions)}" if expansions else query


def _split_questions(query: str) -> list[str]:
    """Divide una consulta compuesta en sub-preguntas individuales."""
    parts = re.split(r"\?", query)
    questions = []
    for part in parts:
        part = re.sub(r"^[\s,;¿]+", "", part)
        part = re.sub(r"^(y\s+|también\s+|tambien\s+|además\s+|ademas\s+)", "", part, flags=re.IGNORECASE).strip()
        if len(part) > 5:
            questions.append(part)
    if len(questions) >= 2:
        return questions

    # Sin signos de ?, detectar conectores fuertes: "y qué/cuál/cómo/cuántos/dónde/quiénes".
    connector = re.compile(
        r"\s+y\s+(?=(?:que|qué|cual|cuál|cuales|cuáles|cómo|como|cuantos?|cuántos?|cuantas?|cuántas?|"
        r"donde|dónde|quienes?|quiénes?|en\s+que|en\s+qué)\s)",
        flags=re.IGNORECASE,
    )
    pieces = [p.strip(" ,;¿?") for p in connector.split(query)]
    pieces = [p for p in pieces if len(p) > 5]
    if len(pieces) >= 2:
        return pieces
    return [query]


def _first_sentences(text: str, count: int) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip())
    good = [s.strip() for s in sentences if len(s.strip()) > 20 and s.strip()[-1] in ".!?"]
    return " ".join(good[:count])


def _is_lexically_grounded(answer: str, context: str, min_overlap: float = 0.5) -> bool:
    """Fallback check used only when the NLI verifier is disabled."""
    stop = {"que", "es", "son", "la", "el", "de", "del", "en", "por", "para", "con", "como",
            "su", "sus", "a", "y", "o", "no", "una", "uno", "los", "las", "este", "esta"}
    a_words = [w for w in _normalize(answer).split() if len(w) > 3 and w not in stop]
    if not a_words:
        return True
    c_words = set(_normalize(context).split())
    overlap = sum(1 for w in a_words if w in c_words)
    return overlap / len(a_words) >= min_overlap


def _source_titles(results: list[dict]) -> list[str]:
    titles = []
    for result in results:
        title = (result.get("title") or "").split(">")[-1].strip() or result.get("id", "")
        if title and title not in titles:
            titles.append(title)
    return titles


# ─── Pipeline principal ───────────────────────────────────────────────────────
class LatamChatbot:
    """Pipeline RAG: búsqueda, reranking con compuerta, generación y verificación."""

    def __init__(
        self,
        chunks_path: Path = config.CHUNKS_PATH,
        index_path: Path = config.INDEX_PATH,
        embedding_model_name: str | None = None,
        generation_model_name: str = DEFAULT_GENERATION_MODEL,
        local_files_only: bool = True,
    ) -> None:
        self.chunks = load_chunks(chunks_path)
        self.index = load_faiss_index(index_path)
        self.local_files_only = local_files_only
        # The question must be embedded with the same model used to build the index.
        embedding_model_name = embedding_model_name or _index_embedding_model(len(self.chunks), self.index.ntotal)
        self.embedding_model = load_embedding_model(embedding_model_name, local_files_only=local_files_only)
        self.reranker = (
            load_reranker(config.RERANKER_MODEL, local_files_only=local_files_only)
            if config.USE_RERANKER else None
        )
        self.generation_model_name = generation_model_name
        self.tokenizer = None
        self.generation_model = None
        self.verifier = None

    # ── API pública ──
    def ask(self, query: str, history: list | None = None) -> str:
        return self.ask_with_sources(query, history)["answer"]

    def ask_with_sources(self, query: str, history: list | None = None) -> dict:
        if not query or not query.strip():
            return {"answer": EMPTY_QUERY_MSG, "sources": []}

        history = history or []
        sub_questions = _split_questions(query)
        if len(sub_questions) < 2:
            return self._answer_single(query, history=history)

        answers, sources, missing = [], [], []
        for sub_question in sub_questions:
            result = self._answer_single(sub_question.strip(), history=history)
            if result["answer"] == FALLBACK_ANSWER:
                missing.append(sub_question.strip())
                continue
            answers.append(result["answer"])
            sources.extend(s for s in result["sources"] if s not in sources)

        if not answers:
            return {"answer": FALLBACK_ANSWER, "sources": []}
        for sub_question in missing:
            answers.append(f"Sobre «{sub_question}» no tengo información confirmada.")
        return {"answer": "\n\n".join(answers), "sources": sources}

    # ── Una sola pregunta ──
    def _answer_single(self, query: str, history: list | None = None) -> dict:
        history = history or []

        fixed = self._fixed_answer(query)
        if fixed is not None:
            return {"answer": fixed, "sources": []}

        # Seguimientos: la pregunta se reescribe como una pregunta independiente
        # ("¿y cuánto dura?" → "¿Cuánto dura DESKUBRE?") para buscar y para que el
        # modelo sepa de qué se habla. La reescritura no es fuente de datos.
        standalone = self._standalone_query(query, history)
        rewritten = _normalize(standalone) != _normalize(query)
        if rewritten:
            fixed = self._fixed_answer(standalone)
            if fixed is not None and fixed != GREETING_MSG:
                return {"answer": fixed, "sources": []}

        is_followup = rewritten or _is_followup(query, history)
        # Búsquedas en orden: la pregunta reescrita y, para seguimientos, la última
        # pregunta del usuario + la actual (por si la reescritura salió mal).
        # Nunca se busca con respuestas anteriores del bot.
        search_queries = [standalone]
        previous_questions = _user_turns(history)
        if is_followup and previous_questions:
            combined = f"{previous_questions[-1]} {query}"
            if rewritten:
                search_queries.append(combined)
            else:
                search_queries = [combined]

        is_programs_explain = _matches(standalone, PROGRAMS_EXPLAIN_KEYWORDS) or (
            is_followup and _history_mentioned_programs(history) and not _matches(query, PROGRAMS_LIST_KEYWORDS)
            and _CLITIC_VERB_RE.search(_normalize(query)) is not None
        )
        if is_programs_explain:
            overview = self._programs_overview()
            if overview:
                return overview

        selected = []
        for search_query in search_queries:
            selected = self._retrieve(search_query)
            if selected:
                break
        if not selected:
            return {"answer": FALLBACK_ANSWER, "sources": []}

        context = format_context(selected, max_chars=config.CONTEXT_MAX_CHARS)
        answer = self._generate(query, context, 1, history if is_followup else [], standalone)
        if not answer or answer == NO_ANSWER_TOKEN:
            return {"answer": FALLBACK_ANSWER, "sources": []}

        if _contains_phrase(_normalize(answer), "edifica"):
            return {"answer": FALLBACK_ANSWER, "sources": []}

        answer = self._verify(answer, selected)
        if not answer:
            return {"answer": FALLBACK_ANSWER, "sources": []}

        return {"answer": answer, "sources": _source_titles(selected)}

    def _fixed_answer(self, query: str) -> str | None:
        """Respuestas fijas que no necesitan búsqueda ni modelo."""
        if _matches(query, DONATION_KEYWORDS):
            return DONATION_MSG
        if _matches(query, CONTACT_KEYWORDS):
            return CONTACT_INFO
        if _matches(query, YOUTUBE_KEYWORDS):
            return YOUTUBE_MSG
        if _matches(query, SOCIAL_KEYWORDS):
            return SOCIAL_MSG
        if _matches(query, SELF_INTRO_KEYWORDS):
            return SELF_INTRO
        if _is_greeting_only(query):
            return GREETING_MSG
        if _matches(query, SENSITIVE_KEYWORDS):
            return FALLBACK_ANSWER
        return None

    def _programs_overview(self) -> dict | None:
        """Describe las 3 líneas copiando el texto de sus propios chunks (sin LLM)."""
        parts, sources = [], []
        for title in PROGRAM_TITLES:
            chunk = next((c for c in self.chunks if (c.get("title") or "").upper() == title), None)
            if not chunk:
                continue
            body = chunk["text"].split("\n", 1)[-1]
            summary = _first_sentences(body, 2)
            if summary:
                parts.append(f"**{title.title()}**: {summary}")
                sources.append(title)
        if len(parts) < len(PROGRAM_TITLES):
            return None
        return {"answer": "\n\n".join(parts), "sources": sources}

    # ── Etapas (separadas para poder probarlas sin modelos) ──
    def retrieve_scored(self, query: str) -> list[dict]:
        """Candidates sorted by relevance score (reranker if enabled, else cosine)."""
        candidates = retrieve_context(
            _expand_query(query), self.chunks, self.index, self.embedding_model,
            top_k=config.CANDIDATES_TOP_K,
        )
        if self.reranker is not None:
            return rerank(query, candidates, self.reranker)
        return candidates

    def _retrieve(self, query: str) -> list[dict]:
        scored = self.retrieve_scored(query)
        if self.reranker is not None:
            return select_context(scored, config.RERANK_MIN_SCORE, config.RERANK_KEEP_SCORE, config.CONTEXT_TOP_K)
        return select_context(scored, config.DENSE_MIN_SCORE, config.DENSE_MIN_SCORE, config.CONTEXT_TOP_K)

    def _generate(self, query: str, context: str, num_questions: int, history: list[dict],
                  standalone_query: str) -> str:
        self._load_generator()
        return generate_answer(
            query, context, self.tokenizer, self.generation_model,
            num_questions=num_questions, history=history, standalone_query=standalone_query,
        )

    def _standalone_query(self, query: str, history: list[dict]) -> str:
        """The question rewritten to stand alone, or the question itself."""
        if not config.REWRITE_FOLLOWUPS or not _user_turns(history):
            return query
        try:
            return self._rewrite(query, history) or query
        except Exception as error:  # a failed rewrite should never break the answer
            print(f"⚠️ No se pudo reescribir la pregunta: {error}")
            return query

    def _rewrite(self, query: str, history: list[dict]) -> str:
        self._load_generator()
        return rewrite_question(query, history, self.tokenizer, self.generation_model)

    def _verify(self, answer: str, selected: list[dict]) -> str:
        texts = [r["text"] for r in selected]
        if not config.USE_VERIFIER:
            return answer if _is_lexically_grounded(answer, "\n".join(texts)) else ""
        if self.verifier is None:
            from rag.verifier import AnswerVerifier

            self.verifier = AnswerVerifier(
                config.VERIFIER_MODEL,
                local_files_only=self.local_files_only,
                min_entailment=config.VERIFIER_MIN_ENTAILMENT,
            )
        verified, _ = self.verifier.filter_supported(answer, texts)
        return verified

    def _load_generator(self) -> None:
        if self.tokenizer is not None and self.generation_model is not None:
            return
        self.tokenizer, self.generation_model = load_generation_model(
            self.generation_model_name, local_files_only=self.local_files_only)


REBUILD_HINT = "Reconstruye la base con: python scripts/build_knowledge_base.py --download-model"


def _index_embedding_model(num_chunks: int, index_size: int) -> str:
    """Read which embedding model built the index and check it matches the chunks.

    Searching with a different model than the one that built the index gives
    meaningless results without any error, so this fails loudly instead.
    """
    try:
        meta = json.loads(config.INDEX_META_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise RuntimeError(f"No se encontró {config.INDEX_META_PATH.name}. {REBUILD_HINT}") from None

    if meta.get("chunks") != num_chunks or index_size != num_chunks:
        raise RuntimeError(f"El índice FAISS no coincide con chunks.jsonl. {REBUILD_HINT}")
    if not meta.get("embedding_model"):
        raise RuntimeError(f"{config.INDEX_META_PATH.name} no indica el modelo de embeddings. {REBUILD_HINT}")
    return meta["embedding_model"]


# Instancia singleton para Flask
_chatbot_instance: LatamChatbot | None = None


def get_chatbot() -> LatamChatbot:
    global _chatbot_instance
    if _chatbot_instance is None:
        _chatbot_instance = LatamChatbot()
    return _chatbot_instance


def chatbot_response(query: str, history: list | None = None) -> str:
    return get_chatbot().ask(query, history=history or [])


def chatbot_response_with_sources(query: str, history: list | None = None) -> dict:
    return get_chatbot().ask_with_sources(query, history=history or [])

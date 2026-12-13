"""Pruebas que no necesitan descargar modelos.

Ejecutar desde la raíz del proyecto:
    python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.chunker import build_chunks, split_sections  # noqa: E402
from rag.generator import (  # noqa: E402
    FALLBACK_ANSWER,
    NO_ANSWER_TOKEN,
    build_messages,
    clean_answer,
    clean_rewrite,
    format_conversation,
)
from rag.pipeline import (  # noqa: E402
    CONTACT_INFO,
    GREETING_MSG,
    LatamChatbot,
    _is_followup,
    _split_questions,
)
from rag.retriever import format_context, select_context  # noqa: E402
from rag.verifier import filter_supported_sentences  # noqa: E402

RAW_TEXT = (PROJECT_ROOT / "data" / "raw" / "latinoamerica_comparte.txt").read_text(encoding="utf-8")


class ChunkerTests(unittest.TestCase):
    def setUp(self):
        self.chunks = build_chunks(RAW_TEXT, "data/raw/latinoamerica_comparte.txt")
        self.titles = [c.title for c in self.chunks]

    def test_one_chunk_per_section(self):
        for title in ["IMPACTO", "CONTACTO", "FUNDADORES", "PAÍSES DE LA RED", "COMPARTE TALENTO"]:
            self.assertEqual(self.titles.count(title), 1, title)

    def test_sections_are_not_mixed(self):
        impacto = next(c for c in self.chunks if c.title == "IMPACTO")
        self.assertIn("1.200", impacto.text)
        self.assertNotIn("comunicaciones@", impacto.text)

    def test_meta_sections_are_not_indexed(self):
        for title in ["REGLAS DEL CHATBOT", "TONO DEL CHATBOT", "DONACIONES", "MENSAJE DE BIENVENIDA"]:
            self.assertNotIn(title, self.titles)
        self.assertFalse(any("EDIFICA" in c.text.upper() for c in self.chunks))

    def test_testimony_sections_are_indexed(self):
        self.assertTrue(any(t.endswith("MENSAJES CLAVE") for t in self.titles))
        self.assertTrue(any(t.endswith("Mentalidad financiera") for t in self.titles))

    def test_chunks_fit_the_embedding_window(self):
        # e5-small reads 512 tokens; ~1.6 tokens per Spanish word leaves a wide margin.
        self.assertTrue(all(c.word_count <= 200 for c in self.chunks))

    def test_documents_without_titles_use_paragraph_mode(self):
        text = "Primer párrafo con bastante texto para formar un bloque.\n\nSegundo párrafo."
        self.assertLess(len(split_sections(text)), 3)
        self.assertTrue(build_chunks(text, "x.txt"))


class GateTests(unittest.TestCase):
    def test_no_context_when_best_score_is_low(self):
        results = [{"score": 0.05, "text": "a"}, {"score": 0.01, "text": "b"}]
        self.assertEqual(select_context(results, min_score=0.2, keep_score=0.1, top_k=4), [])

    def test_keeps_best_and_relevant_extra_chunks(self):
        results = [{"score": 0.9, "text": "a"}, {"score": 0.3, "text": "b"}, {"score": 0.05, "text": "c"}]
        selected = select_context(results, min_score=0.2, keep_score=0.1, top_k=4)
        self.assertEqual([r["text"] for r in selected], ["a", "b"])

    def test_context_is_numbered(self):
        context = format_context([{"text": "IMPACTO\nUno."}, {"text": "HISTORIA\nDos."}])
        self.assertTrue(context.startswith("[1] IMPACTO"))
        self.assertIn("[2] HISTORIA", context)


class CleanAnswerTests(unittest.TestCase):
    def test_no_answer_token(self):
        self.assertEqual(clean_answer("SIN_INFORMACION"), NO_ANSWER_TOKEN)
        self.assertEqual(clean_answer(" SIN_INFORMACION. "), NO_ANSWER_TOKEN)

    def test_does_not_rename_words_to_edifica(self):
        self.assertNotIn("EDIFICA", clean_answer("El edifice es alto."))

    def test_removes_fragment_numbers_and_context_phrases(self):
        cleaned = clean_answer("Según el contexto, ha acompañado a más de 1.200 personas [1].")
        self.assertEqual(cleaned, "ha acompañado a más de 1.200 personas.")

    def test_refusal_in_own_words_becomes_token(self):
        self.assertEqual(clean_answer("No tengo información sobre las universidades aliadas."), NO_ANSWER_TOKEN)

    def test_removes_repeated_question(self):
        self.assertEqual(clean_answer("¿Qué es DESKUBRE? Es un programa de emprendimiento."),
                         "Es un programa de emprendimiento.")

    def test_drops_sentence_cut_by_token_limit(self):
        self.assertEqual(clean_answer("Primera frase completa. Segunda frase cort"), "Primera frase completa.")


class VerifierLogicTests(unittest.TestCase):
    def test_removes_unsupported_sentence(self):
        chunks = ["IMPACTO\nHa trabajado con más de 70 empresas."]

        def fake_scores(premises, hypothesis):
            return [0.95 if "70 empresas" in hypothesis else 0.02 for _ in premises]

        answer = "Ha trabajado con más de 70 empresas. También tiene oficinas en Madrid y Tokio."
        kept, report = filter_supported_sentences(answer, chunks, fake_scores, 0.5)
        self.assertEqual(kept, "Ha trabajado con más de 70 empresas.")
        self.assertFalse(report[-1]["kept"])

    def test_nothing_supported_returns_empty(self):
        kept, _ = filter_supported_sentences("Tiene oficinas en Madrid y Tokio.", ["x y z"], lambda p, h: [0.0] * len(p), 0.5)
        self.assertEqual(kept, "")

    def test_short_factual_answer_is_kept(self):
        answer, _ = filter_supported_sentences("70 empresas.", ["IMPACTO\nMás de 70 empresas."],
                                               lambda premises, hypothesis: [0.9] * len(premises), 0.5)
        self.assertEqual(answer, "70 empresas.")

    def test_short_invented_number_is_removed(self):
        answer, _ = filter_supported_sentences("Dura 6 meses.", ["DESKUBRE\nTiene una duración de 1 mes."],
                                               lambda premises, hypothesis: [0.9] * len(premises), 0.5)
        self.assertEqual(answer, "")

    def test_spelling_slip_is_kept_by_word_overlap(self):
        chunk = "SERVICIOS\nOfrece procesos de formación, mentoría, liderazgo, bienestar empresarial y cultura organizacional."
        answer, _ = filter_supported_sentences(
            "Ofrece procesos de formación, mentoría, liderazgo, bienestar empresariall y cultura organizacional.",
            [chunk], lambda premises, hypothesis: [0.3] * len(premises), 0.5)
        self.assertTrue(answer)

    def test_literal_copy_is_supported_without_model(self):
        chunk = "FUNDADORES\nLos cofundadores son Carolina Ruiz Herrera y Eduardo Del Castillo."
        kept, _ = filter_supported_sentences(
            "Los cofundadores son Carolina Ruiz Herrera y Eduardo Del Castillo.", [chunk],
            lambda p, h: [0.0] * len(p), 0.5)
        self.assertIn("Carolina", kept)


class RoutingTests(unittest.TestCase):
    """Old keyword bugs: 'hi' matched 'historia'/'Chile' and 'numero' matched any number question."""

    def setUp(self):
        self.bot = _StubBot()

    def test_historia_is_not_a_greeting(self):
        self.assertIsNone(self.bot._fixed_answer("¿Cuál es la historia de la organización?"))

    def test_chile_is_not_a_greeting(self):
        self.assertIsNone(self.bot._fixed_answer("¿Tienen presencia en Chile?"))

    def test_greeting(self):
        self.assertEqual(self.bot._fixed_answer("Hola"), GREETING_MSG)

    def test_number_question_is_not_contact(self):
        self.assertIsNone(self.bot._fixed_answer("¿Qué número de personas han acompañado?"))

    def test_contact(self):
        self.assertEqual(self.bot._fixed_answer("¿Cómo los contacto?"), CONTACT_INFO)

    def test_price_is_refused(self):
        self.assertEqual(self.bot._fixed_answer("¿Cuánto cuesta DESKUBRE?"), FALLBACK_ANSWER)

    def test_followup_detection(self):
        history = [{"role": "user", "content": "¿Cuáles son las líneas principales?"}]
        self.assertTrue(_is_followup("¿Qué hace cada una?", history))
        self.assertTrue(_is_followup("explícamelos", history))
        self.assertFalse(_is_followup("¿Qué procesos tienen para empresas?", history))
        self.assertFalse(_is_followup("¿Qué hace cada una?", []))

    def test_split_questions(self):
        self.assertEqual(len(_split_questions("¿Quiénes son los fundadores? ¿Cuántas empresas?")), 2)
        self.assertEqual(_split_questions("¿Qué es Comparte Academia?"), ["¿Qué es Comparte Academia?"])


class ConversationTests(unittest.TestCase):
    def test_format_keeps_last_turns_and_cuts_long_answers(self):
        history = []
        for i in range(6):
            history.append({"role": "user", "content": f"pregunta {i}"})
            history.append({"role": "assistant", "content": "palabra " * 200})
        text = format_conversation(history, max_turns=3, answer_chars=50)
        self.assertNotIn("pregunta 2", text)
        self.assertIn("Usuario: pregunta 5", text)
        self.assertTrue(all(len(line) < 80 for line in text.splitlines()))

    def test_conversation_is_marked_as_not_a_source(self):
        history = [{"role": "user", "content": "¿Qué es DESKUBRE?"}, {"role": "assistant", "content": "Un programa."}]
        prompt = build_messages("¿Y cuánto dura?", "[1] DESKUBRE", history=history,
                                standalone_query="¿Cuánto dura DESKUBRE?")[1]["content"]
        self.assertIn("no es fuente de datos", prompt)
        self.assertIn("Usuario: ¿Qué es DESKUBRE?", prompt)
        self.assertIn("¿Cuánto dura DESKUBRE?", prompt)
        self.assertLess(prompt.index("CONTEXTO"), prompt.index("CONVERSACIÓN PREVIA"))

    def test_no_conversation_block_without_history(self):
        prompt = build_messages("¿Qué es DESKUBRE?", "[1] DESKUBRE")[1]["content"]
        self.assertNotIn("CONVERSACIÓN PREVIA", prompt)

    def test_clean_rewrite(self):
        self.assertEqual(clean_rewrite("Pregunta reescrita: ¿Cuánto dura DESKUBRE?", "¿y cuánto dura?"),
                         "¿Cuánto dura DESKUBRE?")
        self.assertEqual(clean_rewrite("", "¿y eso?"), "¿y eso?")
        self.assertEqual(clean_rewrite("SIN_INFORMACION", "¿y eso?"), "¿y eso?")
        long_answer = "DESKUBRE es un programa " + "muy completo " * 30
        self.assertEqual(clean_rewrite(long_answer, "¿y eso?"), "¿y eso?")
        self.assertEqual(clean_rewrite("«¿Qué hace Comparte Talento?»\nOtra línea", "¿y ese?"),
                         "¿Qué hace Comparte Talento?")
        self.assertEqual(clean_rewrite("Tienen presencia en Chile. ¿Están en Perú?", "¿y en Perú?"),
                         "¿Están en Perú?")


class PipelineFlowTests(unittest.TestCase):
    def test_out_of_domain_never_reaches_the_model(self):
        bot = _StubBot(selected=[])
        result = bot.ask_with_sources("¿Qué es la fotosíntesis?")
        self.assertEqual(result["answer"], FALLBACK_ANSWER)
        self.assertEqual(bot.generate_calls, 0)

    def test_model_no_answer_becomes_fallback(self):
        bot = _StubBot(selected=[_chunk("IMPACTO", "Más de 70 empresas.")], generated=NO_ANSWER_TOKEN)
        self.assertEqual(bot.ask("¿Cuántas empresas?"), FALLBACK_ANSWER)

    def test_unsupported_answer_becomes_fallback(self):
        bot = _StubBot(selected=[_chunk("IMPACTO", "Más de 70 empresas.")], generated="Tiene 300 empleados.", verified="")
        self.assertEqual(bot.ask("¿Cuántos empleados?"), FALLBACK_ANSWER)

    def test_answer_includes_sources(self):
        bot = _StubBot(selected=[_chunk("IMPACTO", "Más de 70 empresas.")], generated="Más de 70 empresas.")
        result = bot.ask_with_sources("¿Cuántas empresas?")
        self.assertEqual(result["sources"], ["IMPACTO"])

    def test_edifica_is_blocked(self):
        bot = _StubBot(selected=[_chunk("COMPARTE ACADEMIA", "Formación.")], generated="EDIFICA es un programa.")
        self.assertEqual(bot.ask("¿Qué programas hay?"), FALLBACK_ANSWER)

    def test_followup_without_rewrite_searches_with_user_questions_only(self):
        bot = _StubBot(selected=[_chunk("COMPARTE LIDERAZGO", "Liderazgo en empresas.")], generated="Liderazgo en empresas.")
        history = [
            {"role": "user", "content": "¿Qué es Comparte Liderazgo?"},
            {"role": "assistant", "content": "Trabaja con la NASA."},
        ]
        bot.ask("¿Con quiénes trabaja eso?", history)
        self.assertNotIn("NASA", bot.last_search_query)
        self.assertIn("Comparte Liderazgo", bot.last_search_query)

    def test_rewritten_followup_is_used_to_search(self):
        bot = _StubBot(selected=[_chunk("DESKUBRE", "Programa de 8 semanas.")], generated="Dura 8 semanas.")
        bot.rewrites = {"¿Y cuánto dura?": "¿Cuánto dura DESKUBRE?"}
        history = [
            {"role": "user", "content": "¿Qué es DESKUBRE?"},
            {"role": "assistant", "content": "Un programa de emprendimiento."},
        ]
        bot.ask("¿Y cuánto dura?", history)
        self.assertEqual(bot.last_search_query, "¿Cuánto dura DESKUBRE?")
        self.assertEqual(bot.last_standalone, "¿Cuánto dura DESKUBRE?")
        self.assertEqual(bot.last_history, history)

    def test_bad_rewrite_falls_back_to_previous_user_question(self):
        bot = _StubBot(selected=[], generated="Dura 1 mes.")
        bot.rewrites = {"¿Y cuánto tiempo toma?": "¿Cuánto tiempo tarda en ejecutarse?"}
        bot.selected_by_query = {"¿Qué es DESKUBRE? ¿Y cuánto tiempo toma?": [_chunk("DESKUBRE", "Dura 1 mes.")]}
        history = [{"role": "user", "content": "¿Qué es DESKUBRE?"}, {"role": "assistant", "content": "Un programa."}]
        self.assertEqual(bot.ask("¿Y cuánto tiempo toma?", history), "Dura 1 mes.")

    def test_standalone_question_gets_no_history(self):
        bot = _StubBot(selected=[_chunk("IMPACTO", "Más de 70 empresas.")], generated="Más de 70 empresas.")
        history = [{"role": "user", "content": "¿Qué es DESKUBRE?"}]
        bot.ask("¿Cuántas empresas han participado en Latinoamérica Comparte?", history)
        self.assertEqual(bot.last_history, [])

    def test_no_rewrite_without_history(self):
        bot = _StubBot(selected=[_chunk("IMPACTO", "Más de 70 empresas.")], generated="Más de 70 empresas.")
        bot.ask("¿Cuántas empresas?")
        self.assertEqual(bot.rewrite_calls, 0)

    def test_rewritten_question_can_reach_a_fixed_answer(self):
        bot = _StubBot(selected=[])
        bot.rewrites = {"¿Y cómo les escribo?": "¿Cuál es el correo de contacto de Latinoamérica Comparte?"}
        history = [{"role": "user", "content": "¿Qué es Comparte Talento?"}]
        self.assertEqual(bot.ask("¿Y cómo les escribo?", history), CONTACT_INFO)

    def test_rewritten_price_question_is_refused(self):
        bot = _StubBot(selected=[_chunk("COMPARTE TALENTO", "Conferencistas.")])
        bot.rewrites = {"¿Y eso cuánto vale?": "¿Cuánto cobra Comparte Talento?"}
        history = [{"role": "user", "content": "¿Qué es Comparte Talento?"}]
        self.assertEqual(bot.ask("¿Y eso cuánto vale?", history), FALLBACK_ANSWER)
        self.assertEqual(bot.generate_calls, 0)

    def test_failed_rewrite_falls_back_to_original_question(self):
        bot = _StubBot(selected=[_chunk("DESKUBRE", "Programa.")], generated="Programa.")
        bot.rewrite_error = True
        history = [{"role": "user", "content": "¿Qué es DESKUBRE?"}]
        self.assertEqual(bot.ask("¿Y dónde se hace?", history), "Programa.")

    def test_partial_multi_question(self):
        bot = _StubBot(selected=[_chunk("FUNDADORES", "Carolina y Eduardo.")], generated="Carolina y Eduardo.")
        bot.selected_by_query = {"Tienen sede en Marte": []}
        answer = bot.ask("¿Quiénes son los fundadores? ¿Tienen sede en Marte?")
        self.assertIn("Carolina y Eduardo.", answer)
        self.assertIn("no tengo información confirmada", answer)

    def test_programs_overview_comes_from_chunks(self):
        chunks = [c.__dict__ for c in build_chunks(RAW_TEXT, "x")]
        bot = _StubBot(selected=[], chunks=chunks)
        result = bot.ask_with_sources("Explícame los programas")
        self.assertIn("Comparte Academia", result["answer"])
        self.assertIn("Comparte Talento", result["answer"])
        self.assertEqual(bot.generate_calls, 0)


def _chunk(title: str, body: str) -> dict:
    return {"id": title, "title": title, "text": f"{title}\n{body}", "score": 0.9, "source": "x"}


class _StubBot(LatamChatbot):
    """LatamChatbot with fake retrieval, generation and verification."""

    def __init__(self, selected=None, generated="Respuesta.", verified=None, chunks=None):  # noqa: D401
        self.chunks = chunks or []
        self.selected = selected or []
        self.selected_by_query = {}
        self.generated = generated
        self.verified = verified
        self.generate_calls = 0
        self.last_search_query = ""
        self.last_history = None
        self.last_standalone = None
        self.rewrites = {}
        self.rewrite_calls = 0
        self.rewrite_error = False

    def _retrieve(self, query):
        self.last_search_query = query
        for prefix, selected in self.selected_by_query.items():
            if query.startswith(prefix):
                return selected
        return self.selected

    def _rewrite(self, query, history):
        self.rewrite_calls += 1
        if self.rewrite_error:
            raise RuntimeError("fallo simulado")
        return self.rewrites.get(query, query)

    def _generate(self, query, context, num_questions, history, standalone_query):
        self.generate_calls += 1
        self.last_history = history
        self.last_standalone = standalone_query
        return self.generated

    def _verify(self, answer, selected):
        return answer if self.verified is None else self.verified


if __name__ == "__main__":
    unittest.main()

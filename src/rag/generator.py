from __future__ import annotations

import re

from rag.config import GENERATION_MODEL, HISTORY_TURNS, MAX_NEW_TOKENS
from rag.embeddings import resolve_model_path

DEFAULT_GENERATION_MODEL = GENERATION_MODEL
FALLBACK_ANSWER = (
    "En este momento no tengo información específica sobre ese tema. "
    "Te recomiendo comunicarte directamente con el equipo de Latinoamérica Comparte "
    "a través de la sección de contacto o escribir a comunicaciones@colombiacomparte.com "
    "para recibir orientación personalizada."
)
# Token the model must answer with when the context does not contain the answer.
NO_ANSWER_TOKEN = "SIN_INFORMACION"


def load_generation_model(model_name: str = DEFAULT_GENERATION_MODEL, local_files_only: bool = True):
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise ImportError("Instala torch y transformers para generar respuestas.") from error

    model_path = resolve_model_path(model_name, local_files_only)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=local_files_only)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=dtype, local_files_only=local_files_only)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=dtype, local_files_only=local_files_only)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return tokenizer, model


def generate_answer(
    query: str,
    context: str,
    tokenizer,
    model,
    max_new_tokens: int = MAX_NEW_TOKENS,
    num_questions: int = 1,
    history: list[dict] | None = None,
    standalone_query: str | None = None,
) -> str:
    """Generate an answer grounded in the context.

    Returns NO_ANSWER_TOKEN when the model says the context does not answer
    the question; the caller turns that into the fallback message.
    """
    if not context.strip():
        return NO_ANSWER_TOKEN

    messages = build_messages(
        query, context, num_questions=num_questions, history=history, standalone_query=standalone_query,
    )
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # Greedy decoding: no randomness, the most likely continuation given the context.
    # repetition_penalty stays at 1.0 because penalizing repeated tokens pushes the
    # model away from copying the exact words of the context, which is what we want.
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.0,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    generated_ids = output_ids[0][inputs["input_ids"].shape[-1]:]
    answer = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return clean_answer(answer)


def build_messages(
    query: str,
    context: str,
    num_questions: int = 1,
    history: list[dict] | None = None,
    standalone_query: str | None = None,
) -> list[dict]:
    if num_questions >= 2:
        length_instruction = (
            f"La pregunta tiene {num_questions} partes: responde cada una en el mismo orden."
        )
    else:
        length_instruction = "Responde de forma breve y completa; si hay varios ítems en el contexto, menciónalos todos."

    system_prompt = (
        "Eres el asistente virtual oficial de Latinoamérica Comparte.\n"
        "Tu única fuente de información es el CONTEXTO que acompaña cada pregunta. "
        "No uses conocimiento general ni lo que sepas de otras fuentes.\n"
        "\n"
        "REGLAS:\n"
        "1. Usa solo datos que aparezcan en el CONTEXTO. No inventes nombres, cifras, fechas, precios, "
        "horarios, enlaces ni programas.\n"
        "2. Si el CONTEXTO tiene datos que responden la pregunta, aunque sea en parte, responde con esos datos. "
        "Si responde solo una parte, di que del resto no tienes información.\n"
        f"3. Escribe únicamente {NO_ANSWER_TOKEN} solo cuando el CONTEXTO no tenga ningún dato sobre lo que se pregunta.\n"
        "4. Las 3 líneas principales son Comparte Academia, Comparte Liderazgo y Comparte Talento. "
        "DESKUBRE y ESTRUCTURA son programas dentro de Comparte Academia, no líneas principales.\n"
        "5. Nunca menciones EDIFICA ni des información sobre donaciones o cuentas bancarias.\n"
        "6. No menciones la palabra 'contexto' ni los números de los fragmentos.\n"
        "7. La CONVERSACIÓN PREVIA solo sirve para entender a qué se refiere el usuario. "
        "No es una fuente de datos y puede tener errores: nunca copies de ahí un dato que no esté en el CONTEXTO.\n"
        "8. Responde en español, con tono cálido y profesional. " + length_instruction
    )

    conversation = format_conversation(history)
    conversation_block = ""
    if conversation:
        # The conversation only helps resolve references like "cada uno" or "eso".
        # Facts must still come from the context: the verifier checks every sentence
        # of the answer against the retrieved chunks, never against earlier turns.
        conversation_block = (
            "CONVERSACIÓN PREVIA (solo para entender a qué se refiere el usuario; no es fuente de datos):\n"
            f"{conversation}\n\n"
        )

    question_block = f"PREGUNTA:\n{query}\n\n"
    if standalone_query and _normalize_spaces(standalone_query) != _normalize_spaces(query):
        question_block = (
            f"PREGUNTA:\n{query}\n"
            f"(Con la conversación, la pregunta completa es: {standalone_query})\n\n"
        )

    user_prompt = (
        f"CONTEXTO:\n{context}\n\n"
        f"{conversation_block}"
        f"{question_block}"
        "Responde usando solo el CONTEXTO."
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


# ─── Conversación ─────────────────────────────────────────────────────────────
HISTORY_ANSWER_CHARS = 300   # earlier bot answers are cut to this length
REWRITE_MAX_NEW_TOKENS = 64


def _normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def format_conversation(history: list[dict] | None, max_turns: int = HISTORY_TURNS,
                        answer_chars: int = HISTORY_ANSWER_CHARS) -> str:
    """Render the last turns as 'Usuario: ...' / 'Asistente: ...' lines."""
    messages = [
        m for m in (history or [])
        if isinstance(m, dict) and m.get("role") in ("user", "assistant") and str(m.get("content", "")).strip()
    ]
    lines = []
    for message in messages[-max_turns * 2:]:
        content = re.sub(r"\s+", " ", str(message["content"])).strip()
        if message["role"] == "assistant":
            if len(content) > answer_chars:
                content = content[:answer_chars].rsplit(" ", 1)[0] + "…"
            lines.append(f"Asistente: {content}")
        else:
            lines.append(f"Usuario: {content}")
    return "\n".join(lines)


_REWRITE_EXAMPLES = [
    (
        "Usuario: ¿Qué es DESKUBRE?\nAsistente: DESKUBRE es un programa de emprendimiento inicial.",
        "¿Cuánto dura?",
        "¿Cuánto dura el programa DESKUBRE?",
    ),
    (
        "Usuario: ¿Cuáles son las líneas principales?\nAsistente: Comparte Academia, Comparte Liderazgo y Comparte Talento.",
        "¿Qué hace cada una?",
        "¿Qué hacen Comparte Academia, Comparte Liderazgo y Comparte Talento?",
    ),
    (
        "Usuario: ¿En qué países están?\nAsistente: En Colombia, Ecuador, Chile y Argentina.",
        "¿Y en Perú?",
        "¿Latinoamérica Comparte tiene presencia en Perú?",
    ),
    (
        "Usuario: ¿Qué es Comparte Talento?\nAsistente: Es la línea de conferencias y eventos corporativos.",
        "¿Cuántas empresas han trabajado con ellos?",
        "¿Con cuántas empresas ha trabajado Latinoamérica Comparte?",
    ),
]


def build_rewrite_messages(query: str, history: list[dict] | None) -> list[dict]:
    system_prompt = (
        "Reescribes la última pregunta del usuario para que se entienda sin leer la conversación. "
        "La organización de la que se habla es Latinoamérica Comparte.\n"
        "REGLAS:\n"
        "1. Reemplaza referencias como 'eso', 'ellos', 'cada uno', 'el primero', 'y en...' o un sujeto "
        "omitido por lo que nombran en la conversación.\n"
        "2. No respondas la pregunta, no copies la respuesta del asistente y no agregues datos nuevos.\n"
        "3. Si la pregunta ya se entiende sola, devuélvela igual.\n"
        "4. Escribe solo la pregunta reescrita, en una línea, en español."
    )
    messages = [{"role": "system", "content": system_prompt}]
    for conversation, question, rewritten in _REWRITE_EXAMPLES:
        messages.append({"role": "user", "content": _rewrite_prompt(conversation, question)})
        messages.append({"role": "assistant", "content": rewritten})
    messages.append({"role": "user", "content": _rewrite_prompt(format_conversation(history), query)})
    return messages


def _rewrite_prompt(conversation: str, question: str) -> str:
    return f"CONVERSACIÓN:\n{conversation}\n\nÚLTIMA PREGUNTA:\n{question}\n\nPREGUNTA REESCRITA:"


def clean_rewrite(rewritten: str, query: str) -> str:
    """Keep the rewrite only when it looks like a single question; otherwise use the original."""
    text = (rewritten or "").replace("<|im_end|>", "").strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return query
    text = lines[0]
    text = re.sub(r"^(pregunta reescrita|pregunta|reescrita)\s*:\s*", "", text, flags=re.IGNORECASE)
    text = text.strip(" \"'«»“”")
    # If the model copied part of an answer before the question, keep only the last question.
    if "?" in text:
        before_mark = text[: text.rindex("?") + 1]
        sentences = re.split(r"(?<=[.!?])\s+", before_mark)
        text = sentences[-1].strip()
    if not text or NO_ANSWER_TOKEN in text.upper():
        return query
    # A rewrite much longer than the question is probably an answer, not a question.
    max_words = max(25, 3 * len(query.split()) + 15)
    if len(text.split()) > max_words:
        return query
    return text


def rewrite_question(query: str, history: list[dict] | None, tokenizer, model,
                     max_new_tokens: int = REWRITE_MAX_NEW_TOKENS) -> str:
    """Turn a follow-up like '¿y cuánto dura?' into a question that stands alone.

    The rewrite is only used to search and to tell the model what the user means.
    It is never shown to the user and never counts as a source of facts.
    """
    if not format_conversation(history):
        return query
    inputs = tokenizer.apply_chat_template(
        build_rewrite_messages(query, history),
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    generated = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    return clean_rewrite(generated, query)


# Refusals the model sometimes writes in its own words instead of the token.
_OWN_WORDS_REFUSAL = re.compile(
    r"^(lo siento,?\s*)?(no tengo|no cuento con|no dispongo de|no hay)\s+(informaci[oó]n|datos?|ese dato)",
    flags=re.IGNORECASE,
)


def is_no_answer(answer: str) -> bool:
    normalized = re.sub(r"[^A-Z_]", "", (answer or "").upper())
    return not normalized or NO_ANSWER_TOKEN in normalized


def clean_answer(answer: str) -> str:
    answer = (answer or "").strip()
    if is_no_answer(answer) and len(answer) < 60:
        return NO_ANSWER_TOKEN

    # Role prefixes and special tokens the model may echo.
    answer = re.sub(r"^(Respuesta:|Asistente:|assistant\n)\s*", "", answer, flags=re.IGNORECASE)
    for token in ["<|endoftext|>", "<|im_end|>", "<|im_start|>"]:
        answer = answer.replace(token, "")
    # Stop if the model starts writing a new turn or repeats the prompt.
    for marker in ["\nCONTEXTO", "\nPREGUNTA", "\nUsuario:", "\nAsistente:"]:
        if marker in answer:
            answer = answer.split(marker)[0].strip()

    if _OWN_WORDS_REFUSAL.match(answer):
        return NO_ANSWER_TOKEN
    # The model sometimes repeats the question before answering it.
    answer = re.sub(r"^¿?[^.!?\n]{3,150}\?\s+(?=\S)", "", answer)

    # Fragment references like [1] and phrases that talk about "the context".
    answer = re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", answer)
    answer = re.sub(
        r"^(según|de acuerdo con|con base en|basándome en)\s+(el|la)\s+(contexto|información proporcionada)\s*,?\s*",
        "",
        answer,
        flags=re.IGNORECASE,
    )
    answer = re.sub(r"^#{1,6}\s+", "", answer, flags=re.MULTILINE)
    answer = re.sub(r"\n{3,}", "\n\n", answer).strip()

    # Consistent spelling of program names.
    answer = re.sub(r"\bdeskubre\b", "DESKUBRE", answer, flags=re.IGNORECASE)

    # Drop a trailing sentence cut by the token limit.
    if answer and answer[-1] not in ".!?)»\"":
        last_stop = max(answer.rfind("."), answer.rfind("!"), answer.rfind("?"))
        if last_stop > 0:
            answer = answer[: last_stop + 1]
        else:
            answer += "."

    if answer and NO_ANSWER_TOKEN in answer:
        # The model mixed an answer with the token: keep only the answered part.
        answer = answer.replace(NO_ANSWER_TOKEN, "").strip()

    return answer.strip() or NO_ANSWER_TOKEN

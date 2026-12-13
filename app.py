import os
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(CURRENT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from flask import Flask, jsonify, render_template, request

try:
    from rag.pipeline import chatbot_response_with_sources
    RAG_READY = True
except Exception as e:
    RAG_READY = False
    print(f"❌ Error cargando pipeline RAG: {e}")

app = Flask(__name__)

MAX_MESSAGE_CHARS = 1000
MAX_HISTORY_MESSAGES = 20  # 10 intercambios usuario + asistente


def _clean_history(raw_history) -> list[dict]:
    """Keep only well-formed {role, content} messages from the client."""
    if not isinstance(raw_history, list):
        return []
    history = []
    for item in raw_history[-MAX_HISTORY_MESSAGES:]:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            history.append({"role": role, "content": content.strip()[:MAX_MESSAGE_CHARS]})
    return history


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json(silent=True) or {}
        message = str(data.get("message", "")).strip()[:MAX_MESSAGE_CHARS]

        if not message:
            return jsonify({"answer": "Por favor escribe una pregunta sobre Latinoamérica Comparte."}), 400

        if not RAG_READY:
            return jsonify({"answer": "El motor RAG no está disponible. Revisa la consola."}), 500

        result = chatbot_response_with_sources(message, history=_clean_history(data.get("history")))
        return jsonify({"answer": result["answer"], "sources": result.get("sources", [])})

    except Exception as error:
        print(f"❌ Error en /chat: {error}")
        return jsonify({"answer": "Ocurrió un error procesando tu pregunta."}), 500


if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="127.0.0.1", port=5000, debug=debug)


from pathlib import Path
import sys

from flask import Flask, request, jsonify
from flask_cors import CORS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "brain"))

from generate import load_model, generate

app = Flask(__name__)
CORS(app)

CHECKPOINT = ROOT / "brain" / "neo_v10.pt"

if not CHECKPOINT.exists():
    raise FileNotFoundError("Neo V10 checkpoint is missing.")

load_model(str(CHECKPOINT))

@app.route("/", methods=["GET"])
def home():
    return jsonify({"status": "online", "name": "Neo AI V10"})

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    message = data.get("message", "").strip()

    if not message:
        return jsonify({"error": "Empty message"}), 400

    reply = generate(message, max_tokens=100)

    return jsonify({
        "reply": reply[len(message):],
        "model": "Neo AI V10"
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)

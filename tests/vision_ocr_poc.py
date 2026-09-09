"""Preuve de concept : OCR d'une page de PDF image via le modèle de vision de la passerelle.

Les PDF Reddit sont des impressions d'écran SANS couche texte. Le prototype utilisait
EasyOCR (lourd, torch). On teste ici l'alternative : rasteriser la page (PyMuPDF)
puis la faire transcrire par le modèle multimodal k3-agent.
"""
import base64
import io
import os
import sys
from pathlib import Path

import fitz  # PyMuPDF
from dotenv import load_dotenv
from PIL import Image

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

PDF = Path(__file__).resolve().parent.parent / "data" / "inputs" / "Reddit 1.pdf"
PAGE_NO = int(sys.argv[1]) if len(sys.argv) > 1 else 1

# 1. Rasteriser la page à 150 DPI (compromis taille/lisibilité)
doc = fitz.open(PDF)
page = doc.load_page(PAGE_NO)
pix = page.get_pixmap(dpi=150)
img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
buf = io.BytesIO()
img.save(buf, format="PNG", optimize=True)
png_bytes = buf.getvalue()
print(f"page {PAGE_NO} : {pix.width}x{pix.height}px, {len(png_bytes)/1024:.0f} Ko")

# 2. Appel vision en format OpenAI (image_url en data URI)
import requests

b64 = base64.b64encode(png_bytes).decode()
payload = {
    "model": os.environ["CHAT_MODEL"],
    "temperature": 1,
    "max_tokens": 4000,
    "messages": [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "Transcris fidèlement tout le texte visible de cette capture d'écran "
                        "d'un fil Reddit r/nba. Conserve la structure (titre, commentaires, "
                        "noms d'utilisateurs). Ignore les éléments d'interface (boutons "
                        "'Répondre', icônes). Réponds UNIQUEMENT avec le texte transcrit."
                    ),
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                },
            ],
        }
    ],
}
r = requests.post(
    os.environ["LLM_BASE_URL"] + "/chat/completions",
    headers={"Authorization": f"Bearer {os.environ['LLM_API_KEY']}"},
    json=payload,
    timeout=180,
)
print("HTTP", r.status_code)
d = r.json()
msg = d["choices"][0]["message"]
print("usage:", d.get("usage"))
print("--- TRANSCRIPTION (extrait) ---")
print((msg.get("content") or "")[:1200])

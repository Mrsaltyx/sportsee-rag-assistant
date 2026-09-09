"""Comparaison objective EasyOCR (prototype) vs OCR vision (ce projet).

Indicateurs simples et vérifiables, sans vérité terrain manuelle :
- volume de texte extrait (caractères, tokens alphabétiques) ;
- taux d'artefacts d'interface Reddit (lignes de bruit pur : compteurs de votes
  isolés, « Comm. du … », boutons, horodatages) — plus c'est bas, plus c'est propre.

Usage : ./.venv/Scripts/python tests/compare_ocr.py
"""
import json
import pickle
import re
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

MOTIFS_BRUIT = [
    re.compile(r"^-?\d+$"),                      # compteur de votes isolé
    re.compile(r"^comm\.?\s*du\b", re.I),        # mention « Communauté du top 1 % »
    re.compile(r"^(répondre|se connecter|partager|signaler|save|report|reply)$", re.I),
    re.compile(r"^il y a\b", re.I),              # horodatage relatif isolé
    re.compile(r"^\d[\d\s]*réponses?\s+suppl", re.I),
    re.compile(r"^ya$", re.I),                   # artefact EasyOCR fréquent (avatar)
]


def stats_texte(texte: str) -> dict:
    lignes = [l.strip() for l in texte.splitlines() if l.strip()]
    tokens = re.findall(r"[A-Za-zÀ-ÿ]{3,}", texte)
    bruit = sum(1 for l in lignes if any(m.match(l) for m in MOTIFS_BRUIT))
    return {
        "caracteres": len(texte),
        "tokens": len(tokens),
        "lignes": len(lignes),
        "pct_bruit": round(100 * bruit / len(lignes), 1) if lignes else 0.0,
    }


def main() -> None:
    with open(RACINE / "data/processed/prototype_easyocr_chunks.pkl", "rb") as f:
        chunks_proto = pickle.load(f)

    print(f"{'Fil':<14}{'EasyOCR car.':>13}{'tokens':>8}{'%bruit':>8}   |   {'Vision car.':>12}{'tokens':>8}{'%bruit':>8}")
    print("-" * 80)
    for n in range(1, 5):
        nom = f"Reddit {n}.pdf"
        easy = "\n".join(c["text"] for c in chunks_proto if c["metadata"].get("filename") == nom)
        cache = RACINE / "data/processed/ocr_cache" / f"Reddit {n}"
        vision = "\n".join(
            json.loads(p.read_text(encoding="utf-8"))["texte"]
            for p in sorted(cache.glob("page_*.json"), key=lambda p: int(p.stem.split("_")[1]))
        )
        se, sv = stats_texte(easy), stats_texte(vision)
        print(
            f"{nom:<14}{se['caracteres']:>13}{se['tokens']:>8}{se['pct_bruit']:>8}   |   "
            f"{sv['caracteres']:>12}{sv['tokens']:>8}{sv['pct_bruit']:>8}"
        )


if __name__ == "__main__":
    main()

"""Test de l'agent SportSee sur les 3 questions de l'étape 2 (avec reprise).

Les appels LLM sont longs (20-60 s chacun) et le shell borne à ~300 s :
les résultats sont écrits dans results/test_agent_etape2.json AU FUR ET À
MESURE, et une question déjà présente dans le fichier n'est pas rejouée —
on peut donc relancer le script après un timeout sans rien reperdre.
"""
import json
import logging
import os
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.llm

if os.getenv("RUN_LLM_TESTS") != "1":
    pytest.skip(
        "Script manuel LLM : définir RUN_LLM_TESTS=1 avec les données et la passerelle configurées.",
        allow_module_level=True,
    )

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent import repondre_agent

QUESTIONS = [
    "Quel joueur a marqué le plus de points cette saison ?",
    "Quelles équipes ont impressionné les fans sur Reddit ?",
    "Que dit le débat Reddit sur Reggie Miller, et quel joueur actuel a le meilleur 3P% ?",
]

SORTIE = Path("results/test_agent_etape2.json")


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s — %(message)s")

    resultats = json.loads(SORTIE.read_text(encoding="utf-8")) if SORTIE.exists() else {}
    for question in QUESTIONS:
        if question in resultats:
            print(f"[déjà fait] {question}")
            continue
        print(f"\n>>> {question}")
        r = repondre_agent(question)
        resultats[question] = {
            "answer": r["answer"],
            "outils_utilises": r["outils_utilises"],
            "nb_contexts": len(r["contexts"]),
            "latence_ms": r["latence_ms"],
        }
        SORTIE.write_text(json.dumps(resultats, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"<<< outils={r['outils_utilises']} | latence={r['latence_ms']:.0f} ms")
        print(r["answer"][:800])

    print("\n=== RÉSUMÉ ===")
    for q, r in resultats.items():
        print(f"- {q}\n    outils={r['outils_utilises']}, contexts={r['nb_contexts']}, latence={r['latence_ms']:.0f} ms")


if __name__ == "__main__":
    main()

"""Point d'entrée CLI : construit les corpus puis les index vectoriels FAISS.

Usage :

    python indexer.py --corpus main      # pipeline complet + index « main »
    python indexer.py --corpus baseline  # corpus prototype + index « baseline »
    python indexer.py --corpus all       # les deux (usage courant)

POURQUOI ce script : il enchaîne les deux grandes étapes de la préparation
(pipeline de données -> indexation) en une seule commande, et affiche le
rapport d'ingestion pour vérification humaine. L'OCR est mis en cache page
par page : relancer ce script ne reconsomme pas d'appels API.
"""
import argparse
import json
import logging
import sys

from src.config import settings
from src.data_pipeline import construire_corpus_baseline, construire_corpus_principal
from src.schemas import Chunk
from src.vector_store import construire_index

logger = logging.getLogger("indexer")


def _charger_chunks(chemin) -> list[Chunk]:
    """Recharge et revalide les chunks depuis le JSON produit par le pipeline.

    POURQUOI relire depuis le disque plutôt que réutiliser les objets en
    mémoire : le fichier JSON est la **source de vérité** partagée entre les
    étapes. L'indexer fonctionne donc aussi sur un corpus produit par une
    exécution antérieure, et la validation Pydantic se reapplique au chargement.
    """
    donnees = json.loads(chemin.read_text(encoding="utf-8"))
    return [Chunk(**d) for d in donnees]


def _indexer_main() -> None:
    """Pipeline OCR/nettoyage/chunking puis index vectoriel « main »."""
    rapport = construire_corpus_principal()
    chunks = _charger_chunks(settings.PROCESSED_DIR / "corpus_main.json")
    construire_index(chunks, "main")
    rapport.afficher()
    print(f"Index FAISS « main » construit : {len(chunks)} chunks.")


def _indexer_baseline() -> None:
    """Corpus prototype (tel quel) puis index vectoriel « baseline »."""
    rapport = construire_corpus_baseline()
    chunks = _charger_chunks(settings.PROCESSED_DIR / "corpus_baseline.json")
    construire_index(chunks, "baseline")
    rapport.afficher()
    print(f"Index FAISS « baseline » construit : {len(chunks)} chunks.")


def main() -> None:
    """Analyse les arguments et lance la/les indexations demandées."""
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # accents OK sous Windows
    except Exception:
        pass
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s — %(message)s",
    )
    settings.creer_dossiers()

    analyseur = argparse.ArgumentParser(
        description="Construit les corpus du RAG SportSee et leurs index FAISS."
    )
    analyseur.add_argument(
        "--corpus",
        choices=["main", "baseline", "all"],
        required=True,
        help="main = corpus OCR vision ; baseline = corpus du prototype ; all = les deux.",
    )
    args = analyseur.parse_args()

    if args.corpus in ("main", "all"):
        _indexer_main()
    if args.corpus in ("baseline", "all"):
        _indexer_baseline()


if __name__ == "__main__":
    main()

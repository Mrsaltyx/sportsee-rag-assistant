"""Tests déterministes exécutables sans clé API ni données externes."""
import csv
import json
import os
from collections import Counter
from pathlib import Path

import pytest

os.environ.setdefault("LLM_BASE_URL", "https://example.invalid/v1")
os.environ.setdefault("LLM_API_KEY", "test-only-no-network")

from evaluate_ragas import NOMS_METRIQUES, construire_resume
from sql_tool import LIMITE_LIGNES, verifier_sql
from src.schemas import Chunk, RawDocument
from tests.compare_ocr import stats_texte

RACINE = Path(__file__).resolve().parent.parent


def _lire_resultats(tag: str) -> list[dict]:
    with (RACINE / "results" / f"eval_{tag}.csv").open(encoding="utf-8") as fichier:
        return list(csv.DictReader(fichier))


def test_jeu_developpement_complet_et_categorise() -> None:
    questions = json.loads((RACINE / "tests" / "test_dataset.json").read_text(encoding="utf-8"))

    assert len(questions) == 22
    assert len({q["id"] for q in questions}) == 22
    assert Counter(q["categorie"] for q in questions) == {
        "simple": 5,
        "complexe": 4,
        "bruite": 4,
        "numerique": 4,
        "mixte": 5,
    }
    assert all(all(q.get(champ) for champ in ("question", "reference", "attendu")) for q in questions)


@pytest.mark.parametrize(
    ("tag", "attendus", "nan_fidelite"),
    [
        ("baseline", [0.5691, 0.4083, 0.3182, 0.1932], 1),
        ("agent", [0.7720, 0.6319, 0.4806, 0.3864], 4),
    ],
)
def test_resume_ragas_correspond_aux_csv(tag: str, attendus: list[float], nan_fidelite: int) -> None:
    resume = construire_resume(_lire_resultats(tag), tag=tag, store=tag)

    assert resume["global"]["nb_questions"] == 22
    assert list(resume["global"]["scores_moyens"].values()) == attendus
    assert resume["global"]["nb_nan"]["faithfulness"] == nan_fidelite
    assert set(resume["global"]["scores_moyens"]) == set(NOMS_METRIQUES)


def test_gain_apparie_fidelite_sur_17_paires_completes() -> None:
    avant = {ligne["id"]: ligne for ligne in _lire_resultats("baseline")}
    apres = {ligne["id"]: ligne for ligne in _lire_resultats("agent")}
    paires = [
        (float(avant[identifiant]["faithfulness"]), float(apres[identifiant]["faithfulness"]))
        for identifiant in avant.keys() & apres.keys()
        if avant[identifiant]["faithfulness"] and apres[identifiant]["faithfulness"]
    ]

    assert len(paires) == 17
    gain = sum(score_apres - score_avant for score_avant, score_apres in paires) / len(paires)
    assert round(gain, 4) == 0.1950


def test_sql_lecture_seule_ajoute_une_limite() -> None:
    assert verifier_sql(" SELECT nom FROM players; ") == f"SELECT nom FROM players LIMIT {LIMITE_LIGNES}"
    assert verifier_sql("SELECT * FROM players LIMIT 5") == "SELECT * FROM players LIMIT 5"


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM players",
        "SELECT * FROM players; DROP TABLE players",
        "UPDATE players SET nom = 'inconnu'",
        "PRAGMA table_info(players)",
    ],
)
def test_sql_rejette_ecriture_et_administration(sql: str) -> None:
    with pytest.raises(ValueError):
        verifier_sql(sql)


def test_contrats_pydantic_rejettent_contenu_vide_et_chunk_sans_source() -> None:
    with pytest.raises(ValueError):
        RawDocument(source="vide.pdf", doc_type="pdf_reddit", content="  \n")
    with pytest.raises(ValueError):
        Chunk(id="chunk-1", text="contenu", metadata={})


def test_proxy_ocr_compte_tokens_et_bruit() -> None:
    stats = stats_texte("Commentaire utile\n12\nRépondre\nAutre analyse")

    assert stats["tokens"] == 5
    assert stats["lignes"] == 4
    assert stats["pct_bruit"] == 50.0

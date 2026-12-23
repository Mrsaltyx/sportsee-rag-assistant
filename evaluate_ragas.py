"""Évaluation RAGAS du RAG SportSee (Étape 1) — BASELINE vs MAIN.

Pourquoi ce script ?
--------------------
Un RAG « a l'air de marcher » quand on teste deux ou trois questions à la
main, mais cette impression ne vaut rien sans mesure reproductible. Ce script
évalue le système sur un **jeu de test métier catégorisé**
(``tests/test_dataset.json``, 18 questions) avec le framework **RAGAS**
(*RAG Assessment*), qui note chaque réponse sur 4 métriques de 0 à 1 :

- **Faithfulness** (fidélité) — la réponse est-elle entièrement soutenable par
  les extraits récupérés ? Une hallucination (fait inventé de mémoire par le
  LLM) fait baisser ce score.
- **Answer Relevancy** (pertinence de la réponse) — la réponse adresse-t-elle
  vraiment la question posée, ou esquive-t-elle / dérive-t-elle ?
- **Context Precision** (précision du contexte) — parmi les extraits récupérés,
  les plus utiles sont-ils bien classés en tête ? Mesure la qualité du
  *retriever*.
- **Context Recall** (rappel du contexte) — les extraits récupérés
  couvrent-ils les informations de la réponse de référence ? Un rappel faible
  signifie que le *retriever* « oublie » des passages nécessaires.

Fonctionnement en deux phases INDÉPENDANTES (pensé pour les timeouts) :

1. **GÉNÉRATION** — on interroge le RAG pour chaque question et on
   sauvegarde les réponses brutes (texte + extraits + latence) dans
   ``results/reponses_<tag>.json`` **après chaque question**. Si le shell
   coupe à 300 s, relancer la même commande reprend là où ça s'est arrêté
   (les questions déjà en cache ne sont PAS régénérées).
2. **ÉVALUATION** — on charge les réponses en cache et on les note avec
   RAGAS, **question par question**, en écrivant ``results/eval_<tag>.csv``
   après chaque ligne (même logique de reprise). Puis on calcule
   ``results/eval_<tag>_summary.json`` (moyennes globales + par catégorie)
   et on affiche un tableau comparatif console.

Exemples d'usage (depuis la racine du projet) :

    # Génération seule (utile pour découper le travail en plusieurs commandes)
    ./.venv/Scripts/python evaluate_ragas.py --store baseline --skip-ragas
    # Évaluation en réutilisant les réponses déjà générées
    ./.venv/Scripts/python evaluate_ragas.py --store baseline --reuse-reponses
    # Chaîne complète en une commande
    ./.venv/Scripts/python evaluate_ragas.py --store baseline
    # Test rapide sur 2 questions
    ./.venv/Scripts/python evaluate_ragas.py --store main --limit 2

Contraintes de la passerelle LLM rappelées (voir ``src/llm.py``) :
``temperature=1`` est la seule valeur acceptée — d'où l'usage OBLIGATOIRE de
``LangchainLLMWrapper(llm, bypass_temperature=True)`` : sans ce paramètre,
RAGAS force ``temperature=0.01`` et la passerelle répond HTTP 400.
"""
import argparse
import csv
import json
import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Amorçage : le script vit à la racine du projet ; on s'assure que les
# imports ``src.*`` fonctionnent quel que soit le dossier d'appel, et que la
# console Windows affiche correctement les accents.
# ---------------------------------------------------------------------------
RACINE_PROJET = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE_PROJET))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from src.config import RACINE_PROJET, settings  # noqa: E402

logger = logging.getLogger("evaluate_ragas")

# ---------------------------------------------------------------------------
# Chemins des entrées / sorties (pathlib, aucun chemin codé « à la Windows »)
# ---------------------------------------------------------------------------
FICHIER_DATASET = RACINE_PROJET / "tests" / "test_dataset.json"
DOSSIER_RESULTATS = RACINE_PROJET / "results"

# Les 4 métriques évaluées, dans l'ordre d'affichage du rapport.
NOMS_METRIQUES = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]

# Colonnes du CSV détaillé (1 ligne par question). La colonne « outils »
# (Étape 3) liste les outils réellement appelés par l'agent ; les CSV
# produits AVANT son ajout n'ont pas cette colonne : à la lecture, DictWriter
# remplit alors les cellules manquantes avec "" (rétrocompatibilité).
COLONNES_CSV = ["id", "categorie", "question", *NOMS_METRIQUES, "latence_ms", "outils", "erreur"]


# ---------------------------------------------------------------------------
# Chargement du jeu de test
# ---------------------------------------------------------------------------
def charger_questions() -> list[dict]:
    """Charge ``tests/test_dataset.json`` et valide les champs obligatoires.

    POURQUOI valider ici : une clé manquante découverte APRÈS 15 appels LLM
    coûteux serait rageante ; autant échouer immédiatement, gratuitement.
    """
    with open(FICHIER_DATASET, encoding="utf-8") as f:
        questions = json.load(f)
    for q in questions:
        for champ in ("id", "categorie", "question", "reference"):
            if champ not in q:
                raise ValueError(f"Question mal formée dans {FICHIER_DATASET} : {q!r}")
    return questions


# ---------------------------------------------------------------------------
# Phase 1 — GÉNÉRATION des réponses (avec cache incrémental)
# ---------------------------------------------------------------------------
def _chemin_reponses(tag: str) -> Path:
    return DOSSIER_RESULTATS / f"reponses_{tag}.json"


def charger_cache_reponses(tag: str) -> dict[str, dict]:
    """Charge le cache de réponses ``reponses_<tag>.json`` (dict indexé par id)."""
    chemin = _chemin_reponses(tag)
    if not chemin.exists():
        return {}
    with open(chemin, encoding="utf-8") as f:
        contenu = json.load(f)
    # Le fichier est une enveloppe {store, genere_le, reponses: [...]} ; on
    # tolère aussi une liste nue (robustesse si le format évolue).
    entrees = contenu["reponses"] if isinstance(contenu, dict) else contenu
    return {entree["id"]: entree for entree in entrees}


def sauvegarder_cache_reponses(tag: str, cache: dict[str, dict], store: str) -> None:
    """Écrit le cache complet (trié par id) — sûr car fichier < quelques centaines de Ko."""
    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    contenu = {
        "store": store,
        "genere_le": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reponses": [cache[k] for k in sorted(cache)],
    }
    with open(_chemin_reponses(tag), "w", encoding="utf-8") as f:
        json.dump(contenu, f, ensure_ascii=False, indent=2)


def obtenir_reponses(questions: list[dict], mode: str, tag: str) -> dict[str, dict]:
    """Renvoie {id: {question, answer, contexts, latence_ms}} pour chaque question.

    POURQUOI isoler cette fonction : c'est LE point d'extension du script.
    L'Étape 3 y ajoute le ``mode == "agent"`` (agent IA analyste RAG + SQL)
    sans toucher ni à la CLI ni à la phase RAGAS : il produit le même
    contrat de sortie {answer, contexts, …}, augmenté de ``outils_utilises``.

    Modes actuels : ``"baseline"`` et ``"main"`` passent par
    ``src.rag_chain.repondre()`` avec le store FAISS correspondant ;
    ``"agent"`` passe par ``src.agent.repondre_agent()`` (routage RAG + SQL).

    Robustesse :
    - cache incrémental : chaque réponse est sauvegardée dès sa réception,
      donc un timeout shell ne perd rien et la commande se relance telle
      quelle pour continuer ;
    - une question en échec ne plante JAMAIS le lot : l'exception est
      consignée dans la réponse (``answer="ERREUR: …"``, contexts vides) et
      l'évaluation RAGAS notera cette ligne NaN.
    """
    if mode not in ("baseline", "main", "agent"):
        raise ValueError(
            f"Mode de génération inconnu : {mode!r}. Modes disponibles : 'baseline', 'main', 'agent'."
        )

    # Imports différés : inutiles en mode --reuse-reponses, et l'import de
    # l'agent (LangChain + outils SQL) est lourd — on ne le paie qu'en mode
    # « agent ».
    if mode == "agent":
        from src.agent import repondre_agent
    else:
        from src.rag_chain import repondre

    cache = charger_cache_reponses(tag)
    nb_fait = 0
    for q in questions:
        if q["id"] in cache:
            continue  # déjà généré : on ne paie pas deux fois le même appel LLM
        logger.info("Génération [%s] (%s) : %s", q["id"], q["categorie"], q["question"])
        try:
            if mode == "agent":
                resultat = repondre_agent(q["question"])
            else:
                resultat = repondre(q["question"], nom_store=mode)
            entree = {
                "id": q["id"],
                "question": q["question"],
                "answer": resultat["answer"],
                "contexts": resultat["contexts"],
                "latence_ms": resultat["latence_ms"],
                # Preuve du routage (mode agent ; vide en baseline/main) :
                # utilisée pour la colonne « outils » du CSV et le graphique
                # d'usage des outils de l'Étape 3.
                "outils_utilises": resultat.get("outils_utilises", []),
                "erreur": "",
            }
        except Exception as exc:  # jamais de crash sur UNE question
            logger.error("Échec de génération pour %s : %s", q["id"], exc)
            entree = {
                "id": q["id"],
                "question": q["question"],
                "answer": f"ERREUR: {exc}",
                "contexts": [],
                "latence_ms": None,
                "outils_utilises": [],
                "erreur": str(exc),
            }
        cache[q["id"]] = entree
        # Sauvegarde immédiate : en cas de coupure (timeout ~300 s du shell),
        # la prochaine exécution reprendra exactement ici.
        sauvegarder_cache_reponses(tag, cache, mode)
        nb_fait += 1
        logger.info(
            "  -> %d ms, %d extraits, %d caractères de réponse",
            entree["latence_ms"] or -1,
            len(entree["contexts"]),
            len(entree["answer"]),
        )
    if nb_fait:
        logger.info("%d nouvelle(s) réponse(s) générée(s).", nb_fait)
    else:
        logger.info("Toutes les réponses étaient déjà en cache.")
    return cache


# ---------------------------------------------------------------------------
# Phase 2 — ÉVALUATION RAGAS (ligne par ligne, CSV incrémental)
# ---------------------------------------------------------------------------
def _fabriquer_evaluateur():
    """Construit le LLM et les embeddings enveloppés pour RAGAS.

    Deux pièges de la passerelle contournés ici (pattern validé dans
    ``tests/ragas_debug.py``) :

    - ``LangchainLLMWrapper(..., bypass_temperature=True)`` : SANS ça, RAGAS
      impose ``temperature=0.01`` à ses appels internes et la passerelle
      répond 400 (elle n'accepte que ``temperature=1``) ;
    - embeddings **locaux** FastEmbed (multilingue MiniLM) : aucune clé
      d'API d'embeddings n'est requise et le modèle gère le français.

    Troisième piège (débusqué à l'Étape 1) : ``FastEmbedEmbeddings`` possède
    un attribut ``model`` qui contient l'**objet ONNX interne** — or la
    télémétrie de RAGAS fait ``getattr(embeddings, "model", None)`` et exige
    une chaîne, ce qui faisait échouer ``answer_relevancy`` en ValidationError
    (NaN systématique). L'adaptateur ``_EmbeddingsPourRagas`` ci-dessous
    expose ``model`` sous forme de chaîne et délègue le reste : le correctif
    reste local à ce script, sans toucher ni ``src/`` ni le venv.
    """
    from langchain_community.embeddings import FastEmbedEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    from src.llm import get_langchain_llm

    # max_tokens=8000 (et non 4000) : le modèle « raisonne » avant de rédiger
    # et les prompts de vérification RAGAS (faithfulness) sont longs — avec
    # 4000, la génération s'interrompait parfois (LLMDidNotFinish -> NaN).
    # bypass_n=True : la passerelle rejette tout paramètre « n » explicite
    # (HTTP 400 « invalid n ») ; sans ça, le wrapper RAGAS positionne n=n.
    llm = LangchainLLMWrapper(get_langchain_llm(max_tokens=8000), bypass_temperature=True, bypass_n=True)
    embeddings = LangchainEmbeddingsWrapper(
        _EmbeddingsPourRagas(FastEmbedEmbeddings(model_name=settings.embedding_model))
    )
    return llm, embeddings


class _EmbeddingsPourRagas:
    """Adaptateur minimal autour de ``FastEmbedEmbeddings`` pour RAGAS.

    Interface LangChain ``Embeddings`` réimplémentée par délégation, avec
    ``self.model`` = **nom du modèle (chaîne)** au lieu de l'objet fastembed
    interne. POURQUOI : ``ragas.embeddings.LangchainEmbeddingsWrapper`` envoie
    cet attribut à son événement analytique ``EmbeddingUsageEvent`` dont le
    champ ``model`` est validé comme ``str`` ; l'objet ONNX brut provoquait
    une ``ValidationError`` qui faisait échouer toute la métrique
    ``answer_relevancy`` (la seule à utiliser les embeddings ici).
    """

    def __init__(self, interne) -> None:
        self._interne = interne
        self.model = interne.model_name  # chaîne : ce que l'analytics RAGAS attend

    # Délégation pure des 4 méthodes de l'interface LangChain Embeddings.
    def embed_query(self, text: str) -> list[float]:
        return self._interne.embed_query(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._interne.embed_documents(texts)

    async def aembed_query(self, text: str) -> list[float]:
        return await self._interne.aembed_query(text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._interne.aembed_documents(texts)


def _evaluer_une_question(ligne: dict, llm, embeddings, debug: bool = False) -> dict:
    """Note UNE réponse avec les 4 métriques RAGAS ; renvoie {métrique: score}.

    ``raise_exceptions=False`` (défaut) : RAGAS renvoie NaN pour la métrique
    en échec au lieu de lever — on préfère un trou signalé dans le rapport à
    un crash. ``debug=True`` passe ``raise_exceptions=True`` : à n'utiliser
    que ponctuellement, sur 1 question, pour voir l'erreur exacte quand une
    métrique renvoie NaN massivement.
    """
    from datasets import Dataset
    from ragas import RunConfig, evaluate
    from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

    donnees = Dataset.from_list(
        [
            {
                "question": ligne["question"],
                "answer": ligne["answer"],
                "contexts": ligne["contexts"],
                "reference": ligne["reference"],
            }
        ]
    )
    resultat = evaluate(
        donnees,
        metrics=[Faithfulness(), AnswerRelevancy(), ContextPrecision(), ContextRecall()],
        llm=llm,
        embeddings=embeddings,
        # timeout=240 : le modèle de la passerelle « raisonne » longtemps avant
        # de répondre ; le timeout par défaut de RAGAS (180 s) tuait des jobs
        # faithfulness parfaitement valides (TimeoutError -> NaN). Plafonné à
        # 240 s pour qu'une question complète tienne dans la limite ~300 s du
        # shell : un job trop lent devient NaN (retenté plus tard) plutôt que
        # de faire tuer tout le processus avant l'écriture du CSV.
        run_config=RunConfig(timeout=240),
        raise_exceptions=debug,
    )
    ligne_scores = resultat.to_pandas().iloc[0].to_dict()
    return {m: ligne_scores.get(m, math.nan) for m in NOMS_METRIQUES}


def _chemin_csv(tag: str) -> Path:
    return DOSSIER_RESULTATS / f"eval_{tag}.csv"


def charger_csv_existant(tag: str) -> dict[str, dict]:
    """Charge le CSV détaillé déjà produit (reprise après interruption)."""
    chemin = _chemin_csv(tag)
    if not chemin.exists():
        return {}
    with open(chemin, encoding="utf-8", newline="") as f:
        return {ligne["id"]: ligne for ligne in csv.DictReader(f)}


def _ecrire_csv(tag: str, lignes: list[dict]) -> None:
    """Réécrit le CSV détaillé complet (petit fichier : réécriture = simple et sûr)."""
    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    with open(_chemin_csv(tag), "w", encoding="utf-8", newline="") as f:
        redacteur = csv.DictWriter(f, fieldnames=COLONNES_CSV)
        redacteur.writeheader()
        redacteur.writerows(lignes)


def evaluer_reponses(
    questions: list[dict], reponses: dict[str, dict], tag: str, debug: bool = False
) -> list[dict]:
    """Note les réponses en cache et renvoie les lignes du CSV détaillé.

    Évaluation **question par question** avec écriture du CSV après chaque
    ligne : la phase RAGAS fait elle-même de nombreux appels LLM (plusieurs
    par métrique), donc elle peut aussi heurter le timeout du shell — la
    même commande relancée saute les lignes déjà présentes dans le CSV.
    Les scores NaN sont conservés, comptés et signalés dans le résumé.
    """
    deja_fait = charger_csv_existant(tag)
    manquantes = [q for q in questions if q["id"] not in deja_fait and q["id"] in reponses]
    if not manquantes:
        logger.info("Toutes les lignes d'évaluation existent déjà dans %s.", _chemin_csv(tag).name)
    else:
        llm, embeddings = _fabriquer_evaluateur()
        for q in manquantes:
            rep = reponses[q["id"]]
            logger.info("Évaluation RAGAS [%s] : %s", q["id"], q["question"])
            scores: dict[str, float]
            erreur = rep.get("erreur", "")
            if rep["answer"].startswith("ERREUR"):
                # Pas de réponse exploitable : inutile de payer des appels LLM,
                # la ligne sera NaN partout (comptée comme telle dans le résumé).
                scores = {m: math.nan for m in NOMS_METRIQUES}
            else:
                try:
                    scores = _evaluer_une_question(
                        {**q, **rep}, llm, embeddings, debug=debug
                    )
                except Exception as exc:
                    logger.error("RAGAS en échec sur %s : %s", q["id"], exc)
                    scores = {m: math.nan for m in NOMS_METRIQUES}
                    erreur = f"{erreur} | ragas: {exc}".strip(" |")
            deja_fait[q["id"]] = {
                "id": q["id"],
                "categorie": q["categorie"],
                "question": q["question"],
                **{
                    m: ("" if (scores[m] is None or math.isnan(scores[m])) else f"{scores[m]:.4f}")
                    for m in NOMS_METRIQUES
                },
                "latence_ms": "" if rep.get("latence_ms") is None else f"{rep['latence_ms']:.0f}",
                "outils": ", ".join(rep.get("outils_utilises") or []),
                "erreur": erreur,
            }
            _ecrire_csv(tag, [deja_fait[q2["id"]] for q2 in questions if q2["id"] in deja_fait])
            logger.info(
                "  -> " + ", ".join(f"{m}={deja_fait[q['id']][m] or 'NaN'}" for m in NOMS_METRIQUES)
            )
    # On renvoie les lignes dans l'ordre du jeu de test (pas dans l'ordre d'exécution).
    return [deja_fait[q["id"]] for q in questions if q["id"] in deja_fait]


# ---------------------------------------------------------------------------
# Synthèse : moyennes globales + par catégorie, JSON + tableau console
# ---------------------------------------------------------------------------
def _moyenne(valeurs: list[float]) -> float | None:
    """Moyenne en ignorant les NaN ; ``None`` si toutes les valeurs sont NaN."""
    finies = [v for v in valeurs if not math.isnan(v)]
    return sum(finies) / len(finies) if finies else None


def _score_depuis_csv(valeur: str) -> float:
    """Reconvertit une cellule CSV ('' = NaN) en float."""
    return float(valeur) if valeur not in ("", None) else math.nan


def construire_resume(lignes: list[dict], tag: str, store: str) -> dict:
    """Calcule les moyennes globales et par catégorie + le comptage des NaN.

    POURQUOI compter les NaN : un NaN n'est pas un zéro — c'est une mesure
    impossible (LLM muet, sortie RAGAS invalide, erreur de génération). Les
    moyennes sont calculées SANS les NaN, et leur nombre est publié pour
    qu'on sache quelle part du jeu de test est réellement notée.
    """
    def _bloc(sous_ensemble: list[dict]) -> dict:
        scores = {
            m: _moyenne([_score_depuis_csv(l[m]) for l in sous_ensemble]) for m in NOMS_METRIQUES
        }
        nb_nan = {
            m: sum(1 for l in sous_ensemble if math.isnan(_score_depuis_csv(l[m])))
            for m in NOMS_METRIQUES
        }
        latences = [
            float(l["latence_ms"]) for l in sous_ensemble if l.get("latence_ms") not in ("", None)
        ]
        return {
            "nb_questions": len(sous_ensemble),
            "scores_moyens": {m: (round(v, 4) if v is not None else None) for m, v in scores.items()},
            "nb_nan": nb_nan,
            "latence_ms_moyenne": round(sum(latences) / len(latences), 1) if latences else None,
        }

    categories = sorted({l["categorie"] for l in lignes})
    return {
        "store": store,
        "tag": tag,
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metriques": NOMS_METRIQUES,
        "global": _bloc(lignes),
        "par_categorie": {c: _bloc([l for l in lignes if l["categorie"] == c]) for c in categories},
    }


def afficher_tableau(resume: dict) -> None:
    """Affiche le tableau comparatif par catégorie (lisible en console)."""
    print()
    print("=" * 78)
    print(f"RÉSULTATS RAGAS — store « {resume['store']} » (tag : {resume['tag']})")
    print("=" * 78)
    entete = f"{'catégorie':<12}" + "".join(f"{m[:14]:>16}" for m in NOMS_METRIQUES)
    entete += f"{'lat. moy. (ms)':>16}{'NaN':>6}"
    print(entete)
    print("-" * 78)
    lignes_affichees = sorted(resume["par_categorie"].items()) + [("GLOBAL", resume["global"])]
    for nom, bloc in lignes_affichees:
        cellules = []
        for m in NOMS_METRIQUES:
            v = bloc["scores_moyens"][m]
            cellules.append(f"{v:>16.3f}" if v is not None else f"{'—':>16}")
        total_nan = sum(bloc["nb_nan"].values())
        lat = bloc["latence_ms_moyenne"]
        print(
            f"{nom:<12}"
            + "".join(cellules)
            + (f"{lat:>16.0f}" if lat is not None else f"{'—':>16}")
            + f"{total_nan:>6}"
        )
    print("-" * 78)
    print("(moyennes calculées hors NaN ; colonne « NaN » = nombre de mesures impossibles)")
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def analyser_arguments() -> argparse.Namespace:
    """Définit la ligne de commande (voir la docstring du module pour les exemples)."""
    p = argparse.ArgumentParser(
        description="Évaluation RAGAS du RAG SportSee (jeu de test catégorisé, 18 questions)."
    )
    p.add_argument(
        "--store",
        choices=["baseline", "main", "agent"],
        default="baseline",
        help=(
            "Pipeline interrogé : « baseline » (prototype d'origine), « main » "
            "(RAG amélioré) ou « agent » (analyste RAG + SQL, Étape 3)."
        ),
    )
    p.add_argument(
        "--tag",
        default=None,
        help="Étiquette des fichiers de sortie (défaut : valeur de --store).",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Ne traiter que les N premières questions du jeu de test (tests rapides / découpage).",
    )
    p.add_argument(
        "--reuse-reponses",
        action="store_true",
        help="Saute la génération : recharge results/reponses_<tag>.json tel quel.",
    )
    p.add_argument(
        "--skip-ragas",
        action="store_true",
        help="Génération seule : n'exécute pas la phase d'évaluation RAGAS.",
    )
    p.add_argument(
        "--debug",
        action="store_true",
        help="DEBUG ponctuel : raise_exceptions=True dans RAGAS pour voir l'erreur exacte (à utiliser sur 1 question, ex. avec --limit 1).",
    )
    return p.parse_args()


def main() -> None:
    """Orchestre les deux phases : génération (cache) puis évaluation RAGAS."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s — %(message)s",
    )
    for bruyant in ("httpx", "httpcore", "openai", "faiss", "filelock"):
        logging.getLogger(bruyant).setLevel(logging.WARNING)

    args = analyser_arguments()
    tag = args.tag or args.store
    questions = charger_questions()
    if args.limit:
        questions = questions[: args.limit]
    logger.info(
        "%d question(s) à traiter — store « %s », tag « %s ».", len(questions), args.store, tag
    )

    # --- Phase 1 : génération (sauf si --reuse-reponses) --------------------
    if args.reuse_reponses:
        reponses = charger_cache_reponses(tag)
        manquantes = [q["id"] for q in questions if q["id"] not in reponses]
        if manquantes:
            logger.warning(
                "Réponses manquantes dans le cache pour : %s — elles seront absentes du rapport.",
                ", ".join(manquantes),
            )
    else:
        reponses = obtenir_reponses(questions, mode=args.store, tag=tag)

    if args.skip_ragas:
        logger.info(
            "Phase RAGAS sautée (--skip-ragas). Réponses brutes : %s", _chemin_reponses(tag)
        )
        return

    # --- Phase 2 : évaluation RAGAS + synthèse ------------------------------
    lignes = evaluer_reponses(questions, reponses, tag, debug=args.debug)
    if not lignes:
        logger.error("Aucune ligne évaluée : rien à résumer.")
        return
    resume = construire_resume(lignes, tag, args.store)
    chemin_resume = DOSSIER_RESULTATS / f"eval_{tag}_summary.json"
    with open(chemin_resume, "w", encoding="utf-8") as f:
        json.dump(resume, f, ensure_ascii=False, indent=2)

    afficher_tableau(resume)
    logger.info("CSV détaillé : %s", _chemin_csv(tag))
    logger.info("Résumé JSON  : %s", chemin_resume)


if __name__ == "__main__":
    main()

"""Chaîne RAG instrumentée Logfire, à sortie structurée Pydantic AI (Étape 1).

Vue d'ensemble (le « pourquoi » avant le « comment »)
-----------------------------------------------------
Un RAG (*Retrieval-Augmented Generation*) répond à une question en deux temps :

1. **Récupération** — on cherche dans l'index vectoriel (FAISS, voir
   ``src/vector_store.py``) les extraits de documents les plus proches de la
   question ; ce sont eux, et eux seuls, qui serviront de « contexte » ;
2. **Génération** — on donne ce contexte au LLM, qui rédige la réponse.

Ce module ajoute deux exigences de production au prototype d'origine :

- **Observabilité (Logfire)** — chaque requête laisse une trace hiérarchique
  (``rag.requete`` > ``rag.recuperation`` + ``rag.generation``) avec les
  attributs qui comptent : question, store, scores de pertinence, taille du
  contexte, confiance, latence. POURQUOI : quand une réponse est mauvaise,
  la trace dit immédiatement si la faute vient de la récupération (scores
  faibles, mauvais extraits) ou de la génération (hallucination malgré un bon
  contexte). Sans traces, on débogue à l'aveugle.
- **Sortie structurée (Pydantic AI)** — la réponse n'est plus un texte libre
  mais un ``ReponseRAG`` validé : texte, points clés, sources citées, niveau
  de confiance. POURQUOI : l'évaluation RAGAS et le futur front-end ont besoin
  de champs fiables, pas de re-parser du texte libre avec des regex.

Deux stores sont interrogeables :

- ``main``     : corpus OCR vision nettoyé + prompt **anti-hallucination** ;
- ``baseline`` : corpus du prototype + prompt **historique tel quel**, pour un
  comparatif « avant / après » honnête (voir ``PROMPT_BASELINE``).

CLI de démonstration :

    python -m src.rag_chain "Quelles équipes ont impressionné ?" --store main
    python -m src.rag_chain "Meilleur % à 3 points ?" --store baseline --k 5
"""
import argparse
import logging
import os
import sys
import time
from typing import Literal

from pydantic import BaseModel, Field

from src.config import RACINE_PROJET, settings
from src.llm import chat
from src.vector_store import charger_store

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Observabilité : configuration paresseuse et idempotente de Logfire
# ---------------------------------------------------------------------------
# Drapeau module : logfire.configure() ne doit être appelé qu'UNE fois par
# processus (un second appel re-configurerait l'exportateur et produirait des
# doublons de spans). L'idempotence rend ``initialiser_logfire()`` sûre à
# appeler à chaque requête.
_LOGFIRE_CONFIGURE = False


def initialiser_logfire() -> None:
    """Configure Logfire une seule fois par processus (idempotent).

    POURQUOI « paresseux » (appelé à la première requête, pas à l'import) :
    importer le module ne doit avoir aucun effet de bord — un script qui ne
    fait que de la récupération, ou un test qui importe le schéma, ne doit pas
    démarrer la télémétrie.

    Deux modes de fonctionnement :

    - **local (défaut)** : ``send_to_logfire=False`` — les spans s'affichent
      en console et rien ne part sur le réseau ;
    - **cloud** : si la variable ``LOGFIRE_TOKEN`` est définie et non vide
      (fichier ``.env`` ou environnement), les traces sont aussi envoyées au
      dashboard Logfire. Le token est lu via ``os.getenv`` **après** chargement
      du ``.env`` : ``pydantic-settings`` lit le ``.env`` pour ``settings``
      sans l'injecter dans ``os.environ`` — d'où le ``load_dotenv`` explicite.
      La variable n'est volontairement PAS ajoutée à ``settings`` : elle ne
      concerne que Logfire, pas le projet.
    """
    global _LOGFIRE_CONFIGURE
    if _LOGFIRE_CONFIGURE:
        return

    import logfire
    from dotenv import load_dotenv

    # ``override=False`` (défaut) : une variable déjà présente dans
    # l'environnement réel a priorité sur le .env — comportement attendu.
    load_dotenv(RACINE_PROJET / ".env")
    token = (os.getenv("LOGFIRE_TOKEN") or "").strip()
    mode_cloud = bool(token)

    logfire.configure(send_to_logfire=mode_cloud)

    # Instrumentation automatique des agents Pydantic AI : chaque ``run``,
    # chaque appel au modèle et chaque validation de sortie deviennent des
    # spans enfants de ``rag.generation`` — sans une ligne de code en plus.
    # Les appels sont protégés : un souci d'instrumentation ne doit JAMAIS
    # empêcher le RAG de répondre (l'observabilité est un plus, pas un point
    # de fragilité).
    try:
        logfire.instrument_pydantic_ai()
    except Exception as exc:  # pragma: no cover - purement défensif
        logger.warning("Instrumentation Pydantic AI impossible : %s", exc)
    # Instrumentation du SDK OpenAI brut : couvre le repli ``chat()`` de
    # ``src/llm.py`` (utilisé par la baseline et le mode dégradé).
    try:
        logfire.instrument_openai()
    except Exception as exc:  # pragma: no cover - purement défensif
        logger.warning("Instrumentation OpenAI impossible : %s", exc)

    _LOGFIRE_CONFIGURE = True
    logger.info(
        "Logfire configuré en mode %s.",
        "cloud (envoi au dashboard Logfire)" if mode_cloud else "local (console uniquement)",
    )


# ---------------------------------------------------------------------------
# Sortie structurée de la génération
# ---------------------------------------------------------------------------
class ReponseRAG(BaseModel):
    """Réponse structurée de l'analyste NBA, produite et validée par Pydantic AI.

    POURQUOI structurer ? Un texte libre est agréable à lire mais impossible
    à exploiter par un programme sans le re-parser. Ici, chaque champ est
    **validé par Pydantic** : si le LLM renvoie un JSON malformé ou une
    confiance hors des valeurs autorisées, Pydantic AI lui renvoie l'erreur
    et le fait corriger automatiquement. Les descriptions des champs servent
    aussi de **documentation embarquée** : Pydantic AI les injecte dans le
    schéma JSON envoyé au LLM pour lui expliquer quoi remplir.
    """

    texte: str = Field(
        min_length=1,
        description=(
            "La réponse rédigée en français, fondée UNIQUEMENT sur le contexte "
            "fourni. Si le contexte ne permet pas de répondre, le dire "
            "explicitement ici plutôt qu'inventer."
        ),
    )
    points_cles: list[str] = Field(
        default_factory=list,
        description="Les 2 à 5 idées principales de la réponse, une par élément, en français.",
    )
    sources_utilisees: list[str] = Field(
        default_factory=list,
        description=(
            "Noms exacts des documents sources réellement exploités, tels "
            "qu'indiqués dans les en-têtes « Source : … » du contexte."
        ),
    )
    confiance: Literal["faible", "moyenne", "élevée"] = Field(
        description=(
            "Confiance de la réponse AU REGARD DU CONTEXTE : « élevée » si le "
            "contexte répond directement à la question, « moyenne » s'il n'y "
            "répond que partiellement, « faible » s'il est muet ou hors sujet."
        ),
    )


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
# Prompt du prototype d'origine, REPRODUIT TEL QUEL pour le store « baseline ».
# POURQUOI ne pas le « corriger » (il n'impose ni anti-hallucination, ni
# citation des sources, ni langue explicite) ? Parce que la baseline est le
# TÉMOIN du comparatif avant/après : pour mesurer l'apport du nouveau pipeline
# et du nouveau prompt, il faut évaluer l'ancien exactement comme il était.
# Améliorer le prompt de la baseline fausserait la mesure.
PROMPT_BASELINE = """Tu es 'NBA Analyst AI', un assistant expert sur la ligue de basketball NBA.
Ta mission est de répondre aux questions des fans en animant le débat.
---
{contexte}
---
QUESTION DU FAN:
{question}
RÉPONSE DE L'ANALYSTE NBA:"""

# Instructions système du store « main » : la version ANTI-HALLUCINATION.
# POURQUOI ces règles : un LLM interrogé sur du sport « sait » plein de choses
# (statistiques, dates) et a tendance à compléter un contexte pauvre avec ses
# connaissances internes — c'est l'hallucination. En lui interdisant tout
# recours externe et en l'obligeant à déclarer l'absence d'information, on
# rend ses réponses vérifiables contre le corpus.
INSTRUCTIONS_MAIN = (
    "Tu es « NBA Analyst AI », un analyste expert de la NBA qui répond aux "
    "questions des fans en français, avec le ton d'un débat sportif.\n"
    "RÈGLES STRICTES :\n"
    "1. Tu t'appuies UNIQUEMENT sur le CONTEXTE fourni dans le message du fan : "
    "aucune connaissance externe, aucune statistique ou date de mémoire.\n"
    "2. Si le contexte ne contient pas l'information demandée, dis-le "
    "explicitement (ex. « Le contexte fourni ne permet pas de répondre à "
    "cette question ») au lieu d'inventer, et mets confiance à « faible ».\n"
    "3. Cite dans sources_utilisees les noms exacts des sources du contexte "
    "que tu as réellement utilisées.\n"
    "4. Remplis TOUTE la structure demandée : texte (la réponse rédigée), "
    "points_cles, sources_utilisees, confiance."
)

# Message utilisateur du store « main » : le contexte y est clairement délimité
# pour que le modèle distingue sans ambiguïté « ce qu'il a le droit de dire »
# (entre les tirets) de la question.
PROMPT_MAIN = (
    "CONTEXTE (extraits du corpus, classés par pertinence décroissante) :\n"
    "---\n{contexte}\n---\n\n"
    "QUESTION DU FAN :\n{question}"
)


# ---------------------------------------------------------------------------
# Construction du contexte
# ---------------------------------------------------------------------------
def construire_contexte(resultats: list[dict]) -> str:
    """Formate les chunks récupérés en un bloc « contexte » prêt pour le prompt.

    Chaque extrait est précédé d'un en-tête « [n] Source : … (pertinence : … %) ».
    POURQUOI cet en-tête : il permet au LLM de **citer ses sources** (champ
    ``sources_utilisees``) et de pondérer sa confiance selon la pertinence
    annoncée.

    Cas vide : on renvoie une phrase EXPLICITE plutôt qu'une chaîne vide —
    un contexte silencieusement vide pousserait le LLM à répondre de mémoire
    (hallucination), alors qu'une phrase claire l'autorise à dire « je n'ai
    pas l'information ».
    """
    if not resultats:
        return (
            "AUCUN EXTRAIT DISPONIBLE — la base documentaire n'a rien renvoyé "
            "de pertinent pour cette question."
        )
    blocs: list[str] = []
    for rang, resultat in enumerate(resultats, start=1):
        source = resultat.get("metadata", {}).get("source", "source inconnue")
        score = resultat.get("score", 0.0)
        blocs.append(
            f"[{rang}] Source : {source} (pertinence : {score:.1f} %)\n"
            f"{resultat['text']}"
        )
    return "\n\n".join(blocs)


# ---------------------------------------------------------------------------
# Génération
# ---------------------------------------------------------------------------
# Instance unique du modèle Pydantic AI (chargement paresseux) : créer le
# provider et son client HTTP à chaque appel serait du gaspillage.
_MODELE_PYDANTIC_AI = None


def _get_modele_pydantic_ai():
    """Renvoie le modèle de chat Pydantic AI branché sur la passerelle.

    Même branchement que ``data_pipeline.analyser_documents_avec_pydantic_ai`` :
    ``OpenAIProvider`` pointe sur la passerelle compatible OpenAI de
    ``settings`` ; ``OpenAIChatModel`` encapsule le modèle configuré.
    """
    global _MODELE_PYDANTIC_AI
    if _MODELE_PYDANTIC_AI is None:
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai import OpenAIProvider

        provider = OpenAIProvider(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key.get_secret_value(),
        )
        _MODELE_PYDANTIC_AI = OpenAIChatModel(settings.chat_model, provider=provider)
    return _MODELE_PYDANTIC_AI


def _construire_agent(output_type, instructions: str):
    """Construit un agent Pydantic AI pour la sortie demandée.

    ``temperature=1`` est la SEULE valeur acceptée par la passerelle (erreur
    400 sinon — voir ``src/llm.py``) ; ``max_tokens`` généreux car le modèle
    « raisonne » avant de répondre et consomme du budget en interne.
    Les imports sont différés (comme dans ``data_pipeline``) : inutile de
    charger Pydantic AI quand on n'utilise que la récupération.
    """
    from pydantic_ai import Agent, ModelSettings

    return Agent(
        _get_modele_pydantic_ai(),
        output_type=output_type,
        model_settings=ModelSettings(temperature=1, max_tokens=4000),
        instructions=instructions,
    )


def generer_reponse_rag(question: str, contexte: str, store_nom: str = "main") -> ReponseRAG:
    """Produit une ``ReponseRAG`` validée à partir de la question et du contexte.

    Deux régimes selon le store :

    - ``baseline`` : reproduction fidèle du prototype (prompt historique,
      sortie texte brute) — voir ``_generer_reponse_baseline`` ;
    - ``main`` : agent Pydantic AI anti-hallucination qui DOIT renvoyer une
      ``ReponseRAG`` valide.

    Robustesse du régime ``main`` (passerelle capricieuse, voir ``src/llm.py``)
    — trois lignes de défense, dans l'ordre :

    1. agent standard (sortie par appel d'outil) ;
    2. relance avec ``PromptedOutput(ReponseRAG)`` si la sortie est vide ou en
       erreur — le mode outil produit parfois un JSON vide valide sur cette
       passerelle ; ``PromptedOutput`` impose la rédaction du JSON dans le
       corps de la réponse (pattern éprouvé dans
       ``data_pipeline.analyser_documents_avec_pydantic_ai``) ;
    3. repli sur un appel ``chat()`` brut enveloppé dans une ``ReponseRAG``
       minimale (log warning) ; et si même ce repli échoue, réponse d'excuse
       statique — le RAG ne doit JAMAIS planter devant l'utilisateur.
    """
    if store_nom == "baseline":
        return _generer_reponse_baseline(question, contexte)

    from pydantic_ai.output import PromptedOutput

    prompt = PROMPT_MAIN.format(contexte=contexte, question=question)
    # tentative 1 = sortie par appel d'outil ; tentative 2 = JSON par prompt.
    for tentative, output_type in ((1, ReponseRAG), (2, PromptedOutput(ReponseRAG))):
        try:
            agent = _construire_agent(output_type, INSTRUCTIONS_MAIN)
            sortie: ReponseRAG = agent.run_sync(prompt).output
            # Sortie « techniquement valide mais vide » = échec métier :
            # ``texte`` étant le seul champ sans valeur par défaut, c'est lui
            # qui trahit une réponse creuse (le blanc passe ``min_length=1``,
            # d'où le ``strip()``).
            if sortie.texte.strip():
                if tentative > 1:
                    logger.info("Génération réussie au 2e essai grâce à PromptedOutput.")
                return sortie
            logger.warning("Sortie structurée vide (tentative %d/2) : bascule de stratégie.", tentative)
        except Exception as exc:
            logger.warning("Génération structurée, tentative %d/2 en échec : %s", tentative, exc)

    logger.warning("Échec de la sortie structurée : repli sur un appel chat() brut.")
    return _repli_chat_brut(INSTRUCTIONS_MAIN, prompt)


def _generer_reponse_baseline(question: str, contexte: str) -> ReponseRAG:
    """Reproduit le comportement du prototype d'origine (store « baseline »).

    Le prototype était une simple chaîne « prompt -> LLM -> texte libre » :
    pas de sortie structurée, pas de règle anti-hallucination. On réutilise
    donc ``PROMPT_BASELINE`` tel quel et un appel ``chat()`` brut, puis on
    **enveloppe** le texte dans une ``ReponseRAG`` minimale pour garder un
    contrat de retour unique (``repondre()`` et l'évaluation manipulent le
    même type, quel que soit le store).

    Champs de l'enveloppe : ``points_cles`` et ``sources_utilisees`` restent
    vides (le prototype ne les produisait pas) ; ``confiance="moyenne"`` est
    un PLACEHOLDER NEUTRE — la baseline n'évalue pas sa propre confiance, et
    « moyenne » évite de préjuger de sa qualité dans les traces.
    """
    prompt = PROMPT_BASELINE.format(contexte=contexte, question=question)
    try:
        texte = chat([{"role": "user", "content": prompt}], max_tokens=4000)
    except Exception as exc:
        logger.error("Baseline : appel LLM en échec malgré les relances : %s", exc)
        return _reponse_excuse()
    return ReponseRAG(texte=texte, points_cles=[], sources_utilisees=[], confiance="moyenne")


def _repli_chat_brut(instructions: str, prompt_utilisateur: str) -> ReponseRAG:
    """Dernier recours du régime « main » : appel ``chat()`` brut enveloppé.

    On perd la structure (points clés, sources) mais on garde une réponse
    texte : mieux vaut une réponse dégradée qu'un plantage. ``chat()``
    applique déjà temperature=1, 2 relances sur contenu vide et repli sur
    ``reasoning_content``. ``confiance="faible"`` marque explicitement ce mode
    dégradé dans les traces et l'évaluation — une réponse de repli ne doit
    pas être confondue avec une sortie structurée nominale.
    """
    try:
        texte = chat(
            [
                {"role": "system", "content": instructions},
                {"role": "user", "content": prompt_utilisateur},
            ],
            max_tokens=4000,
        )
    except Exception as exc:
        logger.error("Le repli chat() a lui-même échoué : %s", exc)
        return _reponse_excuse()
    return ReponseRAG(texte=texte, points_cles=[], sources_utilisees=[], confiance="faible")


def _reponse_excuse() -> ReponseRAG:
    """Réponse statique d'ultime secours : le RAG ne doit jamais planter.

    Atteinte seulement si TOUT a échoué (sortie structurée + repli brut).
    Elle donne à l'utilisateur un message honnête et à l'appelant un objet
    valide, sérialisable et traçable (confiance « faible »).
    """
    return ReponseRAG(
        texte=(
            "Désolé, le service de génération est momentanément indisponible : "
            "impossible de produire une réponse pour l'instant. Merci de réessayer."
        ),
        points_cles=[],
        sources_utilisees=[],
        confiance="faible",
    )


# ---------------------------------------------------------------------------
# Orchestrateur tracé
# ---------------------------------------------------------------------------
def repondre(question: str, nom_store: str = "main", k: int | None = None) -> dict:
    """Répond à une question de fan : récupération -> contexte -> génération.

    Paramètres
    ----------
    question : str
        Question du fan, en langage naturel.
    nom_store : str
        Index vectoriel interrogé : « main » (corpus nettoyé, prompt
        anti-hallucination) ou « baseline » (corpus et prompt du prototype).
    k : int | None
        Nombre d'extraits récupérés ; ``None`` = ``settings.search_k`` (5,
        soit le top-k du prototype : la comparaison reste à armes égales).

    Traçabilité Logfire (POURQUOI des spans imbriqués) : la requête forme un
    span parent ``rag.requete`` dont descendent ``rag.recuperation`` (scores
    de pertinence, sources) et ``rag.generation`` (taille du contexte,
    confiance). À la lecture d'une trace, on voit d'un coup où le temps et la
    qualité se jouent ; les agents Pydantic AI instrumentés s'y raccrochent
    automatiquement comme spans enfants.

    Renvoie un dict **sérialisable en JSON** (contrat consommé par la CLI
    ci-dessous, puis par l'évaluation RAGAS) ::

        {question, store, answer, structured, contexts, context_details, latence_ms}
    """
    import logfire

    initialiser_logfire()  # paresseux et idempotent : sûr à chaque appel
    debut = time.perf_counter()

    with logfire.span("rag.requete", question=question, store=nom_store):
        # --- Étape 1 : récupération des extraits les plus pertinents --------
        with logfire.span("rag.recuperation", question=question, store=nom_store) as span:
            store = charger_store(nom_store)
            resultats = store.search(question, k=k)
            k_effectif = k or settings.search_k
            span.set_attribute("k", k_effectif)
            # Les scores DANS le span : c'est le premier réflexe de diagnostic —
            # des scores faibles annoncent une réponse pauvre avant même de
            # regarder la génération.
            span.set_attribute("scores_pertinence", [r["score"] for r in resultats])
            logfire.info(
                "Récupération terminée",
                nb_extraits=len(resultats),
                scores=[r["score"] for r in resultats],
                sources=[r["metadata"].get("source", "?") for r in resultats],
            )

        contexte = construire_contexte(resultats)

        # --- Étape 2 : génération de la réponse structurée ------------------
        with logfire.span(
            "rag.generation", store=nom_store, nb_caracteres_contexte=len(contexte)
        ) as span:
            reponse = generer_reponse_rag(question, contexte, store_nom=nom_store)
            span.set_attribute("confiance", reponse.confiance)
            logfire.info(
                "Génération terminée",
                confiance=reponse.confiance,
                nb_points_cles=len(reponse.points_cles),
                nb_sources_citees=len(reponse.sources_utilisees),
            )

    latence_ms = (time.perf_counter() - debut) * 1000
    logfire.info("Requête RAG terminée", latence_ms=round(latence_ms, 1), store=nom_store)

    return {
        "question": question,
        "store": nom_store,
        # ``answer`` = le texte rédigé (champ attendu par RAGAS) ;
        # ``structured`` = la ReponseRAG complète, sérialisée en dict.
        "answer": reponse.texte,
        "structured": reponse.model_dump(),
        # ``contexts`` = les textes bruts (champ attendu par RAGAS) ;
        # ``context_details`` = id/source/score pour la traçabilité humaine.
        "contexts": [r["text"] for r in resultats],
        "context_details": [
            {
                "id": r["id"],
                "source": r["metadata"].get("source", "?"),
                "score": r["score"],
            }
            for r in resultats
        ],
        "latence_ms": round(latence_ms, 1),
    }


# ---------------------------------------------------------------------------
# CLI de démonstration
# ---------------------------------------------------------------------------
def main() -> None:
    """Point d'entrée : ``python -m src.rag_chain "question" --store main``."""
    # La console Windows n'est pas toujours en UTF-8 : on force l'encodage
    # pour que les accents (et les spans Logfire) s'affichent correctement.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s — %(message)s",
    )

    analyseur = argparse.ArgumentParser(
        description="Démo de la chaîne RAG SportSee (analyste NBA)."
    )
    analyseur.add_argument("question", help="Question du fan, en français.")
    analyseur.add_argument(
        "--store",
        choices=["main", "baseline"],
        default="main",
        help="Index interrogé : « main » (corpus nettoyé) ou « baseline » (prototype).",
    )
    analyseur.add_argument(
        "--k",
        type=int,
        default=None,
        help="Nombre d'extraits récupérés (défaut : SEARCH_K du .env, soit 5).",
    )
    args = analyseur.parse_args()

    resultat = repondre(args.question, nom_store=args.store, k=args.k)

    structure = resultat["structured"]
    print()
    print("=" * 70)
    print(f"QUESTION : {resultat['question']}")
    print(f"STORE    : {resultat['store']} — latence : {resultat['latence_ms']:.0f} ms")
    print("=" * 70)
    print("RÉPONSE :")
    print(resultat["answer"])
    print()
    if structure["points_cles"]:
        print("POINTS CLÉS :")
        for point in structure["points_cles"]:
            print(f"  - {point}")
        print()
    sources_citees = structure["sources_utilisees"]
    print(
        "SOURCES CITÉES PAR L'AGENT : "
        + (", ".join(sources_citees) if sources_citees else "(aucune citée explicitement)")
    )
    print(f"CONFIANCE : {structure['confiance']}")
    print()
    print(f"CONTEXTE RÉCUPÉRÉ ({len(resultat['context_details'])} extraits) :")
    for rang, detail in enumerate(resultat["context_details"], start=1):
        print(
            f"  {rang}. {detail['source']} — pertinence {detail['score']} % "
            f"({detail['id']})"
        )
    print("=" * 70)


if __name__ == "__main__":
    main()

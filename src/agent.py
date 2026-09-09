"""Agent LangChain « analyste SportSee » : routage RAG + SQL (Étape 2).

Le « pourquoi » avant le « comment »
--------------------------------------
L'Étape 1 a livré un RAG documentaire (fils Reddit) et l'Étape 2 une base SQL
(statistiques de saison). Aucune des deux sources ne suffit seule :

- le RAG connaît les OPINIONS des fans mais aucun chiffre exact ;
- la base SQL connaît les chiffres mais aucun débat.

L'agent est le CHEF D'ORCHESTRE : il lit la question, choisit l'outil adapté
(``requete_sql`` pour le chiffré, ``recherche_documents`` pour le qualitatif,
les deux pour une question mixte) et synthétise une réponse française unique
qui cite ses chiffres ET ses sources.

Architecture (LangChain 0.3, ``initialize_agent``) :

    question
      -> AgentExecutor (STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION)
           -> outil requete_sql          (sql_tool.py : NL -> SQL -> tableau)
           -> outil recherche_documents  (rag_chain.repondre : RAG + sources)
      -> réponse synthétisée en français

Robustesse (passerelle capricieuse, cf. ``src/llm.py``) :
- ``handle_parsing_errors=True`` + ``max_iterations=5`` ;
- repli HEURISTIQUE si l'agent échoue malgré tout : des mots-clés chiffrés
  (%, points, rebonds, classement, meilleur, combien, moyenne…) orientent vers
  le SQL direct, sinon vers le RAG direct — log warning « repli heuristique ».

Contrat de sortie de ``repondre_agent`` : le même que ``rag_chain.repondre``
(``answer``, ``contexts``, ``context_details``, ``latence_ms``) plus
``outils_utilises`` — pour que l'évaluation RAGAS de l'Étape 3 consomme les
deux pipelines sans distinction.

CLI :
    ./.venv/Scripts/python -m src.agent "Quel joueur a marqué le plus de points ?"
"""
import argparse
import logging
import re
import sys
import time

from src.config import settings
from src.llm import get_langchain_llm
from src.rag_chain import initialiser_logfire, repondre
from src.vector_store import charger_store

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Outils, avec ENREGISTREMENT des appels
# ---------------------------------------------------------------------------
# POURQUOI ces enveloppes : l'évaluation RAGAS (Étape 3) exige les « contexts »
# — les textes ayant servi à répondre. Pour le RAG ce sont les chunks, pour le
# SQL c'est le tableau renvoyé. On capture donc la SORTIE de chaque outil dans
# une liste partagée (``trace``) au moment où l'agent l'appelle : preuve
# d'usage (``outils_utilises``) ET matière première de l'évaluation.


def _outil_recherche_documents(trace: dict):
    """Encapsule le RAG documentaire (questions QUALITATIVES) en outil LangChain."""
    from langchain_core.tools import StructuredTool

    def rechercher(question: str) -> str:
        resultat = repondre(question, nom_store="main")
        trace["outils"].append("recherche_documents")
        trace["contexts"].extend(resultat["contexts"])
        trace["details"].extend(resultat["context_details"])
        sources = {d["source"] for d in resultat["context_details"]}
        return (
            f"RÉPONSE DU RAG DOCUMENTAIRE :\n{resultat['answer']}\n\n"
            f"SOURCES REDDIT : {', '.join(sorted(sources))}"
        )

    return StructuredTool.from_function(
        func=rechercher,
        name="recherche_documents",
        description=(
            "À utiliser pour toute question QUALITATIVE sur les débats et opinions "
            "des fils Reddit r/nba : équipes ou joueurs qui ont impressionné les fans, "
            "arguments d'un débat, résumé d'une discussion. Entrée : la question en "
            "langage naturel. Renvoie une réponse synthétisée et ses sources."
        ),
    )


def _outil_sql_trace(trace: dict):
    """Enveloppe l'outil SQL avec enregistrement du tableau renvoyé."""
    from sql_tool import outil_sql

    outil = outil_sql()
    func_originale = outil.func

    def requete_sql_tracee(question: str) -> str:
        sortie = func_originale(question)
        trace["outils"].append("requete_sql")
        # Le tableau Markdown EST un contexte au sens RAGAS : c'est la donnée
        # factuelle sur laquelle la réponse finale doit s'appuyer.
        trace["contexts"].append(sortie)
        trace["details"].append({"id": "sql", "source": "nba.db (SQLite)", "score": None})
        return sortie

    outil.func = requete_sql_tracee
    return outil


def _outil_plot_trace(trace: dict):
    """Enveloppe le PlotTool (section facultative) avec enregistrement."""
    from plot_tool import outil_plot

    outil = outil_plot()
    func_originale = outil.func

    def plot_trace(entree: str) -> str:  # même nom de paramètre que la fonction outillée
        sortie = func_originale(entree)
        trace["outils"].append("generer_graphique")
        trace["details"].append({"id": "plot", "source": "plot_tool.py", "score": None})
        return sortie

    outil.func = plot_trace
    return outil


# ---------------------------------------------------------------------------
# Construction de l'agent
# ---------------------------------------------------------------------------
PREFIXE_AGENT = """Tu es « NBA Analyst AI », l'analyste expert de SportSee. Tu réponds aux fans EN FRANÇAIS, avec le ton d'un débat sportif.

Tu disposes de trois outils :
- requete_sql : pour TOUTE question chiffrée/statistique sur la saison régulière 2024-25 (classements, moyennes, pourcentages, comparaisons chiffrées de joueurs ou d'équipes).
- recherche_documents : pour TOUTE question qualitative sur les débats et opinions des fils Reddit r/nba (impressions, arguments, résumés de discussions).
- generer_graphique : pour PRODUIRE UN GRAPHIQUE quand l'utilisateur demande une visualisation.

RÈGLES DE ROUTAGE :
1. Question chiffrée -> requete_sql. Question d'opinion/débat -> recherche_documents. Question mixte -> utilise les DEUX outils puis combine.
2. Ne calcule JAMAIS un chiffre de tête : s'il n'est pas dans le résultat de requete_sql, il n'existe pas pour toi.
3. Cite les chiffres EXACTS renvoyés par requete_sql et les sources renvoyées par recherche_documents.
4. Si une donnée n'existe pas (ex. scores match par match : la table matches est vide), dis-le honnêtement au lieu d'inventer.
5. Ta réponse finale synthétise en français, de façon autonome et lisible.
6. GRAPHIQUES — si (et seulement si) l'utilisateur demande une visualisation (mots comme « graphique », « montre en barres », « trace la courbe », « camembert ») :
   a. obtiens d'abord les chiffres via requete_sql (ou recherche_documents) ;
   b. appelle generer_graphique avec un JSON {{"type_graphique": "barres"|"courbe"|"camembert", "etiquettes": [...], "valeurs": [...], "titre": "...", "ylabel": "..."}} ;
   c. termine en citant le chemin du fichier image et en commentant le graphique.
   Exemple few-shot : « Compare en barres les rebonds de Zubac et Sabonis »
   -> 1) requete_sql("rebonds totaux de Zubac et Sabonis") 2) generer_graphique({{"type_graphique": "barres", "etiquettes": ["Ivica Zubac", "Domantas Sabonis"], "valeurs": [1008, 973], "titre": "Rebonds totaux 2024-25", "ylabel": "Rebonds"}}) 3) réponse finale avec le chemin de l'image."""


def construire_agent(trace: dict, verbose: bool = False):
    """Construit l'``AgentExecutor`` LangChain 0.3 avec ses deux outils tracés."""
    from langchain.agents import AgentType, initialize_agent

    outils = [_outil_sql_trace(trace), _outil_recherche_documents(trace), _outil_plot_trace(trace)]
    return initialize_agent(
        tools=outils,
        llm=get_langchain_llm(max_tokens=6000),
        agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,
        verbose=verbose,
        handle_parsing_errors=True,  # la passerelle produit parfois du texte non parsable
        max_iterations=5,            # borne le coût : routage + 1-2 outils + synthèse suffisent
        agent_kwargs={"prefix": PREFIXE_AGENT},
    )


# ---------------------------------------------------------------------------
# Repli heuristique (l'agent a échoué malgré handle_parsing_errors)
# ---------------------------------------------------------------------------
# Mots-clés trahissant une question CHIFFRÉE. Heuristique volontairement
# simple et lisible : c'est un filet de sécurité, pas un classifieur.
MOTS_CLES_CHIFFRES = re.compile(
    r"(%|pourcentage|points?|rebonds?|passes|classement|meilleur(?:e)?s?|combien|moyenne|"
    r"compare|comparaison|scoreur|marqué|tirs?|stats?|chiffres?|\d+)",
    re.IGNORECASE,
)


def _repli_heuristique(question: str, trace: dict) -> str:
    """Routage par mots-clés quand l'agent LangChain échoue : SQL ou RAG direct."""
    logger.warning("Repli heuristique : routage par mots-clés (l'agent a échoué).")
    if MOTS_CLES_CHIFFRES.search(question):
        from sql_tool import interroger_en_langage_naturel

        sortie = interroger_en_langage_naturel(question)
        trace["outils"].append("requete_sql")
        trace["contexts"].append(sortie)
        trace["details"].append({"id": "sql", "source": "nba.db (SQLite)", "score": None})
        return f"(routage automatique par mots-clés)\n\n{sortie}"
    resultat = repondre(question, nom_store="main")
    trace["outils"].append("recherche_documents")
    trace["contexts"].extend(resultat["contexts"])
    trace["details"].extend(resultat["context_details"])
    return resultat["answer"]


# ---------------------------------------------------------------------------
# Orchestrateur tracé Logfire
# ---------------------------------------------------------------------------
def repondre_agent(question: str, verbose: bool = False) -> dict:
    """Répond à une question de fan en routant entre SQL et RAG documentaire.

    Renvoie le même contrat que ``rag_chain.repondre`` (pour RAGAS), augmenté
    de ``outils_utilises`` — la preuve du routage réellement effectué ::

        {question, answer, contexts, context_details, latence_ms, outils_utilises}

    Capture des contexts : les outils sont enveloppés (voir ``_outil_*``) pour
    enregistrer leurs sorties au fil de l'exécution de l'agent. On interroge
    AUSSI le store vectoriel directement (``charger_store("main").search``) sur
    les questions qui ont déclenché le RAG : les chunks renvoyés par l'outil
    proviennent déjà de cette recherche, l'appel direct sert de filet quand
    l'agent n'a appelé AUCUN outil (réponse de mémoire -> contextes à fournir
    quand même à RAGAS).
    """
    import logfire

    initialiser_logfire()  # paresseux et idempotent
    debut = time.perf_counter()
    # trace : accumuleur partagé avec les enveloppes d'outils.
    trace: dict = {"outils": [], "contexts": [], "details": []}

    with logfire.span("agent.requete", question=question):
        with logfire.span("agent.execution", nb_outils=2):
            try:
                agent = construire_agent(trace, verbose=verbose)
                sortie = agent.invoke({"input": question})
                reponse_texte = sortie.get("output", "")
            except Exception as exc:
                logger.warning("Échec de l'agent LangChain (%s) : repli heuristique.", exc)
                logfire.warn("Échec agent, repli heuristique", erreur=str(exc))
                reponse_texte = _repli_heuristique(question, trace)

        outils_utilises = sorted(set(trace["outils"]))
        logfire.info(
            "Routage terminé",
            outils=outils_utilises,
            nb_contextes=len(trace["contexts"]),
        )

        # Filet RAGAS : si l'agent n'a appelé aucun outil, on fournit quand
        # même les chunks les plus proches — l'évaluation a besoin de contexts.
        if not trace["contexts"]:
            logger.info("Aucun outil appelé : récupération directe des chunks pour les contexts.")
            try:
                resultats = charger_store("main").search(question)
                trace["contexts"].extend(r["text"] for r in resultats)
                trace["details"].extend(
                    {"id": r["id"], "source": r["metadata"].get("source", "?"), "score": r["score"]}
                    for r in resultats
                )
            except Exception as exc:  # pragma: no cover - purement défensif
                logger.warning("Récupération directe impossible : %s", exc)

    latence_ms = (time.perf_counter() - debut) * 1000
    return {
        "question": question,
        "answer": reponse_texte,
        "contexts": trace["contexts"],
        "context_details": trace["details"],
        "latence_ms": round(latence_ms, 1),
        "outils_utilises": outils_utilises,
    }


# ---------------------------------------------------------------------------
# CLI de démonstration
# ---------------------------------------------------------------------------
def main() -> None:
    """``python -m src.agent "Quel joueur a marqué le plus de points ?"``"""
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s — %(message)s")

    analyseur = argparse.ArgumentParser(description="Agent SportSee : routage SQL + RAG.")
    analyseur.add_argument("question", help="Question du fan, en français.")
    analyseur.add_argument("--verbose", action="store_true", help="Trace détaillée du raisonnement.")
    args = analyseur.parse_args()

    resultat = repondre_agent(args.question, verbose=args.verbose)
    print()
    print("=" * 70)
    print(f"QUESTION : {resultat['question']}")
    print(f"OUTILS UTILISÉS : {', '.join(resultat['outils_utilises']) or '(aucun)'}")
    print(f"LATENCE : {resultat['latence_ms']:.0f} ms — contexts : {len(resultat['contexts'])}")
    print("=" * 70)
    print(resultat["answer"])
    print("=" * 70)


if __name__ == "__main__":
    main()

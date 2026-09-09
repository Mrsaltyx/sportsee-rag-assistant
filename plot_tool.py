"""PlotTool — génération dynamique de graphiques pour l'agent SportSee (section facultative).

Pourquoi ce module ?
--------------------
Une réponse chiffrée (« Zubac 1008 rebonds, Sabonis 973… ») se lit bien en tableau,
mais un coach *voit* mieux une comparaison en barres. Ce module donne à l'agent la
capacité de produire un graphique **à la volée**, à partir de données structurées
qu'il a lui-même extraites (généralement via le Tool SQL).

Contrat (consigne de Sarah) :
- Tool LangChain prenant en entrée des **données structurées** (JSON / liste Python
  validée Pydantic), le **type de graphique** (« barres », « courbe », « camembert »)
  et des **métadonnées** (titre, labels, légende) ;
- génération avec **matplotlib** (backend « Agg », sans écran — serveur/CLI friendly) ;
- retour : **chemin du fichier PNG** ET **chaîne Base64** (incrustable en
  HTML/Markdown : ``![titre](data:image/png;base64,…)``).

Usage CLI (démo sans agent) :

    ./.venv/Scripts/python plot_tool.py --demo
"""
import argparse
import base64
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")  # POURQUOI : pas d'interface graphique sur un serveur — on écrit des fichiers.
import matplotlib.pyplot as plt
from pydantic import BaseModel, Field, field_validator, model_validator

logger = logging.getLogger("plot_tool")

RACINE_PROJET = Path(__file__).resolve().parent
# Les graphiques sont des artefacts régénérables : dossier dédié, ignoré par Git.
DOSSIER_PLOTS = RACINE_PROJET / "reports" / "figures" / "plots"


class PlotRequest(BaseModel):
    """Demande de graphique validée — c'est le CONTRAT entre le LLM et matplotlib.

    POURQUOI Pydantic : le LLM structure lui-même la demande (données + type +
    titres). Sans validation, une donnée malformée (étiquettes et valeurs de
    longueurs différentes, liste vide, type inconnu) provoquerait un crash
    matplotlib cryptique ; ici, l'erreur est claire et renvoyée au LLM, qui peut
    se corriger (autocorrection).
    """

    type_graphique: Literal["barres", "courbe", "camembert"] = Field(
        description="Forme du graphique : barres (comparaison), courbe (évolution), camembert (répartition)."
    )
    etiquettes: list[str] = Field(
        min_length=1, description="Étiquettes de l'axe X / parts du camembert (ex. noms de joueurs)."
    )
    valeurs: list[float] = Field(
        min_length=1, description="Valeurs numériques associées aux étiquettes, dans le même ordre."
    )
    titre: str = Field(default="", description="Titre affiché en haut du graphique.")
    xlabel: str = Field(default="", description="Nom de l'axe X (barres/courbe).")
    ylabel: str = Field(default="", description="Nom de l'axe Y (barres/courbe).")
    legende: str = Field(default="", description="Nom de la série (légende), ex. « Rebonds ».")

    @model_validator(mode="after")
    def _longueurs_coherentes(self) -> "PlotRequest":
        """Autant de valeurs que d'étiquettes — sinon le graphique mentirait."""
        if len(self.etiquettes) != len(self.valeurs):
            raise ValueError(
                f"{len(self.etiquettes)} étiquettes pour {len(self.valeurs)} valeurs : "
                "les deux listes doivent avoir la même longueur."
            )
        return self

    @field_validator("valeurs")
    @classmethod
    def _valeurs_finies(cls, valeurs: list[float]) -> list[float]:
        """Un camembert de valeurs négatives ou une courbe de NaN n'ont pas de sens."""
        import math

        for v in valeurs:
            if math.isnan(v) or math.isinf(v):
                raise ValueError(f"Valeur non finie détectée : {v}")
        return valeurs


def generer_graphique(requete: PlotRequest) -> dict:
    """Produit le PNG demandé et renvoie {chemin, base64, resume}.

    Le nom de fichier est un hash du contenu : deux demandes identiques
    réutilisent le même fichier (idempotent, pas de doublons).
    """
    empreinte = hashlib.sha1(requete.model_dump_json().encode()).hexdigest()[:10]
    chemin = DOSSIER_PLOTS / f"plot_{requete.type_graphique}_{empreinte}.png"
    DOSSIER_PLOTS.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    etiquettes, valeurs = requete.etiquettes, requete.valeurs

    if requete.type_graphique == "barres":
        barres = ax.bar(etiquettes, valeurs, color="#2e75b6",
                        label=requete.legende or None)
        # Valeurs annotées au-dessus des barres : le graphique se lit sans axe.
        ax.bar_label(barres, fmt="%.1f", fontsize=8)
    elif requete.type_graphique == "courbe":
        ax.plot(etiquettes, valeurs, marker="o", color="#2e75b6",
                label=requete.legende or None)
    else:  # camembert
        ax.pie(valeurs, labels=etiquettes, autopct="%.1f%%", startangle=90)
        ax.axis("equal")  # camembert rond, pas ovale

    if requete.titre:
        ax.set_title(requete.titre)
    if requete.type_graphique != "camembert":
        if requete.xlabel:
            ax.set_xlabel(requete.xlabel)
        if requete.ylabel:
            ax.set_ylabel(requete.ylabel)
        if requete.legende:
            ax.legend()
        # Étiquettes longues (noms de joueurs) : on les penche pour lisibilité.
        if max(len(e) for e in etiquettes) > 8:
            fig.autofmt_xdate(rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)

    b64 = base64.b64encode(chemin.read_bytes()).decode("ascii")
    resume = (
        f"Graphique « {requete.type_graphique} » ({len(valeurs)} points) : "
        f"{requete.titre or '(sans titre)'}"
    )
    logger.info("%s -> %s", resume, chemin)
    return {"chemin": str(chemin), "base64": b64, "resume": resume}


def _depuis_json(entree: str) -> str:
    """Point d'entrée du Tool LangChain : JSON texte -> graphique.

    Le LLM produit un objet JSON conforme à ``PlotRequest`` ; la validation
    Pydantic renvoie un message d'erreur LISIBLE en cas de problème (l'agent le
    lit et peut autocorriger sa demande — c'est le mécanisme de self-healing).
    """
    try:
        demande = PlotRequest.model_validate_json(entree)
    except Exception as exc:
        return f"ERREUR de paramètres du graphique (corrige et réessaie) : {exc}"
    resultat = generer_graphique(demande)
    return (
        f"{resultat['resume']}\n"
        f"Fichier image : {resultat['chemin']}\n"
        f"Base64 (à insérer tel quel en Markdown) : data:image/png;base64,{resultat['base64'][:64]}… "
        f"[{len(resultat['base64'])} caractères]"
    )


def outil_plot():
    """Fabrique le Tool LangChain « generer_graphique » prêt pour l'agent."""
    from langchain_core.tools import StructuredTool

    return StructuredTool.from_function(
        func=_depuis_json,
        name="generer_graphique",
        description=(
            "Crée un graphique matplotlib (fichier PNG + base64) à partir de données "
            "structurées. À utiliser UNIQUEMENT quand l'utilisateur demande une "
            "visualisation (« montre en graphique », « trace », « compare en barres », "
            "« camembert »…), APRÈS avoir obtenu les chiffres via requete_sql. "
            "Entrée : un objet JSON avec les clés type_graphique ('barres'|'courbe'|"
            "'camembert'), etiquettes (liste de textes), valeurs (liste de nombres, "
            "même longueur), titre, xlabel, ylabel, legende. "
            # POURQUOI les accolades doublées dans l'exemple : LangChain assemble les
            # descriptions d'outils dans un « template » de prompt où {…} désigne une
            # variable. {{…}} est échappé et le LLM verra de simples accolades.
            'Exemple : {{"type_graphique": "barres", "etiquettes": ["Zubac", "Sabonis"], '
            '"valeurs": [1008, 973], "titre": "Top rebondeurs 2024-25", "ylabel": "Rebonds"}}.'
        ),
    )


# ---------------------------------------------------------------------------
# Démo CLI : deux graphiques produits sans agent (vérifie le rendu matplotlib)
# ---------------------------------------------------------------------------
def _demo() -> None:
    exemples = [
        PlotRequest(
            type_graphique="barres",
            etiquettes=["Shai Gilgeous-Alexander", "Anthony Edwards", "Nikola Jokić"],
            valeurs=[2485, 2180, 2072],
            titre="Top 3 scoreurs — saison régulière NBA 2024-25",
            ylabel="Points marqués",
            legende="Points",
        ),
        PlotRequest(
            type_graphique="camembert",
            etiquettes=["Shai Gilgeous-Alexander", "Anthony Edwards", "Nikola Jokić", "Autres"],
            valeurs=[2485, 2180, 2072, 8000],
            titre="Part de points (démonstration)",
        ),
        PlotRequest(
            type_graphique="courbe",
            etiquettes=["J1", "J2", "J3", "J4", "J5"],
            valeurs=[12.1, 11.0, 10.4, 9.8, 9.2],
            titre="Exemple de courbe — +/- moyen (démonstration)",
            xlabel="Match",
            ylabel="+/-",
            legende="+/-",
        ),
    ]
    for exemple in exemples:
        r = generer_graphique(exemple)
        print(f"OK  {r['resume']}  ->  {r['chemin']}")


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    p = argparse.ArgumentParser(description="PlotTool SportSee — génération dynamique de graphiques.")
    p.add_argument("--demo", action="store_true", help="Produit 3 graphiques d'exemple (barres/camembert/courbe).")
    p.add_argument("--json", help="Demande de graphique au format JSON (contrat PlotRequest).")
    args = p.parse_args()
    if args.demo:
        _demo()
    elif args.json:
        print(_depuis_json(args.json))
    else:
        p.print_help()


if __name__ == "__main__":
    main()

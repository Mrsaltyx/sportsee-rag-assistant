"""Modèles de données Pydantic v2 du pipeline de préparation.

POURQUOI valider avec Pydantic à chaque étape ?
-----------------------------------------------
Le prototype d'origine ne validait rien : un document vide ou un chunk
malformé se propageait silencieusement jusqu'à l'index vectoriel, puis
polluait les réponses du RAG (difficile à diagnostiquer après coup).

Ici, chaque étape produit des objets **validés** : si une donnée est mauvaise,
l'erreur est levée **à l'endroit où elle naît**, avec un message clair.
C'est le principe « échouer tôt et bruyamment » (*fail fast*).

Les modèles ci-dessous servent de contrat entre les étapes :

    extraction -> RawDocument -> nettoyage -> Chunk -> index FAISS
                       |
                       +--> PageOCRResult (une page OCRisée)
                       +--> ReportMetadata (métadonnées du fil, Étape 2)
"""
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from src.config import settings


class RawDocument(BaseModel):
    """Document brut tel qu'extrait d'une source (PDF Reddit, Excel…).

    C'est le **point d'entrée** du pipeline : tout ce qui entre dans le système
    est d'abord validé ici. Un document sans contenu réel est rejeté tout de
    suite — inutile d'OCRiser, nettoyer et découper du vide.
    """

    source: str = Field(
        min_length=1,
        description="Nom du fichier d'origine, ex. « Reddit 1.pdf ».",
    )
    doc_type: Literal["pdf_reddit", "excel", "autre"] = Field(
        description="Nature de la source : pilote le traitement à appliquer."
    )
    content: str = Field(description="Texte brut extrait de la source.")
    metadata: dict = Field(
        default_factory=dict,
        description="Métadonnées libres (nom de fichier, nombre de pages, etc.).",
    )

    @field_validator("content")
    @classmethod
    def _contenu_non_vide(cls, valeur: str) -> str:
        """Rejette un contenu vide ou composé uniquement d'espaces/retours à la ligne.

        POURQUOI : OCRiser une page blanche ou lire un onglet vide produit une
        chaîne d'espaces, qui passerait un simple test ``len > 0``. On teste
        donc la version ``strip()``-ée.
        """
        if not valeur.strip():
            raise ValueError("contenu vide ou uniquement des espaces : document rejeté")
        return valeur


class Chunk(BaseModel):
    """Morceau de texte indexé dans la base vectorielle.

    Le chunk est l'unité de recherche du RAG : quand l'utilisateur pose une
    question, ce sont des chunks qui sont retrouvés puis donnés au LLM comme
    contexte. D'où l'importance de garde-fous : un chunk vide ou gigantesque
    dégraderait directement la qualité des réponses.
    """

    id: str = Field(
        min_length=1,
        description="Identifiant stable, ex. « reddit_1_pdf_3 » (source + position).",
    )
    text: str = Field(description="Contenu textuel du chunk.")
    metadata: dict = Field(
        description="Métadonnées : DOIT contenir au moins la clé « source »."
    )

    @field_validator("text")
    @classmethod
    def _texte_valide(cls, valeur: str) -> str:
        """Vérifie que le chunk n'est ni vide ni démesuré.

        La borne haute est CHUNK_SIZE × 1,2 : le découpeur LangChain respecte
        CHUNK_SIZE en visant des frontières « naturelles » (paragraphes,
        phrases), mais peut légèrement dépasser ; la marge de 20 % évite de
        rejeter des dépassements normaux tout en bloquant les vraies anomalies.
        """
        if not valeur.strip():
            raise ValueError("chunk vide ou uniquement des espaces : rejeté")
        limite = int(settings.chunk_size * 1.2)
        if len(valeur) > limite:
            raise ValueError(
                f"chunk trop long : {len(valeur)} caractères > limite {limite} "
                f"(CHUNK_SIZE × 1,2)"
            )
        return valeur

    @field_validator("metadata")
    @classmethod
    def _source_presente(cls, valeur: dict) -> dict:
        """Garantit la traçabilité : chaque chunk doit savoir d'où il vient.

        POURQUOI : l'évaluation RAGAS et le rapport final ont besoin de relier
        chaque morceau de contexte à son document d'origine.
        """
        if "source" not in valeur:
            raise ValueError("metadata.source manquant : traçabilité impossible")
        return valeur


class PageOCRResult(BaseModel):
    """Résultat de l'OCR vision d'UNE page de PDF.

    Sert aussi de **format de cache disque** : chaque page traitée est écrite
    en JSON dans ``data/processed/ocr_cache/<nom_pdf>/page_<n>.json``. Relancer
    le pipeline ne retraite donc jamais une page déjà faite (reprise gratuite
    après un plantage ou une limite de temps).
    """

    page: int = Field(ge=0, description="Numéro de page (0-based, convention PyMuPDF).")
    statut: Literal["ok", "echec"] = Field(
        description="« ok » si un texte exploitable a été transcrit, « echec » sinon."
    )
    texte: str = Field(default="", description="Texte transcrit de la page.")
    nb_caracteres: int = Field(
        default=0, ge=0, description="Longueur du texte transcrit (indicateur de densité)."
    )


class IngestionReport(BaseModel):
    """Bilan d'un passage du pipeline d'ingestion.

    POURQUOI : l'évaluation du RAG (étapes suivantes) doit pouvoir prouver que
    le corpus est sain — combien de documents lus, de pages OCRisées, de chunks
    produits, et **ce qui a été rejeté et pourquoi**.
    """

    nb_documents: int = Field(default=0, ge=0, description="Documents sources traités.")
    nb_pages_ocr: int = Field(default=0, ge=0, description="Pages OCRisées avec succès.")
    nb_pages_echec: int = Field(default=0, ge=0, description="Pages dont l'OCR a échoué.")
    nb_chunks: int = Field(default=0, ge=0, description="Chunks valides produits.")
    rejets: list[dict] = Field(
        default_factory=list,
        description="Éléments rejetés : chaque dict précise l'élément et la « raison ».",
    )

    def afficher(self) -> None:
        """Imprime un résumé lisible en français (journal de fin d'ingestion)."""
        print("=" * 60)
        print("RAPPORT D'INGESTION")
        print("=" * 60)
        print(f"  Documents traités        : {self.nb_documents}")
        print(f"  Pages OCR réussies       : {self.nb_pages_ocr}")
        print(f"  Pages OCR en échec       : {self.nb_pages_echec}")
        print(f"  Chunks valides produits  : {self.nb_chunks}")
        print(f"  Rejets                   : {len(self.rejets)}")
        if self.rejets:
            print("-" * 60)
            print("  Détail des rejets :")
            for rejet in self.rejets:
                raison = rejet.get("raison", "raison inconnue")
                element = rejet.get("id") or rejet.get("source") or "élément inconnu"
                page = f" page {rejet['page']}" if "page" in rejet else ""
                print(f"    - {element}{page} : {raison}")
        print("=" * 60)


class ReportMetadata(BaseModel):
    """Métadonnées structurées d'un fil Reddit, extraites par le LLM.

    POURQUOI ce modèle : à l'Étape 2, ces champs alimenteront la table SQL
    ``reports`` (un fil Reddit = un rapport). Définir le schéma dès maintenant
    avec Pydantic garantit que les données produites par l'agent Pydantic AI
    auront **exactement** la structure attendue par la base — pas de surprise
    au moment de l'insertion SQL.
    """

    titre: str = Field(default="", description="Titre du document (nom du fichier).")
    fil_reddit: str = Field(
        default="", description="Titre du fil de discussion Reddit r/nba transcrit."
    )
    joueurs_cites: list[str] = Field(
        default_factory=list, description="Joueurs NBA cités dans le fil."
    )
    equipes_citees: list[str] = Field(
        default_factory=list, description="Équipes NBA citées (noms complets)."
    )
    themes: list[str] = Field(
        default_factory=list, description="Thèmes principaux du débat (2 à 5)."
    )
    resume: str = Field(
        default="", description="Résumé du fil en 2-3 phrases, en français."
    )

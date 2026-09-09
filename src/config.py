"""Configuration centralisée du projet RAG SportSee.

POURQUOI ce module ?
--------------------
Tous les paramètres du projet (URL et clé de la passerelle LLM, modèle
d'embedding, tailles de chunks, chemins des dossiers…) sont regroupés ici,
dans **un seul endroit**, au lieu d'être dispersés dans le code.

Trois bénéfices concrets :

1. **Sécurité** — les secrets (clé API) vivent dans le fichier ``.env`` à la
   racine du projet, **jamais** dans le code source. Le ``.env`` est exclu de
   Git (voir ``.gitignore``), donc aucune clé ne peut fuiter dans un commit.
2. **Validation dès le démarrage** — grâce à ``pydantic-settings``, si une
   variable est manquante ou incohérente (ex. chevauchement de chunks supérieur
   à la taille des chunks), l'erreur est claire **avant** de lancer des
   traitements longs, au lieu de planter au milieu du pipeline.
3. **Simplicité d'usage** — n'importe quel module du projet fait simplement::

       from src.config import settings

   et obtient des paramètres typés et validés.
"""
from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Racine du projet = dossier parent du dossier ``src/`` où vit ce fichier.
# On le DÉDUIT de l'emplacement du fichier plutôt que de le coder en dur :
# le projet reste ainsi déplaçable (autre machine, autre dossier) sans rien changer.
RACINE_PROJET = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Paramètres du projet, lus depuis ``.env`` (ou les variables d'environnement).

    ``pydantic-settings`` fait correspondre chaque champ à la variable
    d'environnement du même nom, **sans tenir compte de la casse** :
    le champ ``llm_base_url`` lit donc la variable ``LLM_BASE_URL`` du ``.env``.
    """

    model_config = SettingsConfigDict(
        env_file=RACINE_PROJET / ".env",
        env_file_encoding="utf-8",
        # Le .env peut contenir des clés inutiles ici (ex. LOGFIRE_TOKEN) :
        # on les ignore au lieu de lever une erreur.
        extra="ignore",
    )

    # --- Passerelle LLM (compatible OpenAI) ---------------------------------
    llm_base_url: str = Field(
        description="URL de base de l'API de la passerelle, au format OpenAI (…/v1)."
    )
    llm_api_key: SecretStr = Field(
        description=(
            "Clé API de la passerelle. SecretStr = la valeur ne s'affiche jamais "
            "par accident dans un print ou une trace ; on la récupère explicitement "
            "via ``.get_secret_value()`` au moment de l'appel réseau."
        )
    )
    chat_model: str = "k3-agent"

    # --- Embeddings locaux ---------------------------------------------------
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_dim: int = 384  # dimension des vecteurs produits par le modèle ci-dessus

    # --- Découpage en chunks -------------------------------------------------
    chunk_size: int = 1500     # taille cible d'un chunk, en caractères
    chunk_overlap: int = 150   # recouvrement entre chunks voisins (évite de couper une idée en deux)

    # --- Recherche vectorielle ----------------------------------------------
    search_k: int = 5          # nombre de chunks renvoyés par une recherche (top-k)

    # --- Chemins du projet ---------------------------------------------------
    # Calculés à partir de la racine du projet : ce ne sont PAS des variables
    # d'environnement, d'où des propriétés plutôt que des champs pydantic.
    @property
    def DATA_DIR(self) -> Path:
        """Dossier racine des données."""
        return RACINE_PROJET / "data"

    @property
    def INPUT_DIR(self) -> Path:
        """Données brutes fournies (PDF Reddit, Excel NBA)."""
        return self.DATA_DIR / "inputs"

    @property
    def PROCESSED_DIR(self) -> Path:
        """Données transformées produites par le pipeline (corpus, métadonnées)."""
        return self.DATA_DIR / "processed"

    @property
    def VECTOR_DB_DIR(self) -> Path:
        """Index vectoriels FAISS et leurs chunks associés."""
        return self.DATA_DIR / "vector_db"

    @property
    def OCR_CACHE_DIR(self) -> Path:
        """Cache disque de l'OCR vision : une page traitée n'est jamais retraitée."""
        return self.PROCESSED_DIR / "ocr_cache"

    @model_validator(mode="after")
    def _coherence_decoupage(self) -> "Settings":
        """Vérifie la cohérence des paramètres de découpage.

        POURQUOI : un recouvrement supérieur ou égal à la taille du chunk n'a
        aucun sens (chaque chunk serait presque identique au précédent) et fait
        échouer ``RecursiveCharacterTextSplitter`` plus loin, avec un message
        peu parlant. Autant le dire clairement, tout de suite.
        """
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"CHUNK_OVERLAP ({self.chunk_overlap}) doit être strictement "
                f"inférieur à CHUNK_SIZE ({self.chunk_size})."
            )
        return self

    def creer_dossiers(self) -> None:
        """Crée les dossiers de données s'ils n'existent pas (idempotent)."""
        for dossier in (
            self.DATA_DIR,
            self.INPUT_DIR,
            self.PROCESSED_DIR,
            self.VECTOR_DB_DIR,
            self.OCR_CACHE_DIR,
        ):
            dossier.mkdir(parents=True, exist_ok=True)


# Instance unique importable partout : ``from src.config import settings``.
# Elle est créée (et donc validée) au premier import du module.
settings = Settings()

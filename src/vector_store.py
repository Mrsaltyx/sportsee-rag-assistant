"""Gestionnaire d'index vectoriels FAISS (recherche sémantique du RAG).

Rappel pédagogique — à quoi sert ce module ?
--------------------------------------------
Un LLM ne « connaît » pas nos documents. Pour qu'il réponde en s'appuyant
dessus, on traduit chaque chunk en un **vecteur de nombres** (embedding) qui
capture son sens. À la question posée, on la vectorise aussi, puis on cherche
les chunks dont les vecteurs sont les plus proches : ce sont les plus
pertinents, et on les donne au LLM comme contexte.

Choix techniques (POURQUOI) :
- **fastembed / MiniLM multilingue** : embeddings calculés **en local**
  (pas de clé API d'embeddings disponible), modèle léger (~0,2 Go),
  multilingue — nos questions sont en français, nos documents en anglais ;
- **normalisation L2 + IndexFlatIP** : avec des vecteurs normalisés (norme 1),
  le produit scalaire (*Inner Product*) est exactement la **similarité cosinus** ;
- **IndexFlatIP** : recherche exacte et exhaustive. « Flat » = aucune
  approximation. Avec quelques centaines de chunks, c'est instantané et 100 %
  reproductible — inutile d'un index approximatif (IVF, HNSW) qui gagnerait en
  vitesse ce qui n'est pas un problème, et perdrait en exactitude.

Deux stores sont attendus : ``baseline`` (corpus du prototype) et ``main``
(corpus OCR vision nettoyé), pour le comparatif « avant / après ».
"""
import json
import logging
from pathlib import Path

import faiss
import numpy as np
from langchain_community.embeddings import FastEmbedEmbeddings

from src.config import settings
from src.schemas import Chunk

logger = logging.getLogger(__name__)

# Taille des lots d'embeddings : vectoriser 32 textes à la fois amortit le
# coût de démarrage du modèle ONNX tout en bornant la mémoire utilisée.
TAILLE_LOT_EMBEDDINGS = 32

# Instance unique du modèle d'embeddings (chargement paresseux).
# POURQUOI : charger le modèle ONNX prend quelques secondes ; on ne veut le
# faire qu'une fois par processus, même si l'on construit plusieurs index.
_EMBEDDINGS: FastEmbedEmbeddings | None = None


def get_embeddings() -> FastEmbedEmbeddings:
    """Renvoie le modèle d'embeddings local (chargé une seule fois)."""
    global _EMBEDDINGS
    if _EMBEDDINGS is None:
        logger.info("Chargement du modèle d'embeddings %s…", settings.embedding_model)
        _EMBEDDINGS = FastEmbedEmbeddings(model_name=settings.embedding_model)
    return _EMBEDDINGS


def _fichier_index(nom_store: str) -> Path:
    return settings.VECTOR_DB_DIR / f"{nom_store}.faiss"


def _fichier_chunks(nom_store: str) -> Path:
    return settings.VECTOR_DB_DIR / f"{nom_store}.chunks.json"


def construire_index(chunks: list, nom_store: str) -> "VectorStoreLocal":
    """Vectorise les chunks et construit l'index FAISS correspondant.

    Paramètres
    ----------
    chunks : list[Chunk | dict]
        Chunks validés (objets ``Chunk`` ou dicts déjà sérialisés).
    nom_store : str
        Nom du store (« main », « baseline »…). Détermine les fichiers écrits :
        ``data/vector_db/<nom_store>.faiss`` (l'index) et
        ``data/vector_db/<nom_store>.chunks.json`` (les textes + métadonnées,
        dans le même ordre que les vecteurs de l'index).

    Renvoie le store rechargé depuis le disque, prêt à répondre à ``search``.
    """
    if not chunks:
        raise ValueError(f"Aucun chunk fourni pour le store « {nom_store} ».")

    # Uniformisation : on travaille sur des dicts simples (sérialisables).
    dicts = [c.model_dump() if isinstance(c, Chunk) else dict(c) for c in chunks]
    textes = [d["text"] for d in dicts]

    embeddings = get_embeddings()
    vecteurs: list[list[float]] = []
    for debut in range(0, len(textes), TAILLE_LOT_EMBEDDINGS):
        lot = textes[debut : debut + TAILLE_LOT_EMBEDDINGS]
        vecteurs.extend(embeddings.embed_documents(lot))
        logger.info(
            "Store « %s » : embeddings %d/%d", nom_store, min(debut + TAILLE_LOT_EMBEDDINGS, len(textes)), len(textes)
        )

    # Conversion en matrice float32 (le type attendu par FAISS) puis
    # normalisation L2 : après cela, produit scalaire = similarité cosinus.
    matrice = np.array(vecteurs, dtype="float32")
    if matrice.shape[1] != settings.embedding_dim:
        raise ValueError(
            f"Dimension d'embedding inattendue : {matrice.shape[1]} "
            f"(attendu {settings.embedding_dim}). Vérifier EMBEDDING_MODEL."
        )
    faiss.normalize_L2(matrice)

    index = faiss.IndexFlatIP(settings.embedding_dim)
    index.add(matrice)

    settings.VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    _ecrire_index(index, _fichier_index(nom_store))
    _fichier_chunks(nom_store).write_text(
        json.dumps(dicts, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(
        "Store « %s » écrit : %s (+ %s)",
        nom_store, _fichier_index(nom_store).name, _fichier_chunks(nom_store).name,
    )
    return charger_store(nom_store)


# ---------------------------------------------------------------------------
# Entrées/sorties FAISS contournant un bug Windows
# ---------------------------------------------------------------------------
# POURQUOI ces deux fonctions : le chemin du projet contient des caractères
# non-ASCII (« Évaluez…d'un_LLM »). Or les fonctions C++ ``faiss.write_index``
# et ``faiss.read_index`` échouent sur les chemins non-ASCII sous Windows
# (« could not open … for writing »). On passe donc par la (dé)sérialisation
# en mémoire — faiss fournit ``serialize_index``/``deserialize_index`` — et on
# laisse Python (qui, lui, gère l'UTF-8) écrire/lire les octets sur le disque.
def _ecrire_index(index: "faiss.Index", chemin: Path) -> None:
    """Sérialise l'index en mémoire puis l'écrit via Python (compatible UTF-8)."""
    octets = faiss.serialize_index(index)
    chemin.write_bytes(bytes(octets))


def _lire_index(chemin: Path) -> "faiss.Index":
    """Lit les octets via Python puis désérialise l'index FAISS."""
    import numpy as _np

    octets = _np.frombuffer(chemin.read_bytes(), dtype="uint8")
    return faiss.deserialize_index(octets)


class VectorStoreLocal:
    """Store vectoriel FAISS rechargé depuis le disque, avec recherche cosinus.

    L'objet réunit les deux moitiés persistées : l'index FAISS (les vecteurs)
    et le JSON des chunks (les textes + métadonnées, dans le même ordre).
    """

    def __init__(self, nom_store: str):
        self.nom_store = nom_store
        self.index = _lire_index(_fichier_index(nom_store))
        self.chunks: list[dict] = json.loads(
            _fichier_chunks(nom_store).read_text(encoding="utf-8")
        )
        # Garde-fou de cohérence : l'index et la liste de chunks doivent avoir
        # la même longueur, sinon la recherche renverrait des correspondances
        # décalées (silencieusement fausses).
        if self.index.ntotal != len(self.chunks):
            raise ValueError(
                f"Store « {nom_store} » incohérent : {self.index.ntotal} vecteurs "
                f"pour {len(self.chunks)} chunks. Reconstruire l'index."
            )
        self.embeddings = get_embeddings()

    def search(self, requete: str, k: int | None = None) -> list[dict]:
        """Recherche les ``k`` chunks les plus proches de la requête.

        Renvoie une liste de dicts ``{id, text, metadata, score}`` triée par
        pertinence décroissante. Le score est la similarité cosinus exprimée
        en pourcentage (0-100 %) : 100 % = sens identique, ~0 % = sans rapport.
        """
        k = k or settings.search_k
        question = np.array([self.embeddings.embed_query(requete)], dtype="float32")
        faiss.normalize_L2(question)  # même normalisation qu'à l'indexation !
        scores, indices = self.index.search(question, k)

        resultats: list[dict] = []
        for score, indice in zip(scores[0], indices[0]):
            if indice < 0:  # FAISS renvoie -1 pour les cases vides
                continue
            chunk = self.chunks[indice]
            resultats.append(
                {
                    "id": chunk["id"],
                    "text": chunk["text"],
                    "metadata": chunk["metadata"],
                    # Cosinus borné à [0, 1] puis mis en pourcentage.
                    "score": round(max(0.0, min(1.0, float(score))) * 100, 1),
                }
            )
        # Tri décroissant explicite (FAISS trie déjà, mais on ne dépend pas
        # d'un détail d'implémentation pour un contrat aussi visible).
        resultats.sort(key=lambda r: r["score"], reverse=True)
        return resultats


def charger_store(nom_store: str) -> VectorStoreLocal:
    """Recharge un store précédemment construit (« main », « baseline »…)."""
    return VectorStoreLocal(nom_store)

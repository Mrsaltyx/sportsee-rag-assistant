"""Pipeline de préparation des données du RAG SportSee (Étape 1).

Vue d'ensemble (le « pourquoi » avant le « comment »)
-----------------------------------------------------
Le corpus principal est constitué de 4 PDF Reddit qui sont des **impressions
d'écran sans couche texte** : impossible d'en extraire le texte directement.
Le pipeline enchaîne donc :

1. **Extraction** — OCR par le modèle de vision de la passerelle, page par
   page, avec **cache disque par page** (une page transcrite n'est jamais
   retraitée : les relances sont gratuites) ;
2. **Nettoyage conservateur** — on supprime uniquement le bruit d'interface
   Reddit (boutons, horodatages), jamais le fond ;
3. **Découpage** — en chunks validés Pydantic, prêts pour l'index vectoriel ;
4. **Métadonnées** — un agent Pydantic AI produit un ``ReportMetadata`` validé
   par fil Reddit (alimentera la table SQL ``reports`` à l'Étape 2).

Un corpus **baseline** (chunks du prototype d'origine, tels quels) est aussi
reconstruit pour pouvoir comparer honnêtement « avant / après ».

CLI :
    python -m src.data_pipeline --corpus main      # OCR + nettoyage + chunks
    python -m src.data_pipeline --corpus baseline  # chunks du prototype tels quels
    python -m src.data_pipeline --corpus meta      # métadonnées Pydantic AI
    python -m src.data_pipeline --corpus main --limit-pages 5   # test rapide
"""
import argparse
import base64
import io
import json
import logging
import pickle
import re
import sys
from pathlib import Path

import pymupdf  # PyMuPDF : rasterisation des pages PDF en images
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PIL import Image
from pydantic import ValidationError
from pypdf import PdfReader

from src.config import settings
from src.llm import chat, get_chat_client
from src.schemas import (
    Chunk,
    IngestionReport,
    PageOCRResult,
    RawDocument,
    ReportMetadata,
)

logger = logging.getLogger(__name__)

# Les 4 PDF Reddit du corpus principal (fils de discussion r/nba imprimés en PDF).
PDFS_REDDIT = [f"Reddit {i}.pdf" for i in range(1, 5)]

# Seuil sous lequel la « couche texte » d'un PDF est considérée comme absente.
# POURQUOI 100 : un PDF image peut contenir quelques caractères parasites
# (en-têtes, numéros) sans aucun contenu réel ; 100 caractères, c'est moins
# qu'une phrase — en dessous, on bascule sur l'OCR vision.
SEUIL_CARACTERES_COUCHE_TEXTE = 100

# Prompt de transcription envoyé au modèle de vision (identique au PoC validé
# dans tests/vision_ocr_poc.py — ne pas changer ce qui a été éprouvé).
PROMPT_OCR = (
    "Transcris fidèlement tout le texte visible de cette capture d'écran "
    "d'un fil Reddit r/nba. Conserve la structure (titre, commentaires, "
    "noms d'utilisateurs). Ignore les éléments d'interface (boutons "
    "'Répondre', icônes). Réponds UNIQUEMENT avec le texte transcrit."
)

# Budget de tokens généreux pour l'OCR : le modèle « raisonne » avant de
# répondre (ses tokens de raisonnement consomment le budget), et une page
# dense de commentaires peut produire une longue transcription.
MAX_TOKENS_OCR = 8000

# Nombre de caractères de contexte transmis à l'agent de métadonnées :
# assez pour couvrir le titre du fil et les commentaires les plus votés
# (en haut du fil), sans saturer la fenêtre du modèle.
MAX_CARACTERES_META = 6000


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
def extraire_pdf_couche_texte(chemin: Path) -> str | None:
    """Tente d'extraire le texte « natif » d'un PDF (sa couche texte).

    POURQUOI cette fonction si nos 4 PDF sont des images ? Parce que le
    pipeline doit rester **générique** : si demain SportSee ingère les PDF
    d'un autre club (avec couche texte), ce « fast-path » évite 100 % des
    appels OCR, coûteux en temps. Il ne sert pas ici, il servira ailleurs.

    Renvoie ``None`` si moins de 100 caractères sont extraits (= pas de vraie
    couche texte → il faudra l'OCR vision).
    """
    try:
        lecteur = PdfReader(str(chemin))
        texte = "\n".join((page.extract_text() or "") for page in lecteur.pages)
    except Exception as exc:
        logger.warning("Lecture de la couche texte impossible pour %s : %s", chemin.name, exc)
        return None
    texte = texte.strip()
    if len(texte) < SEUIL_CARACTERES_COUCHE_TEXTE:
        logger.info(
            "%s : pas de couche texte exploitable (%d caractères) -> OCR vision.",
            chemin.name,
            len(texte),
        )
        return None
    return texte


def _page_vers_data_uri(page: pymupdf.Page) -> str:
    """Rasterise une page PDF en PNG 150 DPI et l'encode en data URI base64.

    POURQUOI 150 DPI : compromis validé par le PoC — assez net pour que le
    modèle lise les petits textes des commentaires, assez compact pour rester
    dans les limites de taille des requêtes HTTP.
    """
    pix = page.get_pixmap(dpi=150)
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    tampon = io.BytesIO()
    image.save(tampon, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(tampon.getvalue()).decode("ascii")


def _fichier_cache_page(dossier_cache: Path, numero_page: int) -> Path:
    """Chemin du fichier de cache d'une page (format PageOCRResult en JSON)."""
    return dossier_cache / f"page_{numero_page}.json"


def extraire_pdf_vision(chemin: Path, limite_pages: int | None = None) -> list[PageOCRResult]:
    """OCRise un PDF image page par page grâce au modèle de vision.

    Paramètres
    ----------
    chemin : Path
        PDF à transcrire.
    limite_pages : int | None
        Si fourni, seules les ``limite_pages`` premières pages sont traitées
        (utile pour tester rapidement sans payer le coût des 84 pages).

    Cache disque (POURQUOI) : chaque page réussie est écrite dans
    ``data/processed/ocr_cache/<nom_pdf>/page_<n>.json``. Relancer le pipeline
    après un plantage ou une coupure (limite de temps du shell) reprend donc
    **exactement où l'on en était**, sans reconsommer d'appels API.
    Note : seules les pages réussies sont mises en cache — une page en échec
    sera retentée à la prochaine exécution.

    Robustesse : chaque page passe par ``chat()``, qui applique déjà
    temperature=1, 2 relances sur contenu vide, repli sur reasoning_content
    et un timeout de 180 s par requête.
    """
    dossier_cache = settings.OCR_CACHE_DIR / chemin.stem
    dossier_cache.mkdir(parents=True, exist_ok=True)

    document = pymupdf.open(str(chemin))
    nb_pages = document.page_count
    if limite_pages is not None:
        nb_pages = min(nb_pages, limite_pages)

    client = get_chat_client()  # un seul client HTTP pour tout le document
    resultats: list[PageOCRResult] = []

    for numero in range(nb_pages):
        cache = _fichier_cache_page(dossier_cache, numero)
        if cache.exists():
            # Page déjà transcrite lors d'une exécution précédente : on recharge.
            resultat = PageOCRResult.model_validate_json(cache.read_text(encoding="utf-8"))
            resultats.append(resultat)
            logger.info(
                "%s page %d/%d : en cache (%d caractères).",
                chemin.name, numero + 1, nb_pages, resultat.nb_caracteres,
            )
            continue

        logger.info("%s page %d/%d : OCR vision en cours…", chemin.name, numero + 1, nb_pages)
        try:
            page = document.load_page(numero)
            data_uri = _page_vers_data_uri(page)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PROMPT_OCR},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                }
            ]
            texte = chat(messages, max_tokens=MAX_TOKENS_OCR, client=client)
            resultat = PageOCRResult(
                page=numero, statut="ok", texte=texte, nb_caracteres=len(texte)
            )
            # Écriture immédiate du cache : même si le process meurt à la page
            # suivante, cette page-ci est acquise.
            cache.write_text(
                resultat.model_dump_json(indent=2), encoding="utf-8"
            )
        except Exception as exc:
            # Pas de cache en cas d'échec : la page sera retentée à la relance.
            logger.error("%s page %d/%d : échec OCR (%s).", chemin.name, numero + 1, nb_pages, exc)
            resultat = PageOCRResult(page=numero, statut="echec", texte="", nb_caracteres=0)
        resultats.append(resultat)

    document.close()
    return resultats


# ---------------------------------------------------------------------------
# Nettoyage
# ---------------------------------------------------------------------------
# Lignes d'interface Reddit repérées dans les transcriptions (comparaison en
# minuscules, après strip). Ce sont des éléments de CHROME du site, pas du
# contenu : ils ne portent aucune information sur le basket.
_LIGNES_UI_EXACTES = {
    "répondre",
    "se connecter",
    "accéder au contenu principal",
    "rechercher dans r/nba",
    "[supprimé]",
}

# Bruit d'interface sous forme de motifs (lignes entières) :
# - « Comm. du 12/06/2025 …» : date d'impression du commentaire ;
# - « il y a 3 j » : horodatage relatif ;
# - « 128 » : compteur de votes isolé sur sa ligne ;
# - « 5 réponses supplémentaires » : bandeau de repli des réponses.
_MOTIFS_LIGNES_UI = [
    re.compile(r"^comm\.\s+du\b", re.IGNORECASE),
    re.compile(r"^il y a\b", re.IGNORECASE),
    re.compile(r"^-?\d+$"),
    re.compile(r"^\d[\d\s]*réponses?\s+supplémentaires?$", re.IGNORECASE),
]


def nettoyer_texte_reddit(texte: str) -> str:
    """Nettoie **conservativement** la transcription d'un fil Reddit.

    POURQUOI « conservateur » ? Chaque suppression est un risque de perdre du
    contenu utile (un score, un nombre de points…). On ne supprime donc QUE
    les lignes d'interface clairement identifiées, et on ne touche jamais au
    texte à l'intérieur d'une ligne. En cas de doute, on garde.

    Opérations :
    1. suppression des lignes d'interface isolées (boutons, horodatages,
       compteurs de votes, bandeaux) ;
    2. suppression des espaces en fin de ligne ;
    3. écrasement des suites de lignes vides (3+ sauts -> 1 ligne vide max).
    """
    lignes_propres: list[str] = []
    for ligne_brute in texte.splitlines():
        ligne = ligne_brute.strip()
        if not ligne:
            lignes_propres.append("")  # on garde la structure des paragraphes
            continue
        if ligne.lower() in _LIGNES_UI_EXACTES:
            continue
        if any(motif.match(ligne) for motif in _MOTIFS_LIGNES_UI):
            continue
        lignes_propres.append(ligne)

    texte_propre = "\n".join(lignes_propres)
    # 3 sauts de ligne ou plus -> 2 (une seule ligne vide entre paragraphes).
    texte_propre = re.sub(r"\n{3,}", "\n\n", texte_propre)
    return texte_propre.strip()


# ---------------------------------------------------------------------------
# Découpage en chunks
# ---------------------------------------------------------------------------
def _slugifier(source: str) -> str:
    """Transforme un nom de fichier en préfixe d'identifiant stable.

    « Reddit 1.pdf » -> « reddit_1_pdf ». POURQUOI : des ids de chunks stables
    et lisibles permettent de retrouver l'origine d'un chunk dans les logs et
    les évaluations, et rendent la ré-indexation déterministe (mêmes ids à
    chaque exécution pour les mêmes données).
    """
    slug = re.sub(r"[^a-z0-9]+", "_", source.lower())
    return slug.strip("_")


def decouper_en_chunks(documents: list[RawDocument]) -> tuple[list[Chunk], list[dict]]:
    """Découpe des documents validés en chunks eux-mêmes validés.

    POURQUOI ``RecursiveCharacterTextSplitter`` : il coupe d'abord aux
    frontières naturelles (paragraphes, puis phrases, puis mots) au lieu de
    couper au milieu d'une phrase — le chunk garde son sens, ce qui améliore
    directement la pertinence de la recherche vectorielle.

    Renvoie ``(chunks_valides, rejets)`` : chaque chunk est validé par
    Pydantic ; un chunk invalide n'arrête pas le pipeline, il est consigné
    dans ``rejets`` avec la raison (traçabilité pour le rapport d'ingestion).
    """
    decoupeur = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks_valides: list[Chunk] = []
    rejets: list[dict] = []

    for doc in documents:
        slug = _slugifier(doc.source)
        morceaux = decoupeur.split_text(doc.content)
        for position, morceau in enumerate(morceaux):
            identifiant = f"{slug}_{position}"
            # Le metadata du chunk hérite de celui du document et garantit
            # la présence de « source » (exigée par le schéma Chunk).
            metadata = dict(doc.metadata)
            metadata["source"] = doc.source
            try:
                chunks_valides.append(Chunk(id=identifiant, text=morceau, metadata=metadata))
            except ValidationError as exc:
                logger.warning("Chunk rejeté (%s) : %s", identifiant, exc)
                rejets.append({"id": identifiant, "source": doc.source, "raison": str(exc)})

    return chunks_valides, rejets


# ---------------------------------------------------------------------------
# Utilitaires de persistance
# ---------------------------------------------------------------------------
def _ecrire_json(chemin: Path, donnees) -> None:
    """Écrit un JSON lisible (UTF-8, accents conservés, indenté).

    ``ensure_ascii=False`` : le corpus est en français/anglais, garder les
    accents en clair facilite la relecture humaine des fichiers produits.
    """
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(
        json.dumps(donnees, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("Écrit : %s", chemin)


# ---------------------------------------------------------------------------
# Corpus principal (OCR vision + nettoyage + chunks)
# ---------------------------------------------------------------------------
def construire_corpus_principal(limite_pages: int | None = None) -> IngestionReport:
    """Construit le corpus principal : 4 PDF Reddit -> chunks validés.

    Enchaîne extraction (couche texte si présente, sinon OCR vision),
    nettoyage conservateur, validation Pydantic et découpage. Écrit
    ``data/processed/corpus_main.json`` et renvoie un ``IngestionReport``.
    """
    rapport = IngestionReport()
    documents: list[RawDocument] = []

    for nom_pdf in PDFS_REDDIT:
        chemin = settings.INPUT_DIR / nom_pdf
        if not chemin.exists():
            logger.error("Fichier introuvable : %s", chemin)
            rapport.rejets.append({"source": nom_pdf, "raison": "fichier introuvable"})
            continue

        # 1. Extraction : fast-path couche texte (inutile ici, utile ailleurs),
        #    sinon OCR vision page par page.
        texte = extraire_pdf_couche_texte(chemin)
        nb_ok = nb_echec = 0
        if texte is None:
            pages = extraire_pdf_vision(chemin, limite_pages=limite_pages)
            nb_ok = sum(1 for p in pages if p.statut == "ok")
            nb_echec = sum(1 for p in pages if p.statut == "echec")
            for p in pages:
                if p.statut == "echec":
                    rapport.rejets.append(
                        {"source": nom_pdf, "page": p.page, "raison": "OCR vide après relances"}
                    )
            texte = "\n\n".join(p.texte for p in pages if p.statut == "ok")
        rapport.nb_pages_ocr += nb_ok
        rapport.nb_pages_echec += nb_echec

        # 2. Nettoyage conservateur.
        texte_propre = nettoyer_texte_reddit(texte)

        # 3. Validation du document (fail fast si le nettoyage a tout vidé).
        try:
            documents.append(
                RawDocument(
                    source=nom_pdf,
                    doc_type="pdf_reddit",
                    content=texte_propre,
                    metadata={
                        "filename": nom_pdf,
                        "source": nom_pdf,
                        "nb_pages_ocr_ok": nb_ok,
                    },
                )
            )
            rapport.nb_documents += 1
        except ValidationError as exc:
            logger.error("Document rejeté (%s) : %s", nom_pdf, exc)
            rapport.rejets.append({"source": nom_pdf, "raison": f"document invalide : {exc}"})

    # 4. Découpage en chunks validés.
    chunks, rejets_chunks = decouper_en_chunks(documents)
    rapport.nb_chunks = len(chunks)
    rapport.rejets.extend(rejets_chunks)

    _ecrire_json(
        settings.PROCESSED_DIR / "corpus_main.json",
        [chunk.model_dump() for chunk in chunks],
    )
    return rapport


# ---------------------------------------------------------------------------
# Corpus baseline (chunks du prototype, tels quels)
# ---------------------------------------------------------------------------
def construire_corpus_baseline() -> IngestionReport:
    """Reconstruit le corpus de la BASELINE à partir du pickle du prototype.

    POURQUOI réutiliser ces chunks tels quels (y compris les 202 chunks Excel
    en texte brut, pourtant de mauvaise qualité) ? Parce que la baseline sert
    de **point de comparaison honnête** : pour mesurer l'apport de notre
    pipeline, il faut évaluer le RAG sur exactement le même contenu que le
    prototype — défauts inclus.

    La validation Pydantic reste active, en mode **tolérant** : un chunk
    invalide est consigné dans le rapport puis ignoré (log + skip), il ne fait
    pas échouer toute la baseline.
    """
    rapport = IngestionReport()
    chemin_pickle = settings.PROCESSED_DIR / "prototype_easyocr_chunks.pkl"
    with open(chemin_pickle, "rb") as f:
        chunks_bruts = pickle.load(f)
    logger.info("%d chunks bruts chargés depuis %s", len(chunks_bruts), chemin_pickle.name)

    chunks: list[Chunk] = []
    for brut in chunks_bruts:
        try:
            chunks.append(Chunk(**brut))
        except (ValidationError, TypeError) as exc:
            logger.warning("Chunk baseline rejeté : %s", exc)
            rej = {"raison": str(exc)}
            if isinstance(brut, dict):
                rej["id"] = brut.get("id", "?")
            rapport.rejets.append(rej)

    rapport.nb_chunks = len(chunks)
    rapport.nb_documents = len(
        {c.metadata.get("filename", c.metadata["source"]) for c in chunks}
    )
    _ecrire_json(
        settings.PROCESSED_DIR / "corpus_baseline.json",
        [chunk.model_dump() for chunk in chunks],
    )
    return rapport


# ---------------------------------------------------------------------------
# Métadonnées structurées par Pydantic AI
# ---------------------------------------------------------------------------
def _texte_nettoye_depuis_ocr(nom_pdf: str) -> str:
    """Reconstitue le texte nettoyé d'un PDF depuis le cache OCR.

    Passe par ``extraire_pdf_vision`` qui lit le cache sans rappeler l'API :
    si ``--corpus main`` a déjà tourné, cette étape est gratuite.
    """
    pages = extraire_pdf_vision(settings.INPUT_DIR / nom_pdf)
    texte = "\n\n".join(p.texte for p in pages if p.statut == "ok")
    return nettoyer_texte_reddit(texte)


def analyser_documents_avec_pydantic_ai() -> list[dict]:
    """Produit un ``ReportMetadata`` validé pour chacun des 4 fils Reddit.

    POURQUOI Pydantic AI plutôt qu'un appel LLM brut : l'agent impose le
    schéma de sortie — le LLM doit renvoyer un JSON conforme à
    ``ReportMetadata``, que Pydantic valide. Si la sortie est malformée,
    l'agent la fait corriger automatiquement. Ces métadonnées alimenteront
    la table SQL ``reports`` à l'Étape 2.

    Robustesse : 1 relance en cas d'échec, puis repli sur des métadonnées
    minimales (champs vides) consignées en log — l'étape ne doit jamais
    bloquer le pipeline pour un seul document capricieux.

    Écrit ``data/processed/reports_metadata.json``.
    """
    from pydantic_ai import Agent, ModelSettings
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    provider = OpenAIProvider(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key.get_secret_value(),
    )
    modele = OpenAIChatModel(settings.chat_model, provider=provider)
    instructions = (
        "Tu es un analyste sportif spécialiste de la NBA. Tu extrais des "
        "métadonnées structurées de transcriptions OCR de fils Reddit r/nba. "
        "Réponds uniquement via la structure demandée."
    )
    agent = Agent(
        modele,
        output_type=ReportMetadata,
        model_settings=ModelSettings(temperature=1, max_tokens=4000),
        instructions=instructions,
    )
    # Agent de SECOURS en mode « JSON par prompt ». POURQUOI : le mode par
    # défaut de Pydantic AI (appel d'outil) a ponctuellement produit une sortie
    # vide valide sur un document (Reddit 4) — tous les champs du schéma ayant
    # des valeurs par défaut, « {} » passe la validation sans rien contenir.
    # PromptedOutput impose la rédaction du JSON dans le corps de la réponse.
    from pydantic_ai.output import PromptedOutput

    agent_secours = Agent(
        modele,
        output_type=PromptedOutput(ReportMetadata),
        model_settings=ModelSettings(temperature=1, max_tokens=4000),
        instructions=instructions,
    )

    resultats: list[dict] = []
    for nom_pdf in PDFS_REDDIT:
        texte = _texte_nettoye_depuis_ocr(nom_pdf)
        extrait = texte[:MAX_CARACTERES_META]
        prompt = (
            f"Voici la transcription OCR (nettoyée) du document « {nom_pdf} », "
            "impression d'un fil de discussion Reddit r/nba. Extrais :\n"
            "- titre : le nom du document ;\n"
            "- fil_reddit : le titre du fil de discussion ;\n"
            "- joueurs_cites : les joueurs NBA cités ;\n"
            "- equipes_citees : les équipes NBA citées (noms complets) ;\n"
            "- themes : 2 à 5 thèmes principaux du débat ;\n"
            "- resume : un résumé du fil en 2-3 phrases, en français.\n\n"
            f"TRANSCRIPTION :\n{extrait}"
        )

        metadata: ReportMetadata | None = None
        for tentative in (1, 2):  # essai initial + 1 relance
            try:
                # 2e tentative : on bascule sur l'agent de secours (JSON par
                # prompt) qui contourne le bug de sortie vide du mode outil.
                agent_actif = agent if tentative == 1 else agent_secours
                metadata = agent_actif.run_sync(prompt).output
                # Sortie « techniquement valide mais vide » = échec métier.
                if not (metadata.fil_reddit or metadata.resume):
                    logger.warning(
                        "%s : sortie vide (tentative %d/2), bascule de stratégie.",
                        nom_pdf, tentative,
                    )
                    metadata = None
                    continue
                break
            except Exception as exc:
                logger.warning(
                    "%s : extraction de métadonnées, tentative %d/2 en échec : %s",
                    nom_pdf, tentative, exc,
                )

        if metadata is None:
            logger.error("%s : métadonnées minimales de repli (champs vides).", nom_pdf)
            resultats.append(
                {
                    "fichier": nom_pdf,
                    "statut": "echec",
                    "metadata": ReportMetadata(titre=nom_pdf).model_dump(),
                }
            )
        else:
            logger.info(
                "%s : métadonnées extraites (%d joueurs, %d équipes).",
                nom_pdf, len(metadata.joueurs_cites), len(metadata.equipes_citees),
            )
            resultats.append(
                {"fichier": nom_pdf, "statut": "ok", "metadata": metadata.model_dump()}
            )

    _ecrire_json(settings.PROCESSED_DIR / "reports_metadata.json", resultats)
    return resultats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    """Point d'entrée en ligne de commande (voir le docstring du module)."""
    # La console Windows n'est pas toujours en UTF-8 : on force l'encodage pour
    # que les accents des logs et rapports s'affichent correctement.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s — %(message)s",
    )
    settings.creer_dossiers()

    analyseur = argparse.ArgumentParser(
        description="Pipeline de préparation des données du RAG SportSee."
    )
    analyseur.add_argument(
        "--corpus",
        choices=["main", "baseline", "meta"],
        required=True,
        help="main = OCR + chunks du corpus principal ; baseline = chunks du "
        "prototype ; meta = métadonnées des fils (Pydantic AI).",
    )
    analyseur.add_argument(
        "--limit-pages",
        type=int,
        default=None,
        help="(main) ne traiter que les N premières pages de chaque PDF — test rapide.",
    )
    args = analyseur.parse_args()

    if args.corpus == "main":
        construire_corpus_principal(limite_pages=args.limit_pages).afficher()
    elif args.corpus == "baseline":
        construire_corpus_baseline().afficher()
    else:
        analyser_documents_avec_pydantic_ai()


if __name__ == "__main__":
    main()

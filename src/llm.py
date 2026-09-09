"""Fabrique unique d'accès au LLM de la passerelle (compatible OpenAI).

POURQUOI un module dédié ?
--------------------------
Les tests préliminaires (voir ``docs/journal.md``) ont révélé deux bizarreries
de la passerelle :

1. Elle **refuse toute température différente de 1** (erreur HTTP 400) ;
2. Le modèle est un **modèle à raisonnement** : il arrive que toute la réponse
   parte dans le champ ``reasoning_content`` et que ``content`` soit vide.

Centraliser l'accès ici garantit que **tout le projet** passe par les mêmes
garde-fous (``temperature=1``, relances automatiques, repli sur
``reasoning_content``) au lieu de réécrire cette logique à chaque appel.
"""
import logging
import time

from langchain_openai import ChatOpenAI
from openai import OpenAI

from src.config import settings

logger = logging.getLogger(__name__)

# Seule valeur acceptée par la passerelle (erreur 400 sinon). Constante nommée
# pour que le « pourquoi » soit visible partout où elle est utilisée.
TEMPERATURE_PASARELLE = 1.0

# Nombre total de tentatives d'un appel chat : 1 essai initial + 2 relances.
NB_TENTATIVES_MAX = 3


def get_chat_client() -> OpenAI:
    """Renvoie un client HTTP ``openai.OpenAI`` configuré depuis ``settings``.

    - ``timeout=180`` : une page Reddit rasterisée à 150 DPI est une image
      lourde ; la transcription par le modèle de vision peut prendre plus
      d'une minute. 180 s par requête évite les coupures prématurées.
    - ``max_retries=0`` : les relances sont gérées par ``chat()`` ci-dessous,
      qui sait aussi traiter le cas « contenu vide » (que le SDK, lui, ne
      considère pas comme une erreur).
    """
    return OpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key.get_secret_value(),
        timeout=180.0,
        max_retries=0,
    )


def chat(messages: list[dict], max_tokens: int = 4000, client: OpenAI | None = None) -> str:
    """Envoie une conversation au LLM et renvoie le texte de la réponse.

    Paramètres
    ----------
    messages : list[dict]
        Messages au format OpenAI (``[{"role": "user", "content": …}]``).
        Le contenu peut être multimodal (texte + image en data URI) pour
        l'OCR vision.
    max_tokens : int
        Budget maximal de tokens de la réponse.
    client : OpenAI | None
        Client réutilisable (évite de recréer une connexion HTTP à chaque
        appel quand on boucle sur 84 pages d'OCR).

    Comportement de robustesse (POURQUOI) :
    - ``temperature=1`` imposée : toute autre valeur est refusée (400) ;
    - jusqu'à **2 relances** si ``content`` est vide ou si l'appel échoue ;
    - en dernier recours, repli sur ``reasoning_content`` (modèle à
      raisonnement) si celui-ci contient du texte ;
    - après épuisement, lève une ``RuntimeError`` au message explicite.
    """
    client = client or get_chat_client()
    derniere_erreur: Exception | None = None
    secours_raisonnement = ""  # texte de reasoning_content gardé sous le coude

    for tentative in range(1, NB_TENTATIVES_MAX + 1):
        try:
            reponse = client.chat.completions.create(
                model=settings.chat_model,
                messages=messages,
                temperature=TEMPERATURE_PASARELLE,
                max_tokens=max_tokens,
            )
            if not reponse.choices:
                logger.warning("Tentative %d/%d : réponse sans aucun choix.", tentative, NB_TENTATIVES_MAX)
                continue
            message = reponse.choices[0].message
            contenu = (message.content or "").strip()
            if contenu:
                return contenu
            # Content vide : le modèle a peut-être tout mis dans son raisonnement.
            extra = getattr(message, "model_extra", None) or {}
            raisonnement = (extra.get("reasoning_content") or "").strip()
            if raisonnement:
                secours_raisonnement = raisonnement
            logger.warning(
                "Tentative %d/%d : content vide%s — nouvelle tentative…",
                tentative,
                NB_TENTATIVES_MAX,
                " (reasoning_content récupéré en secours)" if raisonnement else "",
            )
        except Exception as exc:  # erreurs réseau, timeout, 5xx de la passerelle…
            derniere_erreur = exc
            logger.warning("Tentative %d/%d : erreur d'appel API : %s", tentative, NB_TENTATIVES_MAX, exc)
        # Petite pause avant de relancer : ménage la passerelle et laisse passer
        # d'éventuelles erreurs transitoires.
        if tentative < NB_TENTATIVES_MAX:
            time.sleep(2)

    if secours_raisonnement:
        logger.warning(
            "content resté vide après %d tentatives : on utilise reasoning_content en secours.",
            NB_TENTATIVES_MAX,
        )
        return secours_raisonnement
    raise RuntimeError(
        f"Le LLM n'a renvoyé aucun contenu exploitable après {NB_TENTATIVES_MAX} tentatives. "
        f"Dernière erreur rencontrée : {derniere_erreur!r}"
    )


def get_langchain_llm(max_tokens: int = 4000) -> ChatOpenAI:
    """Renvoie un ``ChatOpenAI`` LangChain prêt pour les chaînes LangChain / RAGAS.

    POURQUOI une fabrique séparée : LangChain encapsule le LLM dans ses propres
    objets (chaînes, wrappers RAGAS). On lui fournit ici un client déjà
    configuré avec les contraintes de la passerelle (``temperature=1``,
    timeout généreux). Pour RAGAS, penser à envelopper ce LLM avec
    ``LangchainLLMWrapper(llm, bypass_temperature=True)`` : sinon RAGAS force
    ``temperature=0.01`` et la passerelle répond 400 (voir journal).
    """
    return ChatOpenAI(
        model=settings.chat_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key.get_secret_value(),
        temperature=TEMPERATURE_PASARELLE,
        max_tokens=max_tokens,
        timeout=180,
        max_retries=2,
    )

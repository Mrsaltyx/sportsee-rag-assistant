# Audit technique du prototype RAG existant

> **Résumé pour les novices** : le prototype est un assistant de questions-réponses sur la
> NBA. Il lit des documents, les découpe, les transforme en « coordonnées » (embeddings)
> rangées dans un index (FAISS), puis, à chaque question, récupère les morceaux les plus
> proches et demande au LLM de répondre avec. L'audit ci-dessous liste ce qui est solide,
> ce qui est fragile et ce qui manque pour un usage en production.

**Périmètre audité** : dossier `P10_DSML/P10_DSML` fourni par Sarah
(`MistralChat.py`, `indexer.py`, `utils/config.py`, `utils/data_loader.py`,
`utils/vector_store.py`, `requirements.txt`, `.env`, `vector_db/`).

## 1. Architecture constatée

```
inputs/ (PDF, Excel)
   → data_loader.py  : extraction texte (PyPDF2, fallback EasyOCR ; Excel → to_string)
   → vector_store.py : découpage (RecursiveCharacterTextSplitter, 1500/150 car.)
                       embeddings mistral-embed → FAISS IndexFlatIP (cosinus)
MistralChat.py (Streamlit)
   → search top-k=5 → prompt « NBA Analyst AI » → mistral-small-latest → réponse
```

## 2. Points forts

- Séparation claire des responsabilités (`data_loader` / `vector_store` / app).
- Similarité cosinus correctement implémentée (normalisation L2 + `IndexFlatIP`).
- Journalisation `logging` présente sur les étapes principales.
- Température basse (0,1) pour limiter l'invention — bon réflexe.

## 3. Défauts critiques (bloquants ou à fort impact)

| # | Gravité | Constat | Conséquence |
|---|---|---|---|
| C1 | 🔴 | `MISTRAL_API_KEY` vide dans le `.env` fourni | Le prototype **ne démarre pas** ; l'index FAISS fourni est inexploitable (les embeddings de requête exigent l'API). |
| C2 | 🔴 | Excel indexé via `DataFrame.to_string()` | Les statistiques deviennent un texte géant sans structure : les questions chiffrées (« meilleur % à 3 pts ») tombent sur des chunks tronqués → **réponses fausses ou inventées**. C'est le cœur du problème remonté par Sarah. |
| C3 | 🔴 | Aucune évaluation objective | Impossible de savoir si le système répond bien : pas de jeu de test, pas de métriques, pas de traçabilité. |
| C4 | 🟠 | Aucune validation de données | Une cellule vide ou mal typée dans l'Excel se propage silencieusement jusqu'à la réponse. |
| C5 | 🟠 | Colonne Excel `15:00:00` non corrigée | Excel a transformé l'en-tête « 3PM » en heure ; le pipeline ne détecte ni ne corrige cette corruption. |

## 4. Défauts de robustesse et de maintenabilité

- `requirements.txt` incomplet (`easyocr` non versionné, `faiss-cpu` présent mais
  `PyPDF2` y est alors que `pdfplumber` serait plus fiable).
- Gestion d'erreurs des embeddings : en cas d'échec d'un lot, des **vecteurs nuls** sont
  insérés dans l'index (`vector_store.py`) → faux voisins silencieux.
- Double `except Exception` dupliqué (lignes 110-132 de `vector_store.py`) — code mort.
- Le découpage de l'Excel produit des lignes coupées en plein milieu (pas de conscience
  tabulaire).
- Pas de `.gitignore` adapté (`.env` versionné par erreur possible), pas de tests.
- L'OCR EasyOCR produit un texte bruité (« YA », « Comm. du 1 % », accents déformés) qui
  pollue la base de connaissances.

## 5. Ce que la refonte doit apporter (feuille de route)

1. **Pipeline de données validé** (Pydantic) : extraction → nettoyage → chunking →
   embedding, avec rejet explicite des données invalides.
2. **OCR de meilleure qualité** : transcription par modèle de vision, comparée
   objectivement à l'EasyOCR du prototype.
3. **Séparation des canaux** : le texte (Reddit) reste en recherche vectorielle ; le
   chiffré (Excel) part dans une **base SQL** interrogée par un Tool dédié.
4. **Observabilité** : Logfire trace chaque étape (récupération, appel outil, génération).
5. **Évaluation RAGAS** : mesures avant/après sur un jeu de questions métier catégorisé.

---

*Cet audit est la « photo avant » ; le rapport final (`reports/rapport_evaluation_rag.md`)
présente la « photo après » et le comparatif chiffré.*

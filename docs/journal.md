# Journal de travail — Projet SportSee « Évaluez les performances d'un LLM »

> Ce journal trace **chronologiquement** les décisions techniques, les constats et les
> obstacles rencontrés. Il est volontairement écrit en langage simple pour rester
> accessible à un lecteur novice en data science.

## Légende du vocabulaire (pour les novices)

| Terme | Signification simple |
|---|---|
| **RAG** | *Retrieval-Augmented Generation* : avant de répondre, le modèle va « chercher » des extraits de documents pertinents, puis rédige sa réponse en s'appuyant dessus. |
| **Chunk** | Morceau de texte (un document est découpé en morceaux pour être indexé). |
| **Embedding** | Traduction d'un texte en vecteur de nombres : deux textes proches en sens ont des vecteurs proches. |
| **FAISS** | Bibliothèque de recherche de vecteurs : elle retrouve très vite les chunks les plus proches de la question. |
| **RAGAS** | Boîte à outils d'évaluation : elle note objectivement les réponses d'un RAG (pertinence, fidélité au contexte, etc.). |
| **Pydantic** | Bibliothèque de validation : elle vérifie que les données ont le bon format (types, champs obligatoires) à chaque étape. |
| **Logfire** | Outil d'observabilité de Pydantic : il enregistre pas à pas ce que fait la chaîne RAG (comme une « boîte noire » d'avion). |
| **Hallucination** | Quand le LLM invente un fait qui n'est dans aucun document source. |

---

## 2026-09-09 — Jour 1 : cadrage, audit et socle technique

### 1. Lecture de la mission (consignes OpenClassrooms)

Trois étapes obligatoires + une section facultative :

1. **Évaluation structurée du prototype** : script `evaluate_ragas.py` (RAGAS), pipeline de
   préparation validé par Pydantic / Pydantic AI, traçage Logfire, jeu de questions métier
   catégorisées (simples / complexes / bruitées) et tableau comparatif.
2. **Intégration Excel + Tool SQL** : schéma relationnel SQLite (`players`, `matches`,
   `stats`, `reports`), pipeline d'ingestion `load_excel_to_db.py` validé Pydantic, Tool
   LangChain `sql_tool.py` avec few-shots, agent mis à jour.
3. **Seconde évaluation + comparatif** : ré-exécution RAGAS, extension aux scénarios
   mixtes texte+chiffres, analyse critique des biais et limites, rapport avec tableau et
   graphiques.
4. **(Facultatif)** : `plot_tool.py` — génération dynamique de graphiques matplotlib
   pilotée par le LLM.

Livrables : un **repo Git** avec README méthodologique, scripts de préparation, scripts
de mise en place du RAG, scripts d'évaluation, et le **Rapport de mise en place et
d'évaluation du système RAG**.

### 2. Inventaire des données fournies

| Fichier | Contenu constaté | Particularité |
|---|---|---|
| `Reddit 1.pdf` (15 p.) | Fil r/nba « équipes des playoffs qui impressionnent » | **Aucune couche texte** (impression écran → image) |
| `Reddit 2.pdf` (23 p.) | Fil r/nba « pourquoi le meilleur duel est un snoozefest » | idem |
| `Reddit 3.pdf` (36 p.) | Fil r/nba « Reggie Miller, 1re option la plus efficace » | idem |
| `Reddit 4.pdf` (10 p.) | Fil r/nba « avantage du terrain en Finals » | idem |
| `regular NBA.xlsx` | 570 joueurs × 45 stats de la saison régulière NBA 2024-25 + feuilles `Equipe` (30 franchises), `Analyse` (agrégats), `Dictionnaire des données` | La colonne 12 s'appelle `15:00:00` : c'est **3PM** (tirs à 3 pts marqués) corrompu par Excel (« 3PM » → 3:00 PM → 15:00:00). Preuve : SGA 160/433 ≈ 37 % de réussite. |

### 3. Audit du prototype fourni (détails dans `docs/00_audit_prototype.md`)

Constats majeurs :

- La clé `MISTRAL_API_KEY` du `.env` fourni est **vide** → le prototype ne peut pas
  tourner en l'état.
- Les embeddings `mistral-embed` sont donc inutilisables : l'index FAISS fourni est
  illisible sans clé (il faut le reconstruire).
- L'Excel est indexé comme **gros texte brut** (`df.to_string()`) : les chiffres y sont
  noyés → c'est très probablement la cause des mauvaises réponses aux questions chiffrées
  signalées par Sarah.
- Dépendances non figées proprement (`easyocr` sans version), code sans validation de
  données, aucune traçabilité, aucun test, aucune évaluation.

### 4. Socle technique validé expérimentalement (tests/smoke_test.py)

| Brique | Choix retenu | Pourquoi |
|---|---|---|
| LLM | `k3-agent` via passerelle compatible OpenAI (`LLM_BASE_URL`) | Seule clé API fonctionnelle disponible. **Contrainte découverte : la passerelle n'accepte que `temperature=1`** ; le modèle « raisonne » (champ `reasoning_content`) et peut rendre un `content` vide → wrapper de secours prévu. |
| Embeddings | `fastembed` / `paraphrase-multilingual-MiniLM-L12-v2` (384 dim, local, ONNX) | Pas d'API d'embeddings disponible ; modèle local multilingue (questions FR / docs EN), léger (0,22 Go), reproductible hors-ligne. |
| Évaluation | RAGAS 0.4.3 | `LangchainLLMWrapper(llm, bypass_temperature=True)` obligatoire, sinon RAGAS force `temperature=0.01` → erreur 400. Smoke test : faithfulness = 1.0 ✔ |
| Compatibilité | `langchain==0.3.27` + `langchain-community==0.3.31` | RAGAS 0.4.3 importe `langchain_community.chat_models.vertexai`, supprimé dans langchain-community 0.4.x. Écosystème figé dans `requirements.txt`. |
| OCR | **Vision-LLM** (page PDF → PNG 150 DPI → transcription par le modèle multimodal) | Les PDF n'ont pas de couche texte (vérifié pypdf/pdfplumber). PoC `tests/vision_ocr_poc.py` : transcription propre, structure conservée, largement supérieure à EasyOCR (comparaison chiffrée en Étape 1). |

### 5. Décision d'architecture pour un comparatif honnête

Pour mesurer l'apport de chaque brique, on évalue **deux configurations** :

- **Baseline « avant »** : contenu *identique* au prototype (ses chunks EasyOCR + Excel en
  texte brut, réutilisés depuis `data/processed/prototype_easyocr_chunks.pkl`), même
  prompt et même top-k=5. Seule l'infrastructure change (embeddings locaux + LLM de la
  passerelle), faute de clé Mistral. C'est une reconstruction fidèle, documentée.
- **Version enrichie « après »** : RAG sur corpus nettoyé (OCR vision) **+ Tool SQL** sur
  la base SQLite **+ validation Pydantic** + traçage Logfire.

### 6. Journal des obstacles rencontrés

1. `MISTRAL_API_KEY` vide → pivot vers la passerelle OpenAI-compatible disponible.
2. Passerelle : `temperature` ≠ 1 refusée (400) → `bypass_temperature=True` côté RAGAS,
   `temperature=1` partout ailleurs.
3. Réponses parfois vides (tout part dans `reasoning_content`) → fallback prévu dans le
   client LLM.
4. Conflit de versions langchain 1.x / ragas 0.4.3 → épinglage de la ligne 0.3.x.

---

*(Le journal est complété à chaque étape — voir les entrées datées suivantes.)*

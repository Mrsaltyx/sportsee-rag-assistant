# 🏀 SportSee — Assistant RAG NBA : évaluation et enrichissement

> **Pour qui découvre ce projet** : un club de basket pose des questions à un assistant
> IA, par exemple « Quel joueur a le meilleur pourcentage à 3 points cette saison ? ».
> Le prototype existant répondait mal aux questions chiffrées. Ce projet **mesure**
> objectivement les performances du prototype (framework RAGAS), **corrige** le problème
> (les chiffres partent dans une vraie base de données interrogée en SQL, le texte reste
> en recherche documentaire) et **re-mesure** pour prouver le progrès.

**Résultat en une image** (22 questions métier, scores RAGAS de 0 à 1) :

| | Fidélité | Pertinence | Précision ctx | Rappel ctx |
|---|---|---|---|---|
| Prototype (avant) | 0,57 | 0,41 | 0,32 | 0,19 |
| Agent enrichi (après) | **0,77** | **0,63** | **0,48** | **0,39** |

Le rapport complet : [`reports/rapport_evaluation_rag.md`](reports/rapport_evaluation_rag.md).

---

## 1. Glossaire minute (pour les novices)

- **RAG** : le LLM « lit » d'abord des extraits de documents pertinents, puis répond en
  s'appuyant dessus (au lieu de répondre de mémoire).
- **Embedding / FAISS** : chaque morceau de texte est traduit en coordonnées
  numériques ; FAISS retrouve en un clin d'œil les morceaux les plus proches de la
  question.
- **RAGAS** : un « correcteur automatique » qui note les réponses du RAG sur 4 critères
  (fidélité, pertinence, précision et rappel du contexte).
- **Pydantic** : un contrôleur qualité — il vérifie que chaque donnée a le bon format
  avant de l'utiliser (et dit clairement ce qui cloche sinon).
- **Tool / agent** : l'agent est un aiguilleur ; un *Tool* est un outil qu'il peut
  appeler (ici : interroger la base SQL, chercher dans Reddit, tracer un graphique).
- **Logfire** : la « boîte noire » du système — elle enregistre pas à pas ce qui s'est
  passé à l'intérieur de la chaîne.

## 2. Ce que contient ce dépôt

```
├── README.md                     ← vous êtes ici
├── indexer.py                    # construit les corpus et les index FAISS
├── evaluate_ragas.py             # évaluation RAGAS (baseline / agent)
├── load_excel_to_db.py           # Excel -> base SQLite, validé Pydantic
├── sql_tool.py                   # Tool LangChain : question -> SQL -> résultat
├── plot_tool.py                  # Tool LangChain : données -> graphique (PNG/base64)
├── src/
│   ├── config.py                 # configuration unique (pydantic-settings)
│   ├── llm.py                    # accès LLM robuste (passerelle, retries)
│   ├── schemas.py                # modèles Pydantic (contrats de données)
│   ├── data_pipeline.py          # OCR vision, nettoyage, chunking, métadonnées
│   ├── vector_store.py           # index FAISS + recherche cosinus
│   ├── rag_chain.py              # chaîne RAG tracée Logfire (sortie structurée)
│   └── agent.py                  # agent : routage SQL / RAG / graphique
├── data/
│   ├── inputs/                   # 4 PDF Reddit + Excel NBA (sources)
│   ├── processed/                # corpus JSON, cache OCR, métadonnées
│   ├── vector_db/                # index FAISS (généré)
│   └── nba.db                    # base SQLite (générée)
├── tests/
│   ├── test_dataset.json         # 22 questions métier catégorisées + références
│   ├── smoke_test.py             # validation de l'infrastructure
│   └── compare_ocr.py            # comparatif EasyOCR vs OCR vision
├── docs/
│   ├── journal.md                # journal de bord chronologique du projet
│   ├── 00_audit_prototype.md     # audit du code fourni
│   └── schema_bdd.md             # documentation de la base SQL
├── results/                      # réponses, scores RAGAS (CSV/JSON), comparatif
└── reports/
    ├── rapport_evaluation_rag.md # LE rapport de la mission
    └── figures/                  # graphiques du comparatif + exemples PlotTool
```

## 3. Installation (pas à pas)

Prérequis : Python 3.12+, Git.

```bash
# 1. Créer et activer l'environnement virtuel
python -m venv .venv
# Windows :      .venv\Scripts\activate
# macOS/Linux :  source .venv/bin/activate

# 2. Installer les dépendances (versions figées = mêmes résultats)
pip install -r requirements.txt

# 3. Configurer l'accès au LLM
cp .env.example .env
#   puis éditer .env : LLM_BASE_URL, LLM_API_KEY, CHAT_MODEL
#   (toute API compatible OpenAI convient : Mistral, OpenAI, passerelle interne…)
#   ⚠️ la passerelle utilisée ici n'accepte que temperature=1 — le code le gère.
```

> Sans `LOGFIRE_TOKEN`, Logfire trace en local (console). Avec un token gratuit
> (logfire.pydantic.dev), les mêmes traces deviennent un dashboard web temps réel.

## 4. Utilisation (dans l'ordre)

```bash
# 1. Construire la base SQL (569 joueurs validés Pydantic)
python load_excel_to_db.py

# 2. Préparer le corpus documentaire (OCR vision mis en cache page par page)
#    puis les index vectoriels « main » (propre) et « baseline » (prototype)
python indexer.py --corpus all

# 3. Tester le Tool SQL seul
python sql_tool.py "Quel joueur a le meilleur pourcentage à 3 points (min 200 tentatives) ?"

# 4. Discuter avec l'agent complet (SQL + RAG + graphiques)
python -m src.agent "Compare en barres les rebonds des 3 meilleurs rebondeurs."

# 5. Reproduire l'évaluation (incrémentale : se relance sans rien perdre)
python evaluate_ragas.py --store baseline     # évalue le prototype
python evaluate_ragas.py --store agent        # évalue l'agent enrichi

# 6. Régénérer les figures du comparatif
python make_comparatif.py
```

## 5. Méthodologie en 5 points

1. **Audit** du prototype (code, données, défauts) → `docs/00_audit_prototype.md`.
2. **Baseline mesurée** : reproduction fidèle du prototype évaluée par RAGAS sur 22
   questions métier catégorisées (simples / complexes / bruitées / numériques / mixtes).
3. **Séparation des canaux** : le texte (Reddit, OCR par vision LLM) reste en recherche
   vectorielle ; les chiffres (Excel) partent en SQLite avec validation Pydantic, et un
   Tool SQL les interroge en langage naturel (exemples few-shot).
4. **Observabilité** : Logfire trace chaque appel (récupération, outil, génération).
5. **Re-mesure** : même protocole sur l'agent enrichi → comparatif chiffré, figures et
   analyse critique (`results/comparatif_avant_apres.md`).

## 6. Choix techniques notables (et pourquoi)

| Choix | Pourquoi |
|---|---|
| OCR par **modèle de vision** plutôt qu'EasyOCR | PDF sans couche texte ; transcription plus propre et structurée (mesure : `tests/compare_ocr.py`) |
| Embeddings **locaux** multilingues (fastembed) | Aucune clé d'API d'embeddings ; questions FR sur documents EN ; reproductible hors-ligne |
| **temperature=1** partout | Contrainte de la passerelle LLM utilisée ; RAGAS est contourné proprement (`bypass_temperature`) |
| Évaluation **incrémentale** (caches disque) | Une coupure ne perd rien ; chaque étape se relance gratuitement |
| SQL en **lecture seule** + SELECT seul | Consigne de sécurité de la ressource pédagogique : jamais d'écriture par le LLM |

## 7. Limites connues (honnêteté technique)

- Pas de données match par match : la table `matches` est prête mais vide — les
  questions « sur les 5 derniers matchs » sont explicitement refusées, pas inventées.
- La latence de l'agent (~1 min/question) convient à un analyste, pas au temps réel.
- L'évaluation RAGAS utilise un LLM comme juge : variance possible d'une exécution à
  l'autre (les mesures impossibles — NaN — sont comptées et publiées, jamais cachées).

## 8. Aller plus loin

Le journal de bord (`docs/journal.md`) raconte chronologiquement décisions et
obstacles — y compris les bugs Windows (chemins accentués et FAISS) et les bizarreries
de la passerelle LLM. Bonne lecture, et bon match ! 🏀

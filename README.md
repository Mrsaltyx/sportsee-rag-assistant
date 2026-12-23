# SportSee RAG Assistant — évaluer un LLM avant de l’améliorer

SportSee veut répondre aux questions des analystes NBA sur des débats Reddit et des statistiques de saison. Le prototype mélangeait texte et chiffres dans un même index vectoriel ; ce projet mesure ses échecs avec RAGAS, sépare recherche documentaire et calcul SQL, puis compare les deux configurations sur les mêmes 22 questions.

![Comparaison des moyennes RAGAS](reports/figures/comparatif_global.png)

## Résultats mesurés

Évaluation sur **22 questions de développement**, réparties en 5 catégories : simples (5), complexes (4), bruitées (4), numériques (4) et mixtes (5). Les scores RAGAS vont de 0 à 1 et sont calculés par un LLM-juge. Les moyennes ci-dessous excluent les valeurs non calculables (NaN) et proviennent directement de [`eval_baseline.csv`](results/eval_baseline.csv) et [`eval_agent.csv`](results/eval_agent.csv).

| Métrique RAGAS | Prototype reconstruit | Agent RAG + SQL | Écart |
|---|---:|---:|---:|
| Fidélité (`faithfulness`) | 0,5691 | **0,7720** | +0,2029 |
| Pertinence (`answer_relevancy`) | 0,4083 | **0,6319** | +0,2236 |
| Précision du contexte | 0,3182 | **0,4806** | +0,1624 |
| Rappel du contexte | 0,1932 | **0,3864** | +0,1932 |
| Latence moyenne / question | 29,54 s | 65,99 s | +36,45 s |

Sur les **4 questions numériques**, la fidélité passe de **0,2784 à 0,7908**, la précision du contexte de **0,0500 à 1,0000** et le rappel de **0,0000 à 0,7500**. Exemple vérifié : Zach LaVine, **44,6 %** à 3 points (**237/533**, minimum 200 tentatives), calculé par SQLite plutôt que récité par le LLM.

La fidélité compte 21 scores valides côté baseline et 18 côté agent, soit respectivement **1/88** et **4/88** mesures NaN. Sur les **17 paires de fidélité complètes**, les moyennes sont 0,5685 et 0,7635, avec un gain apparié de **+0,1950**. Ces résultats sont descriptifs : ils ne constituent pas une mesure de généralisation.

Le [rapport consolidé PDF](docs/rapport_evaluation_rag.pdf) détaille le protocole, les effectifs valides et les biais. Les réponses, scores et graphiques figés sont inclus dans `results/` et `reports/`.

## Ce que l’évaluation a appris

- **Un embedding ne fait pas d’arithmétique.** Le passage des statistiques Excel vers un outil SQL en lecture seule supprime la principale source d’erreur sur les chiffres.
- **Les métriques de contexte sont moins adaptées à un agent.** Un tableau SQL n’est pas un document classé comme un chunk FAISS ; fidélité et exactitude métier doivent donc être lues ensemble.
- **Pertinence ne signifie pas abstention.** Sur `bruite_03`, l’agent invente une recette de pancakes sans appeler d’outil tout en obtenant une pertinence de 0,8413. Un test fonctionnel d’abstention est indispensable.
- **Le protocole reste perfectible.** Deux questions numériques recouvrent exactement ou presque des few-shots SQL, la baseline change d’infrastructure et plusieurs composants évoluent simultanément. Un held-out indépendant et des ablations sont les prochaines validations nécessaires.

## Architecture

```mermaid
flowchart LR
    Q[Question en français] --> A[Agent LangChain<br/>routage et synthèse]
    A -->|chiffres| SQL[Tool NL vers SQL<br/>SELECT seul + LIMIT]
    A -->|opinions et débats| RAG[Chaîne RAG<br/>top-k = 5]
    A -->|visualisation| PLOT[PlotTool<br/>PNG + Base64]
    SQL --> DB[(SQLite<br/>569 joueurs, 30 équipes)]
    RAG --> FAISS[(FAISS<br/>89 chunks Reddit)]
    PDF[4 PDF Reddit<br/>84 pages image] --> OCR[OCR par vision<br/>cache page par page]
    OCR --> CHUNK[Nettoyage + chunking<br/>validation Pydantic]
    CHUNK --> FAISS
    XLSX[Excel NBA] --> VALID[Validation Pydantic]
    VALID --> DB
    SQL --> REP[Réponse française sourcée]
    RAG --> REP
    PLOT --> REP
    A -. traces .-> LOG[Logfire local ou cloud]
```

### Organisation du code

```text
sportsee-rag-assistant/
├── src/
│   ├── config.py             # configuration typée et chemins
│   ├── llm.py                # client OpenAI-compatible, retries
│   ├── vector_store.py       # retrieval FAISS et embeddings locaux
│   ├── rag_chain.py          # chaîne RAG et traçage Logfire
│   ├── data_pipeline.py      # OCR, nettoyage, chunks et métadonnées
│   ├── schemas.py            # contrats Pydantic
│   └── agent.py              # interface CLI et routage des outils
├── indexer.py                # construction des corpus et index
├── load_excel_to_db.py       # ingestion Excel vers SQLite
├── sql_tool.py               # génération et exécution SQL sécurisée
├── evaluate_ragas.py         # évaluation LLM-juge et agrégations
├── make_comparatif.py        # régénération hors ligne des tableaux/figures
├── tests/                    # tests offline + scripts manuels LLM/OCR
├── results/                  # réponses et scores figés des 22 questions
├── reports/                  # rapport Markdown et figures
└── docs/                     # audit, schéma SQL et rapport PDF consolidé
```

### Justification de la stack

| Choix | Raison |
|---|---|
| Python + LangChain | Écosystème adapté au prototypage RAG, aux outils agentiques et à RAGAS. |
| FAISS + fastembed | Retrieval local, embeddings multilingues FR/EN, aucune API d’embeddings. |
| SQLite + Pydantic | Calculs exacts et requêtes vérifiables ; validation des 569 lignes avant ingestion. |
| RAGAS avec LLM-juge | Comparaison structurée de fidélité, pertinence, précision et rappel, complétée par une critique du protocole. |
| Logfire | Traçage des étapes de retrieval, des outils et de la génération, en local par défaut. |
| OCR par modèle de vision | Les 84 pages sont des images sans couche texte ; la structure des discussions est mieux conservée qu’avec EasyOCR. |

## Démarrage rapide

Prérequis : **Python 3.12+**, Git et une API compatible OpenAI pour l’OCR et l’agent.

```bash
python -m venv .venv
# Windows Git Bash
source .venv/Scripts/activate
# macOS/Linux : source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Renseigner LLM_BASE_URL, LLM_API_KEY et CHAT_MODEL dans .env.
```

Les sources volumineuses ne sont pas versionnées. Placer les quatre fichiers `Reddit 1.pdf` à `Reddit 4.pdf` et `regular NBA.xlsx` dans `data/inputs/`, puis exécuter :

```bash
# OCR + nettoyage + index FAISS principal
python indexer.py --corpus main

# Métadonnées des fils Reddit, requises par l’ingestion SQL
python -m src.data_pipeline --corpus meta

# Base SQLite validée
python load_excel_to_db.py

# Interface en ligne de commande
python -m src.agent "Quel joueur a le meilleur pourcentage à 3 points (min 200 tentatives) ?"
python -m src.agent "Compare en barres les rebonds des 3 meilleurs rebondeurs."
```

Le `.env` est ignoré par Git. Sans `LOGFIRE_TOKEN`, les traces restent locales. La passerelle utilisée pendant la mission impose `temperature=1`, ce que le client centralise dans `src/llm.py`.

## Tests et CI

La suite offline ne fait **aucun appel réseau** et ne requiert ni PDF, ni Excel, ni clé API. Elle contrôle le jeu de test, les agrégations RAGAS des CSV figés, les contrats Pydantic et les garde-fous SQL.

```bash
pip install -r requirements-ci.txt
pytest -q
ruff check . --select F
```

Le workflow [GitHub Actions](.github/workflows/ci.yml) exécute ces deux commandes sous Python 3.12. Les scripts `smoke_test.py`, `vision_ocr_poc.py` et `test_agent_3_questions.py` restent des validations manuelles avec LLM. Pour ce dernier :

```bash
RUN_LLM_TESTS=1 python tests/test_agent_3_questions.py
```

## Rejouer ou consulter l’évaluation

Les résultats figés permettent de régénérer les tableaux et figures sans appel LLM :

```bash
python make_comparatif.py
```

Une nouvelle évaluation consomme des appels LLM et peut produire des scores différents (`temperature=1`) :

```bash
python evaluate_ragas.py --store baseline
python evaluate_ragas.py --store agent
```

La régénération incrémentale réutilise `results/reponses_<tag>.json` et les lignes déjà présentes dans les CSV. L’option `--limit N` permet un essai réduit.

Le corpus baseline dépend de `data/processed/prototype_easyocr_chunks.pkl`, artefact du prototype initial non versionné. Pour rejouer la baseline, restaurer ce fichier depuis l’archive de mission puis lancer `python indexer.py --corpus baseline`. Le corpus principal et la base SQLite se régénèrent depuis les sources avec les commandes du démarrage rapide. Les résumés JSON peuvent être régénérés avec `--reuse-reponses` ; le fichier `eval_agent_summary.json` actuellement présent correspond à une relance partielle de 3 questions, tandis que les deux CSV complets font foi pour les 22 questions.

## Limites connues

- **Jeu de développement de 22 questions**, sans held-out indépendant ; `numerique_04` reprend un few-shot SQL et `numerique_01` en reprend presque le patron.
- **Pas d’effet causal isolé** : OCR, nettoyage, prompt, SQL et routage changent ensemble ; la baseline utilise aussi une autre infrastructure faute de clé Mistral.
- **Une seule passe stochastique**, avec le même type de LLM pour générer et juger, sans dispersion inter-run ni annotation humaine en aveugle.
- **Abstention non garantie**, comme le montre le cas « pancakes » ; une requête SQL exécutable peut aussi être sémantiquement fausse (seuil, filtre ou agrégat).
- **Contextes RAGAS imparfaits pour un agent** : les tableaux SQL sont traités comme des contextes et, pour la réponse sans outil, des chunks ont été récupérés après coup.
- **Données limitées aux agrégats de saison** : la table `matches` est vide ; aucune réponse sur les derniers matchs ou domicile/extérieur n’est calculable.
- **Coût et latence** : 65,99 s en moyenne par question pour l’agent ; coût en tokens et euros non mesuré.
- **OCR évalué par proxy** : réduction du bruit d’interface mesurée, mais aucun CER/WER sur vérité terrain annotée.

Pistes prioritaires : held-out indépendant, répétitions avec juge indépendant, exactitude SQL et abstention déterministes, garde-fou hors sujet, réécriture des questions bruitées et mesure des coûts.

## English summary

SportSee RAG Assistant is an OpenClassrooms project focused on **measuring LLM/RAG performance before improving it**. A 22-question development set compares a reconstructed vector-only prototype with an agent combining FAISS retrieval, read-only SQL tools and Pydantic validation. On the frozen RAGAS outputs, faithfulness improves from **0.5691 to 0.7720** and answer relevancy from **0.4083 to 0.6319**; numerical context precision rises from **0.0500 to 1.0000**. The repository includes the evaluation code, per-question CSVs, an offline test suite and a critical discussion of missing values, LLM-judge variance, few-shot leakage, failed abstention and the lack of an independent held-out set.

---

Projet OpenClassrooms P10 « Évaluez les performances d’un LLM » — **Thomas Thouvenin**, Data Analyst @ Amundi, Data Science & Ingénierie IA.

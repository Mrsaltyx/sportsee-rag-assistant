# Rapport de mise en place et d'évaluation du système RAG — SportSee

> **Version de mission du 9 septembre 2026.** Pour les résultats consolidés et les limites du protocole, consulter en priorité le [rapport PDF du 28 octobre 2026](../docs/rapport_evaluation_rag.pdf). En cas de différence, cette version consolidée fait foi.

**Projet** : Assistant intelligent d'analyse de performance (NBA) — mission « Évaluez les performances d'un LLM »
**Auteur** : Data Scientist, équipe R&D SportSee
**Date** : 9 septembre 2026
**Repo** : tout le travail est versionné dans ce dépôt Git (voir l'historique des commits).

---

## Résumé exécutif

Le prototype d'assistant RAG fourni ne répondait pas correctement aux questions
chiffrées des coachs. Ce rapport documente la mise en place d'une évaluation
**objective et reproductible** du prototype (framework RAGAS, 22 questions métier
catégorisées), le diagnostic chiffré des faiblesses, l'enrichissement du système
(base SQL + Tool LangChain + validation Pydantic + traçage Logfire) et la mesure
de l'impact.

**Résultat principal** (moyennes RAGAS, 0 = mauvais, 1 = parfait) :

| Métrique | Avant (prototype) | Après (agent enrichi) | Variation |
|---|---|---|---|
| Fidélité (pas d'invention) | 0,57 | **0,77** | +0,20 |
| Pertinence de la réponse | 0,41 | **0,63** | +0,22 |
| Précision du contexte | 0,32 | **0,48** | +0,16 |
| Rappel du contexte | 0,19 | **0,39** | +0,20 |
| *dont questions numériques — fidélité* | 0,28 | **0,79** | +0,51 |
| *dont questions numériques — précision ctx* | 0,05 | **1,00** | +0,95 |

Le point de douleur initial (« meilleur % à 3 points ? ») est résolu : la réponse est
désormais **exacte, vérifiable et sourcée** (Zach LaVine, 44,6 %, 237/533 — calculé par
SQL, pas lu de mémoire par le LLM).

---

## 1. Contexte et mission

SportSee valorise les archives des clubs de basket. L'assistant doit répondre à des
questions comme « Quel joueur a le meilleur pourcentage de réussite à 3 points ? » ou
« Compare les statistiques de rebonds ». Le prototype existant (RAG + Mistral + FAISS,
application Streamlit) donnait de mauvaises réponses sur ce type de questions.

Données fournies :
- **4 fils Reddit r/nba imprimés en PDF** (84 pages, images sans couche texte) :
  débats de fans sur les playoffs 2025 ;
- **`regular NBA.xlsx`** : statistiques de la saison régulière 2024-25
  (569 joueurs × 45 statistiques), table des 30 équipes, dictionnaire des données.

## 2. Méthodologie d'évaluation

### 2.1 Pourquoi RAGAS ?

Tester « à la main » deux ou trois questions ne prouve rien. **RAGAS** (*RAG
Assessment*) attribue à chaque réponse des notes objectives entre 0 et 1, calculées
par un LLM-juge à partir de règles strictes :

- **Fidélité (faithfulness)** — chaque fait de la réponse est-il présent dans les
  extraits récupérés ? Détecte les **hallucinations**.
- **Pertinence (answer relevancy)** — la réponse adresse-t-elle vraiment la question ?
- **Précision du contexte (context precision)** — le moteur de recherche place-t-il les
  bons extraits en tête ?
- **Rappel du contexte (context recall)** — les extraits couvrent-ils la réponse de
  référence attendue ?

### 2.2 Jeu de test métier catégorisé

22 questions rédigées comme de vraies demandes de coachs/analystes, chacune avec une
**réponse de référence vérifiée** (les références numériques sont *calculées* depuis
l'Excel, pas écrites de mémoire) :

| Catégorie | Nb | Exemple | Ce qu'elle teste |
|---|---|---|---|
| `simple` | 5 | « Quelles équipes ont impressionné les fans ? » | Récupération factuelle |
| `complexe` | 4 | « Quels arguments pour/contre la thèse sur Reggie Miller ? » | Synthèse multi-documents |
| `bruite` | 4 | « kelles equipe on ete impressionante ? », question hors sujet | Robustesse, honnêteté |
| `numerique` | 4 | « Meilleur 3P% (min 200 tentatives) ? » | Exactitude chiffrée |
| `mixte` | 5 | « Débat sur l'efficacité + meilleur 3P% actuel ? » | Combinaison texte + chiffres |

### 2.3 Protocole de comparatif honnête

Même jeu de questions, mêmes métriques, même LLM (en génération et en jugement) pour
les deux configurations. La baseline **reproduit fidèlement le prototype** : mêmes
chunks (EasyOCR + Excel en texte brut, récupérés du pickle du prototype), même prompt,
même top-k=5. Seule l'infrastructure change (la clé Mistral fournie était vide :
embeddings locaux multilingues + passerelle LLM compatible OpenAI) — cf. §7, limites.

## 3. Architecture du système

```
                          ┌─────────────────────────────┐
 Question (FR) ────────▶  │  AGENT LangChain (routage)  │
                          └──────┬───────────┬──────────┘
              question chiffrée  │           │ question qualitative / débat
                                 ▼           ▼
                    ┌─────────────────┐   ┌──────────────────────────┐
                    │ Tool SQL        │   │ RAG documentaire          │
                    │ NL → SQL →      │   │ recherche FAISS (cosinus) │
                    │ exécution sur   │   │ sur 89 chunks validés     │
                    │ nba.db (SQLite) │   │ + synthèse anti-halluc.   │
                    └─────────────────┘   └──────────────────────────┘
                                 │           │
                                 ▼           ▼
                    Réponse synthétisée en français, chiffres exacts + sources
                    (+ graphique à la volée via le PlotTool si demandé)

 Traçabilité : chaque étape est instrumentée par Logfire (spans hiérarchiques).
 Validation  : Pydantic valide chaque donnée à chaque frontière (ingestion Excel,
               chunks, requêtes SQL générées, sorties d'agents, demandes de graphiques).
```

### Préparation des données (deux canaux séparés — la décision structurante)

| Canal | Contenu | Traitement |
|---|---|---|
| **Vectoriel** (textes) | 4 fils Reddit | OCR par modèle de vision (84/84 pages) → nettoyage conservateur du bruit d'interface → chunking 1 500 car./150 → embeddings locaux multilingues → FAISS |
| **SQL** (chiffres) | Excel NBA | lecture → **validation Pydantic ligne à ligne** (569/569 acceptées) → base SQLite `players`/`teams`/`stats`/`reports`/`matches` |

Le prototype mélangeait tout dans le vectoriel : l'Excel converti en texte brut
(`DataFrame.to_string()`) produisait des chunks illisibles où les chiffres étaient
noyés — **cause racine** des mauvaises réponses chiffrées.

## 4. Étape 1 — Évaluation du prototype (baseline)

**Scores RAGAS de la baseline** (détail : `results/eval_baseline.csv`) :

| Catégorie | Fidélité | Pertinence | Précision ctx | Rappel ctx |
|---|---|---|---|---|
| simple | 0,77 | 0,78 | 0,50 | 0,45 |
| complexe | 0,75 | 0,43 | 0,40 | 0,00 |
| bruitée | 0,48 | 0,32 | 0,68 | 0,50 |
| **numérique** | **0,28** | 0,39 | **0,05** | **0,00** |
| mixte (1 question à ce stade) | 0,24 | 0,00 | 0,00 | 0,00 |

*(Évaluation de l'Étape 1 : 18 questions — la catégorie `mixte` a été étendue à
5 questions à l'Étape 3 ; voir le comparatif pour les valeurs consolidées.)*

**Diagnostic** : correct sur le texte simple, mais s'effondre sur le chiffré
(les bons passages de l'Excel ne sont jamais récupérés : précision 0,05) et sur la
synthèse complexe (rappel 0,00). L'audit complet du code du prototype est dans
`docs/00_audit_prototype.md`.

## 5. Étape 2 — Intégration Excel et Tool SQL

- **Base SQLite** `data/nba.db` : schéma relationnel normalisé (clés primaires /
  étrangères, vue d'agrégats par équipe). La table `matches` est **créée mais vide** :
  les fichiers fournis ne contiennent que des agrégats de saison — limite assumée et
  documentée (`docs/schema_bdd.md`).
- **`load_excel_to_db.py`** : ingestion validée Pydantic (569 joueurs, 30 équipes,
  4 rapports ; 0 rejet). Correction documentée de la colonne corrompue par Excel
  (« 3PM » affichée « 15:00:00 »).
- **`sql_tool.py`** : génération NL→SQL par le LLM guidée par **6-8 exemples
  few-shot**, validation Pydantic de la requête générée, garde-fous de sécurité
  (SELECT seul, connexion **lecture seule**, LIMIT automatique), autocorrection en cas
  d'erreur SQL, résultat formaté en tableau Markdown.
- **`src/agent.py`** : agent LangChain qui choisit l'outil adapté (preuve :
  `reports/figures/outils_utilises.png` — SQL sur le chiffré, RAG sur le texte,
  les deux sur le mixte, aucun outil sur la question hors sujet).

## 6. Étape 3 — Seconde évaluation et comparatif

Tableau complet, figures et analyse critique détaillée des biais et limites :
**`results/comparatif_avant_apres.md`**. En résumé :

- **Gains massifs** : numérique (fidélité +0,51, précision 1,00), mixte
  (fidélité +0,34), complexe (+0,18).
- **Nuances documentées** : légère baisse de pertinence sur les questions simples
  (réponses plus prudentes/structurées), métriques de contexte moins adaptées aux
  systèmes agentiques, latence accrue (66 s vs 29 s), questions mal orthographiées
  encore perfectibles.

## 7. Section facultative — PlotTool et OCR

- **`plot_tool.py`** : Tool LangChain de visualisation à la volée (barres / courbe /
  camembert), demande validée Pydantic, sortie PNG + Base64 (incrustable en
  HTML/Markdown), intégré à l'agent avec exemple few-shot. Démonstration :
  `reports/figures/plots/plot_barres_bb7ab3758f.png` — produit par l'agent à la
  demande « Trace en barres le total de points des 3 meilleurs scoreurs ».
- **OCR** : la consigne évoquait le remplacement d'EasyOCR par Nanonets OCR. Analyse
  documentée au §4 du comparatif : remplacement effectué par un modèle de vision
  (même famille d'approche que Nanonets, sans dépendances lourdes), avec mesure
  comparative du bruit résiduel (`tests/compare_ocr.py`).

## 8. Reproductibilité et limites

**Reproduire** : voir le README (installation, commandes pas à pas). Tous les
artefacts intermédiaires sont en cache disque (OCR, réponses, scores) : chaque étape
se relance sans rien recalculer.

**Limites principales** (détaillées dans le comparatif) :
1. pas de données match par match (questions « 5 derniers matchs » / « domicile vs
   extérieur » impossibles — le système le dit honnêtement) ;
2. le mapping NL→SQL laisse au LLM le choix des seuils (ex. « min 100 vs 200
   tentatives ») ;
3. RAGAS juge par LLM : variance d'une exécution à l'autre (temperature=1 imposée
   par la passerelle), 4 mesures NaN/88 sur l'agent, comptées et publiées ;
4. baseline reconstruite sur une infrastructure différente de Mistral (clé absente) :
   le comparatif porte sur le **contenu et le comportement**, pas sur le modèle ;
5. latence de l'agent (~1 min/question) incompatible avec du temps réel.

**Perspectives** : réécriture de requête avant recherche (questions bruitées),
données play-by-play pour alimenter `matches`, cache de réponses, seuil de confiance
avec escalade humaine, dashboard Logfire cloud pour la production.

---

## Annexes

| Document | Contenu |
|---|---|
| `docs/00_audit_prototype.md` | Audit technique du code fourni |
| `docs/schema_bdd.md` | Schéma de la base + dictionnaire + requêtes types |
| `docs/journal.md` | Journal de bord chronologique (décisions, obstacles) |
| `results/eval_baseline.csv` / `eval_agent.csv` | Scores RAGAS question par question |
| `results/eval_*_summary.json` | Moyennes globales et par catégorie |
| `results/comparatif_avant_apres.md` | Analyse comparative complète |
| `reports/figures/` | Graphiques du comparatif + exemples du PlotTool |
| `tests/test_dataset.json` | Jeu de 22 questions catégorisées avec références |

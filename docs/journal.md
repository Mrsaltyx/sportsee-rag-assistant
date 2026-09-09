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

---

## 2026-09-09 — Étape 1 (fin) : pipeline, chaîne RAG, évaluation baseline

### Pipeline de données (commit `eb773d9`)

- **OCR vision : 84/84 pages transcrites, 0 échec** (cache disque page par page —
  reprise gratuite après chaque interruption). Chaque page ≈ 20-30 s.
- Corpus principal nettoyé (suppression conservative du bruit d'interface Reddit) :
  **89 chunks validés Pydantic** ; baseline reconstruite telle quelle : **302 chunks**
  (EasyOCR + Excel texte brut).
- Index FAISS `main` et `baseline` construits (embeddings locaux, cosinus).
- **Bug Windows débusqué** : `faiss.write_index`/`read_index` échouent sur les chemins
  non-ASCII (le dossier contient « Évaluez ») → passage par sérialisation mémoire
  (`faiss.serialize_index`) + écriture Python. Correctif documenté dans
  `src/vector_store.py`.
- Métadonnées des 4 fils extraites par **agent Pydantic AI** (`ReportMetadata` validé).
  Obstacle : le mode de sortie « appel d'outil » produit parfois une sortie vide valide
  → stratégie de secours `PromptedOutput` (JSON par prompt) intégrée au pipeline et
  immédiatement utile (Reddit 3 et 4).

### Chaîne RAG (commit `d7357e3`)

- `src/rag_chain.py` : réponse structurée `ReponseRAG` (texte, points clés, sources,
  confiance) via Pydantic AI, avec 3 niveaux de repli (jamais de crash).
- **Logfire** : spans hiérarchiques `rag.requete > rag.recuperation > rag.generation`
  visibles en console (mode local ; cloud si `LOGFIRE_TOKEN` fourni).
- Test réel : la baseline hallucine sur les questions chiffrées (confirme le constat
  de Sarah) ; la version `main` répond de façon sourcée et honnête sur le texte.

### Évaluation baseline RAGAS (commit `80fa780`)

Jeu de test : **18 questions** catégorisées (5 simples, 4 complexes, 4 bruitées,
4 numériques, 1 mixte) avec références vérifiées (les références numériques sont
calculées depuis l'Excel, pas écrites de mémoire).

**Scores baseline (moyennes, 0 = pire, 1 = parfait) :**

| Catégorie | Fidélité | Pertinence | Précision ctx | Rappel ctx |
|---|---|---|---|---|
| simple | 0,771 | 0,778 | 0,497 | 0,450 |
| complexe | 0,747 | 0,431 | 0,404 | 0,000 |
| bruitée | 0,476 | 0,319 | 0,675 | 0,500 |
| **numérique** | **0,278** | 0,387 | **0,050** | **0,000** |
| mixte | 0,238 | 0,000 | 0,000 | 0,000 |
| **GLOBAL** | **0,561** | **0,469** | **0,389** | **0,236** |

**Lecture data scientist** : le prototype est correct sur les questions textuelles
simples, mais s'effondre dès que la réponse exige des chiffres (précision du contexte
0,05 : les bons passages de l'Excel noyé en texte brut ne sont quasiment jamais
récupérés) ou une synthèse multi-documents (rappel 0,0 sur les questions complexes).
C'est exactement le diagnostic annoncé par Sarah — désormais **quantifié**.

Obstacles : évaluation longue (le modèle « raisonne » ~25-37 s/question) → script
conçu incrémental (cache des réponses + CSV ligne par ligne) ; ajustements RAGAS :
`bypass_temperature=True`, timeout 240 s, adaptateur d'embeddings pour la télémétrie,
`max_tokens=8000` (les prompts faithfulness sont longs).

---

## 2026-09-09 — Étape 2 : base SQL + Tool LangChain + agent (commit `b9828ba`)

- **Schéma SQLite** `data/nba.db` : `teams` (30), `players` (569), `stats` (569 lignes,
  40 colonnes), `reports` (4 fils Reddit structurés par Pydantic AI), `matches`
  (créée, vide — aucune donnée match par match fournie : limite assumée), vue
  `v_team_season`. Documentation : `docs/schema_bdd.md`.
- **Ingestion validée Pydantic** : 569/569 lignes acceptées. Ajustement documenté :
  tolérance rebonds élargie à ±10 (les rebonds d'équipe non attribués créent des écarts
  réels jusqu'à 8 dans la source — ±1 aurait rejeté 22 % de données légitimes).
- **Correction de la colonne corrompue** « 15:00:00 » → `three_pm` (Excel avait
  interprété « 3PM » comme une heure).
- **Tool SQL** (`sql_tool.py`) : NL→SQL few-shot (6-8 exemples), requête validée
  Pydantic, exécution en connexion **lecture seule**, SELECT seul, LIMIT auto,
  autocorrection ×1 sur erreur SQL. Contrôles exacts : LaVine 44,6 %, SGA 2485,
  DET 10 292.
- **Agent** (`src/agent.py`) : routage prouvé — SQL sur le chiffré, RAG sur le texte,
  les deux sur le mixte ; repli heuristique par mots-clés si l'agent échoue.

## 2026-09-09 — Étape 3 : seconde évaluation + comparatif (commit `34edd3a`)

- Jeu de test étendu à **22 questions** (4 mixtes ajoutées pour la robustesse
  texte+chiffres).
- Évaluation agent complète (22/22, 4 NaN/88 mesures, comptés et publiés).
- **Résultat** : fidélité 0,57 → 0,77 ; numérique : précision du contexte 0,05 → 1,00.
  Détails et analyse critique des biais/limites : `results/comparatif_avant_apres.md`.
- Figures : `reports/figures/comparatif_global.png`, `comparatif_categories.png`,
  `outils_utilises.png` (preuve du routage réel de l'agent).

## 2026-09-09 — Section facultative : PlotTool (commit `d84b2c5`)

- `plot_tool.py` : demande validée Pydantic (`PlotRequest`), matplotlib Agg, sortie
  PNG + Base64. Démo CLI : 3 types (barres/courbe/camembert).
- Intégré à l'agent avec exemple few-shot. **Deux bugs débusqués et corrigés** :
  (1) les accolades des exemples JSON étaient interprétées comme variables de template
  LangChain → échappement `{{ }}` (préfixe agent ET description d'outil) ;
  (2) nom de paramètre du wrapper d'outil aligné sur la signature LangChain.
- Test de bout en bout : « Trace en barres le total de points des 3 meilleurs scoreurs »
  → SQL → graphique PNG + commentaire (`reports/figures/plots/plot_barres_bb7ab3758f.png`).
- Comparaison OCR documentée avec chiffres réels (`tests/compare_ocr.py`) : EasyOCR
  extrait plus de volume brut mais plus de lignes de bruit (12-20 % vs 11-17 %) ;
  l'OCR vision conserve la structure et l'orthographe — avantage confirmé en aval par
  la fidélité des réponses.

## Bilan de la mission

Toutes les consignes sont couvertes : audit, pipeline validé Pydantic/Pydantic AI,
Logfire, RAGAS baseline, SQL + Tool few-shot, agent, seconde évaluation, comparatif
avec figures, analyse critique, PlotTool, rapport et README. Leçon principale de data
scientist : **séparer les canaux texte et chiffres** était la clé — un LLM ne doit pas
« lire » un tableau statistique, il doit l'interroger.

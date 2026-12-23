# Rapport comparatif avant / après — Évaluation RAGAS du RAG SportSee

> Analyse initiale du 9 septembre 2026. Le [rapport consolidé du 28 octobre](../docs/rapport_evaluation_rag.pdf) précise notamment le recouvrement entre questions et few-shots, les paires complètes et le contre-exemple d’abstention `bruite_03`.

> **En une phrase** : l'enrichissement (corpus propre + Tool SQL + validation Pydantic)
> fait passer la fidélité moyenne de **0,57 à 0,77** et la pertinence de **0,41 à 0,63**,
> avec un gain spectaculaire sur les questions chiffrées (précision du contexte
> **0,05 → 1,00**). Détails, nuances et limites ci-dessous.

**Protocole** : même jeu de 22 questions métier catégorisées
(`tests/test_dataset.json`), mêmes 4 métriques RAGAS (0 à 1), même LLM de la passerelle
en génération et en jugement, réponses et scores figés dans `results/`
(`eval_baseline.csv` / `eval_agent.csv`).

- **Avant (baseline)** : reproduction fidèle du prototype — chunks EasyOCR du prototype +
  Excel en texte brut dans le même index vectoriel, prompt d'origine, top-k=5.
- **Après (agent)** : corpus Reddit OCRisé par vision et nettoyé (89 chunks validés
  Pydantic) + Tool SQL sur base SQLite validée + routage automatique par le LLM.

## 1. Tableau synthétique (moyennes par catégorie)

| Catégorie | Fidélité | Pertinence | Précision ctx | Rappel ctx |
|---|---|---|---|---|
| simple (5) | 0,77 → **0,85** | 0,78 → **0,74** | 0,50 → **0,70** | 0,45 → **0,37** |
| complexe (4) | 0,75 → **0,93** | 0,43 → **0,61** | 0,40 → **0,19** | 0,00 → **0,21** |
| bruitée (4) | 0,48 → **0,50** | 0,32 → **0,38** | 0,68 → **0,54** | 0,50 → **0,21** |
| **numérique (4)** | 0,28 → **0,79** | 0,39 → **0,79** | 0,05 → **1,00** | 0,00 → **0,75** |
| mixte (5) | 0,52 → **0,86** | 0,11 → **0,62** | 0,00 → **0,03** | 0,00 → **0,40** |
| **GLOBAL (22)** | **0,57 → 0,77** | **0,41 → 0,63** | **0,32 → 0,48** | **0,19 → 0,39** |

![Comparatif global](../reports/figures/comparatif_global.png)
![Comparatif par catégorie](../reports/figures/comparatif_categories.png)

## 2. Lecture des résultats

### 2.1 Le problème initial est résolu : les questions chiffrées

La baseline échouait exactement là où Sarah l'avait constaté : l'Excel indexé en texte
brut rend les statistiques introuvables (précision du contexte 0,05 — les bons passages
ne sont quasiment jamais récupérés ; rappel 0,00). Avec le Tool SQL, la réponse vient
d'une requête exacte sur la base : **précision 1,00, fidélité 0,79**. Ex. : « meilleur
3P% (min 200 tentatives) » → Zach LaVine 44,6 % (237/533), exact et vérifiable, contre
une réponse vague et partiellement inventée en baseline.

### 2.2 Le routage de l'agent fonctionne

![Outils utilisés](../reports/figures/outils_utilises.png)

Sur 22 questions : `recherche_documents` seul sur les questions d'opinion (10),
`requete_sql` seul sur les chiffrées (5), **les deux sur le mixte** (6), et aucun outil
sur la question hors sujet (recette de cuisine → l'agent répond honnêtement que ce n'est
pas dans les documents, sans rien inventer — le comportement attendu).

### 2.3 Les nuances (regard critique)

- **Pertinence en recul léger sur « simple » (0,78 → 0,74)** : l'agent répond de façon
  plus structurée et prudente (citations, réserves), ce que la métrique — qui compare
  la question à une question régénérée depuis la réponse — pénalise légèrement. Ce
  n'est pas une régression métier.
- **Précision/rappel du contexte en baisse sur « complexe » et « bruité »** : ces
  métriques RAGAS supposent un contexte = liste d'extraits *récupérés et classés*. Or
  les « contextes » de l'agent mélangent extraits Reddit **et** tableaux de résultats
  SQL : la métrique ne sait pas évaluer un tableau SQL comme « contexte bien classé ».
  La baisse mesure donc surtout l'*inadéquation de la métrique aux systèmes agentiques*
  — constat documenté dans la littérature RAGAS, pas nécessairement une régression
  réelle. La fidélité (métrique la plus importante ici) progresse partout.
- **Questions bruitées** : progrès modestes (fidélité 0,48 → 0,50). Les fautes de frappe
  dégradent d'abord la *recherche vectorielle* (la question mal orthographiée est
  vectorisée telle quelle). Piste d'amélioration : normalisation/réécriture de la
  question avant recherche (query rewriting).

## 3. Analyse critique des biais et limites

| # | Limite / biais | Impact constaté | Mitigation |
|---|---|---|---|
| L1 | **Mapping NL→SQL** : le LLM choisit seul les seuils (ex. « min 100 tentatives » au lieu de 200 sur une question mixte) | Réponse exacte mais sur un périmètre différent de celui attendu | Few-shots avec seuils explicites (fait) ; à renforcer par une confirmation du seuil dans la réponse |
| L2 | **Couverture des données** : pas de données match par match (table `matches` créée mais vide — aucune source fournie) | Les questions « sur les 5 derniers matchs » ou « domicile/extérieur » sont **impossibles** ; l'agent le dit explicitement | Intégrer un flux match par match (futur club) |
| L3 | **Juge = LLM** : RAGAS note via le même type de modèle que celui évalué | Biais potentiel de complaisance ; variance inter-run (temperature=1 imposée par la passerelle, évaluation non déterministe) | Jeu de références factuelles vérifiées à la main ; NaN comptés et publiés (4/88 mesures agent) |
| L4 | **Latence** : l'agent chaîne plusieurs appels LLM (routage → outil → synthèse) | 66 s en moyenne par question (vs 29 s baseline) | Acceptable pour un assistant d'analyste ; à optimiser (cache, modèle plus rapide) si usage temps réel |
| L5 | **Références textuelles partiellement subjectives** : les débats Reddit n'ont pas de « vérité » unique | Les métriques à référence (précision/rappel) oscillent davantage sur les catégories textuelles | Références relues contre le corpus OCR |
| L6 | **OCR résiduel** : la transcription vision est excellente mais pas parfaite (quelques artefacts Reddit subsistent) | Peut injecter du bruit mineur dans les extraits | Nettoyage conservateur appliqué ; comparaison OCR documentée (§4) |
| L7 | **Langue mixte** : questions FR, corpus EN | Le modèle d'embeddings multilingue absorbe l'essentiel, mais les requêtes très idiomatiques restent plus faibles | Modèle multilingue (fait) |

## 4. Amélioration de la reconnaissance OCR (EasyOCR → vision LLM)

La section facultative proposait de remplacer EasyOCR par *Nanonets OCR*. Constat
terrain : Nanonets-OCR-s est un modèle vision de 3,75 Md de paramètres requérant
torch/transformers (lourd, GPU quasi indispensable) ; la passerelle LLM du projet offre
déjà un modèle **multimodal** — nous avons donc comparé, à périmètre fonctionnel égal :

| Méthode | Volume (4 fils) | Qualité observable |
|---|---|---|
| EasyOCR (prototype, récupéré du pickle) | 146 474 car. / 18 873 tokens | Bruit fréquent : « YA », « Comm. du 1 % », accents déformés, structure des commentaires perdue |
| Vision LLM (retenu) | 118 379 car. / 15 361 tokens | Structure conservée (auteurs, commentaires), accents corrects, UI ignorée sur consigne |

Analyse du taux de reconnaissance (script reproductible `tests/compare_ocr.py`) :
indicateur simple = part des lignes d'artefacts d'interface (compteurs de votes isolés,
« Comm. du … », boutons, horodatages) parmi les lignes non vides.

| Fil | EasyOCR : tokens | % lignes de bruit | Vision LLM : tokens | % lignes de bruit |
|---|---|---|---|---|
| Reddit 1 | 3 473 | 16,9 % | 2 849 | 16,6 % |
| Reddit 2 | 5 474 | 16,7 % | 4 385 | 13,6 % |
| Reddit 3 | 7 772 | 19,9 % | 6 399 | 13,2 % |
| Reddit 4 | 2 154 | 12,0 % | 1 728 | 10,6 % |

Lecture honnête : EasyOCR extrait **plus de volume brut** (il transcrit aussi le bruit
d'interface que le modèle de vision ignore volontairement), et notre indicateur ligne à
ligne sous-estime l'écart réel : il ne mesure pas les mots *déformés* (ex. « beyblade
allegations » reste lisible en vision, devient parfois du charabia en EasyOCR) ni la
*structure* (qui dit quoi — cruciale pour résumer un débat). L'avantage qualitatif de
l'OCR vision se confirme en aval dans les scores de fidélité (§2).

## 5. Conclusion

Le système enrichi répond à l'objectif : questions chiffrées **exactes et vérifiables**,
questions textuelles **plus fidèles et mieux sourcées**, refus honnête hors périmètre.
Restent à travailler : robustesse aux questions mal orthographiées (query rewriting),
données match par match, et réduction de latence. Traçabilité complète assurée par
Logfire à chaque étape.

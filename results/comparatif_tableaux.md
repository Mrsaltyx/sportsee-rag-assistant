# Comparatif avant / après — évaluation RAGAS

Questions communes évaluées : **22** (les 4 questions mixtes ajoutées à l'Étape 3 font l'objet d'une section séparée).
Métriques de 0 (mauvais) à 1 (parfait).

| Catégorie | Fidélité avant → après | Pertinence avant → après | Précision ctx avant → après | Rappel ctx avant → après |
|---|---|---|---|---|
| **simple** | 0.77 → **0.85** | 0.78 → **0.74** | 0.50 → **0.70** | 0.45 → **0.37** |
| **complexe** | 0.75 → **0.93** | 0.43 → **0.61** | 0.40 → **0.19** | 0.00 → **0.21** |
| **bruite** | 0.48 → **0.50** | 0.32 → **0.38** | 0.68 → **0.54** | 0.50 → **0.21** |
| **numerique** | 0.28 → **0.79** | 0.39 → **0.79** | 0.05 → **1.00** | 0.00 → **0.75** |
| **mixte** | 0.52 → **0.86** | 0.11 → **0.62** | 0.00 → **0.03** | 0.00 → **0.40** |
| **GLOBAL** | 0.57 → **0.77** | 0.41 → **0.63** | 0.32 → **0.48** | 0.19 → **0.39** |

## Questions mixtes étendues (robustesse texte + chiffres)

| Question | Fidélité | Pertinence | Précision ctx | Rappel ctx |
|---|---|---|---|---|
| mixte_02 | NaN | 0.7963 | 0.0000 | 0.5000 |
| mixte_03 | 0.9286 | 0.6682 | 0.0000 | 0.0000 |
| mixte_04 | 0.9167 | 0.4869 | 0.1667 | 0.5000 |
| mixte_05 | 0.7222 | 0.5432 | 0.0000 | 0.5000 |

Outils appelés par l'agent : {('recherche_documents',): 10, ('recherche_documents', 'requete_sql'): 6, ('aucun',): 1, ('requete_sql',): 5}

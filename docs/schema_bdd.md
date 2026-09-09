# Schéma de la base `data/nba.db` — SportSee, Étape 2

> **Pour qui ?** Pour un lecteur novice : chaque table est expliquée en une
> phrase, les colonnes sont traduites en français, et les exemples de requêtes
> sont commentés ligne à ligne.

## 1. Vue d'ensemble

```mermaid
erDiagram
    teams ||--o{ players : "emploie (code)"
    players ||--|| stats : "possède (player_id)"
    teams ||--o{ matches : "accueille / visite (vide)"
    reports }o--o{ players : "cite (noms en JSON)"

    teams {
        TEXT code PK          "OKC, LAL…"
        TEXT nom_complet      "Oklahoma City Thunder…"
    }
    players {
        INTEGER player_id PK
        TEXT nom              "UNIQUE avec season"
        TEXT team FK          "-> teams.code"
        INTEGER age
        TEXT season           "'2024-25'"
    }
    stats {
        INTEGER player_id PK_FK  "-> players.player_id"
        REAL pts _ _ _           "40 colonnes de stats (voir §3)"
    }
    matches {
        INTEGER match_id PK      "TABLE VOLONTAIREMENT VIDE"
        TEXT date
        TEXT home_team FK
        TEXT away_team FK
        INTEGER home_score
        INTEGER away_score
        TEXT season
    }
    reports {
        INTEGER report_id PK
        TEXT fichier
        TEXT fil_reddit
        TEXT joueurs_cites   "JSON"
        TEXT equipes_citees  "JSON"
        TEXT themes          "JSON"
        TEXT resume
    }
```

**Relations en une phrase** : une équipe (`teams`) emploie plusieurs joueurs
(`players`), chaque joueur possède **une** ligne de statistiques par saison
(`stats`, relation 1-1 via `player_id`), les fils Reddit (`reports`) citent des
joueurs et équipes **par leur nom** (listes JSON, pas de clé étrangère : un
commentaire Reddit n'est pas une donnée structurée), et `matches` attend des
données que nous n'avons pas (voir §4).

## 2. Les tables en détail

| Table | Contenu | Clé primaire | Clés étrangères | Nb de lignes |
|---|---|---|---|---|
| `teams` | Les 30 franchises NBA | `code` (TEXT, ex. `OKC`) | — | 30 |
| `players` | Identité d'un joueur **par saison** | `player_id` (auto) | `team` → `teams.code` | 569 |
| `stats` | Les 40 statistiques du joueur-saison | `player_id` | → `players.player_id` | 569 |
| `reports` | Métadonnées des 4 fils Reddit r/nba | `report_id` (auto) | — | 4 |
| `matches` | **Prête mais vide** (voir §4) | `match_id` (auto) | `home_team`, `away_team` → `teams.code` | 0 |

Contrainte notable : `UNIQUE(nom, season)` sur `players` — le même joueur peut
apparaître sur plusieurs saisons futures sans jamais créer de doublon sur une
même saison.

Vue **`v_team_season`** : agrégats par équipe (nombre de joueurs, points
totaux, moyennes de rebonds/passes, victoires cumulées), calculée à la volée —
elle rejoint l'esprit de la feuille « Analyse » du classeur Excel, en
requêtable.

## 3. Dictionnaire des colonnes de `stats`

Repris et **corrigé** du « Dictionnaire des données » de l'Excel. ⚠️ Deux
erreurs du dictionnaire d'origine sont rectifiées ici (et documentées dans
`load_excel_to_db.py`) :

- la colonne Excel « 15:00:00 » (présentée comme « Minutes jouées après 15:00 »)
  est en réalité **3PM** — les tirs à 3 points marqués, corrompus par Excel
  qui a lu « 3PM » comme l'heure 15:00 ;
- `pts` (et tous les compteurs) sont des **TOTAUX de saison**, pas des
  moyennes par match comme l'affirme le dictionnaire (preuve : SGA y est à
  2485 « points » pour 76 matchs ≈ 32,7 pts/match). Une moyenne se calcule :
  `pts * 1.0 / gp`.

| Colonne SQL | Colonne Excel | Signification |
|---|---|---|
| `gp` | GP | Matchs joués (Games Played, max 82) |
| `w` / `l` | W / L | Victoires / défaites de l'équipe sur ces matchs |
| `min` | Min | Minutes moyennes jouées par match (une vraie moyenne !) |
| `pts` | PTS | Points marqués — **total de saison** |
| `fgm` / `fga` | FGM / FGA | Tirs réussis / tentés |
| `fg_pct` | FG% | Pourcentage de réussite aux tirs (0-100) |
| `three_pm` | « 15:00:00 » (3PM) | Tirs à 3 points **marqués** |
| `three_pa` / `three_pm_pct` | 3PA / 3P% | Tirs à 3 pts tentés / % de réussite |
| `ftm` / `fta` / `ft_pct` | FTM / FTA / FT% | Lancers francs réussis / tentés / % |
| `oreb` / `dreb` / `reb` | OREB / DREB / REB | Rebonds offensifs / défensifs / totaux |
| `ast` / `tov` | AST / TOV | Passes décisives / balles perdues |
| `stl` / `blk` / `pf` | STL / BLK / PF | Interceptions / contres / fautes |
| `fp` | FP | Fantasy Points |
| `dd2` / `td3` | DD2 / TD3 | Double-doubles / triple-doubles |
| `plus_minus` | +/- | Écart de score quand le joueur est sur le terrain |
| `offrtg` / `defrtg` / `netrtg` | OFFRTG / DEFRTG / NETRTG | Points marqués / encaissés par 100 possessions, et leur différence |
| `ast_pct` / `ast_to` / `ast_ratio` | AST% / AST/TO / AST RATIO | Implication dans les passes, ratio passes/pertes, passes par 100 possessions |
| `oreb_pct` / `dreb_pct` / `reb_pct` | OREB% / DREB% / REB% | Part des rebonds disponibles captés |
| `to_ratio` | TO RATIO | Balles perdues par 100 possessions |
| `efg_pct` / `ts_pct` | EFG% / TS% | Efficacité de tir (pondère les 3 pts ; inclut les lancers). Peut dépasser 100 sur petits échantillons |
| `usg_pct` | USG% | Usage rate : % des actions de l'équipe utilisées |
| `pace` | PACE | Rythme de jeu (possessions par 48 min) |
| `pie` | PIE | Player Impact Estimate (impact global, peut être négatif) |
| `poss` | POSS | Possessions jouées |

## 4. La table `matches` est vide — limitation assumée

Les fichiers fournis (Excel + PDF Reddit) ne contiennent **que des agrégats
de saison** : aucune donnée match par match (date, score) n'existe dans les
sources. La table `matches` est donc **créée mais volontairement vide** :

- le schéma est prêt pour un club qui fournirait ses feuilles de match ;
- l'outil SQL (`sql_tool.py`) refuse de générer des requêtes dessus et répond
  honnêtement « cette donnée n'existe pas » plutôt que d'inventer un score ;
- c'est un choix **documenté**, pas un oubli : modéliser une table vide est
  légitime quand le besoin métier existe et que la donnée est à venir.

## 5. Cinq requêtes types, commentées

```sql
-- 1. Classement au pourcentage à 3 points (avec seuil de volume !)
--    POURQUOI le WHERE : sans seuil de tentatives, un joueur à 1/1 (100 %)
--    passerait devant les vrais spécialistes.
SELECT p.nom, s.three_pm_pct, s.three_pa
FROM stats s JOIN players p ON p.player_id = s.player_id
WHERE s.three_pa >= 200
ORDER BY s.three_pm_pct DESC
LIMIT 10;

-- 2. Comparaison de deux joueurs (rebonds, totaux ET moyennes)
--    reb est un total de saison : on calcule la moyenne avec reb*1.0/gp.
SELECT p.nom, p.team, s.gp, s.reb,
       ROUND(s.reb * 1.0 / NULLIF(s.gp, 0), 1) AS reb_par_match
FROM stats s JOIN players p ON p.player_id = s.player_id
WHERE p.nom IN ('Ivica Zubac', 'Domantas Sabonis');

-- 3. Agrégat par équipe : points cumulés de la saison
SELECT p.team, t.nom_complet, SUM(s.pts) AS points_totaux
FROM stats s
JOIN players p ON p.player_id = s.player_id
JOIN teams   t ON t.code = p.team
GROUP BY p.team
ORDER BY points_totaux DESC
LIMIT 5;
-- Variante : SELECT * FROM v_team_season ORDER BY points_totaux DESC;

-- 4. Multi-critères : les jeunes scoreurs (< 25 ans, > 20 pts/match)
SELECT p.nom, p.age, ROUND(s.pts * 1.0 / NULLIF(s.gp, 0), 1) AS pts_par_match
FROM stats s JOIN players p ON p.player_id = s.player_id
WHERE p.age < 25 AND s.gp > 0 AND s.pts * 1.0 / s.gp > 20
ORDER BY pts_par_match DESC;

-- 5. Jointure avec les rapports Reddit : qui parle des Lakers ?
--    equipes_citees est du JSON stocké en TEXT : on cherche avec LIKE.
SELECT fil_reddit, equipes_citees, resume
FROM reports
WHERE equipes_citees LIKE '%Lakers%';
```

## 6. Note sécurité (outil SQL de l'agent)

La base n'est interrogée que par du SQL **généré par un LLM** : elle est donc
protégée par trois lignes de défense (détail dans `sql_tool.py`) :

1. **SELECT seul** — toute requête ne commençant pas par `SELECT` est refusée ;
2. **mots-clés interdits** — `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`,
   `ATTACH`, `PRAGMA`… sont bloqués par expression régulière à frontières de
   mots ;
3. **connexion en lecture seule** — SQLite est ouvert avec l'URI
   `file:…?mode=ro` : même une écriture qui aurait passé les filtres serait
   refusée par le moteur lui-même.

Une clause `LIMIT 100` est ajoutée automatiquement si absente, pour qu'un
résultat géant ne sature pas le contexte du LLM.

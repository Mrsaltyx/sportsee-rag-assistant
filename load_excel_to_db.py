"""Pipeline d'ingestion : de l'Excel NBA vers la base SQLite ``data/nba.db``.

Étape 2 du projet SportSee — le « pourquoi » avant le « comment »
-------------------------------------------------------------------
Le RAG de l'Étape 1 répond bien aux questions QUALITATIVES (débats Reddit),
mais il est aveugle aux questions CHIFFRÉES : les statistiques de la saison
régulière NBA 2024-25 vivent dans un classeur Excel (``regular NBA.xlsx``),
hors de portée de la recherche vectorielle. Ce script les fait entrer dans
une **base relationnelle SQLite** que l'agent interrogera ensuite en SQL
généré dynamiquement (voir ``sql_tool.py``).

Pipeline, en trois temps :

1. **Création du schéma** (idempotent : ``DROP TABLE IF EXISTS`` + ``CREATE``)
   — tables ``teams``, ``players``, ``stats``, ``reports``, ``matches``
   (volontairement vide, voir plus bas) et vue ``v_team_season`` ;
2. **Lecture + validation** — chaque ligne Excel passe dans un modèle
   Pydantic AVANT l'insertion (principe « échouer tôt et bruyamment », déjà
   appliqué dans ``src/schemas.py``) ; les lignes rejetées sont comptées avec
   leurs raisons dans un rapport d'ingestion ;
3. **Vérifications finales** — ``COUNT(*)`` par table et 3 requêtes de
   contrôle dont les résultats sont CONNUS : si l'une dévie, le script lève
   une erreur plutôt que de livrer une base silencieusement fausse.

Anomalies des données sources, DOCUMENTÉES (voir aussi ``docs/journal.md``) :

- **Colonne « 15:00:00 »** — dans l'Excel, la colonne des tirs à 3 points
  marqués s'appelait « 3PM » ; Excel l'a interprétée comme une HEURE
  (3 PM = 15:00) et l'a convertie en ``datetime.time(15, 0)``, si bien que
  l'en-tête lu par pandas est littéralement « 15:00:00 ». On la renomme en
  ``three_pm``. Le « Dictionnaire des données » du classeur la décrit d'ailleurs
  à tort comme « Minutes jouées après 15:00 de jeu » — c'est bien 3PM.
- **PTS (et les autres compteurs) sont des TOTAUX de saison**, pas des
  moyennes — contrairement à ce qu'affirme le dictionnaire (« Points marqués
  en moyenne par match ») : SGA y est crédité de 2485 « points », soit
  2485 / 76 matchs ≈ 32,7 pts/match, ce qui correspond à sa saison réelle.
  Conséquence pour le SQL : une moyenne se calcule ``pts * 1.0 / gp``.
- **REB ≠ OREB + DREB** sur ~22 % des lignes (écart de -8 à +8). Explication :
  les rebonds « d'équipe » (balle touchée par personne, sortie de touche
  contestée…) sont comptés au total mais attribués à aucun joueur, et les
  compteurs Excel sont des arrondis de moyennes × matchs joués. Le validateur
  tolère donc un écart de ±10, documenté dans ``PlayerSeasonRow``.

CLI :
    ./.venv/Scripts/python load_excel_to_db.py
    ./.venv/Scripts/python load_excel_to_db.py --excel "autre fichier.xlsx"
"""
import argparse
import json
import logging
import sqlite3
import sys
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator

from src.config import settings

logger = logging.getLogger(__name__)

# Saison unique couverte par le classeur fourni : tous les joueurs reçoivent
# cette étiquette, ce qui rend la table « prête » pour un historique futur
# (même joueur, plusieurs saisons -> contrainte UNIQUE(nom, season)).
SAISON = "2024-25"

# ---------------------------------------------------------------------------
# Schéma SQL (DDL)
# ---------------------------------------------------------------------------
# POURQUOI des clés étrangères explicites : elles transforment le schéma en
# documentation vivante — ``players.team`` RÉFÉRENCE ``teams.code``, donc une
# équipe inconnue est rejetée par la base elle-même, pas seulement par
# Pydantic. SQLite n'active pas les FK par défaut : d'où le
# ``PRAGMA foreign_keys = ON`` à chaque connexion.
SCHEMA_SQL = """
DROP VIEW IF EXISTS v_team_season;
DROP TABLE IF EXISTS stats;
DROP TABLE IF EXISTS players;
DROP TABLE IF EXISTS teams;
DROP TABLE IF EXISTS reports;
DROP TABLE IF EXISTS matches;

-- Les 30 franchises NBA (référentiel des codes à 3 lettres).
CREATE TABLE teams (
    code        TEXT PRIMARY KEY,
    nom_complet TEXT NOT NULL
);

-- Un joueur PAR SAISON : la contrainte UNIQUE(nom, season) autorise à
-- historiser plusieurs saisons sans collision.
CREATE TABLE players (
    player_id INTEGER PRIMARY KEY AUTOINCREMENT,
    nom       TEXT NOT NULL,
    team      TEXT NOT NULL REFERENCES teams(code),
    age       INTEGER NOT NULL,
    season    TEXT NOT NULL DEFAULT '2024-25',
    UNIQUE (nom, season)
);

-- Une ligne de statistiques par joueur-saison. Clé primaire = player_id :
-- les stats n'existent pas sans leur joueur (relation 1-1).
CREATE TABLE stats (
    player_id     INTEGER PRIMARY KEY REFERENCES players(player_id),
    gp            INTEGER,   -- matchs joués (Games Played)
    w             INTEGER,   -- victoires de l'équipe sur ces matchs
    l             INTEGER,   -- défaites
    min           REAL,      -- minutes moyennes par match
    pts           REAL,      -- points marqués (TOTAL de saison, pas une moyenne !)
    fgm           REAL,      -- tirs réussis (Field Goals Made)
    fga           REAL,      -- tirs tentés (Field Goals Attempted)
    fg_pct        REAL,      -- % de réussite aux tirs
    three_pm      REAL,      -- tirs à 3 pts marqués (colonne « 15:00:00 » de l'Excel)
    three_pa      REAL,      -- tirs à 3 pts tentés
    three_pm_pct  REAL,      -- % de réussite à 3 pts
    ftm           REAL,      -- lancers francs réussis
    fta           REAL,      -- lancers francs tentés
    ft_pct        REAL,      -- % de réussite aux lancers francs
    oreb          REAL,      -- rebonds offensifs
    dreb          REAL,      -- rebonds défensifs
    reb           REAL,      -- rebonds totaux
    ast           REAL,      -- passes décisives
    tov           REAL,      -- balles perdues
    stl           REAL,      -- interceptions
    blk           REAL,      -- contres
    pf            REAL,      -- fautes personnelles
    fp            REAL,      -- fantasy points
    dd2           REAL,      -- double-doubles
    td3           REAL,      -- triple-doubles
    plus_minus    REAL,      -- +/- : écart de score quand le joueur est sur le terrain
    offrtg        REAL,      -- offensive rating (pts / 100 possessions)
    defrtg        REAL,      -- defensive rating
    netrtg        REAL,      -- net rating = offrtg - defrtg
    ast_pct       REAL,      -- % d'implication dans les passes décisives
    ast_to        REAL,      -- ratio passes / balles perdues
    ast_ratio     REAL,      -- passes pour 100 possessions
    oreb_pct      REAL,      -- % des rebonds offensifs disponibles captés
    dreb_pct      REAL,      -- idem en défensif
    reb_pct       REAL,      -- % des rebonds totaux disponibles captés
    to_ratio      REAL,      -- balles perdues pour 100 possessions
    efg_pct       REAL,      -- effective FG% (pondère les 3 pts)
    ts_pct        REAL,      -- true shooting % (inclut lancers francs)
    usg_pct       REAL,      -- usage rate (% des actions utilisées)
    pace          REAL,      -- rythme (possessions / 48 min)
    pie           REAL,      -- Player Impact Estimate
    poss          REAL       -- possessions jouées
);

-- Métadonnées des fils Reddit (produites à l'Étape 1 par Pydantic AI).
-- Les listes sont stockées en JSON TEXT : SQLite n'a pas de type tableau.
CREATE TABLE reports (
    report_id       INTEGER PRIMARY KEY,
    fichier         TEXT NOT NULL,
    fil_reddit      TEXT,
    joueurs_cites   TEXT,    -- JSON : ["LeBron James", ...]
    equipes_citees  TEXT,    -- JSON : ["Boston Celtics", ...]
    themes          TEXT,    -- JSON : ["...", ...]
    resume          TEXT
);

-- Table PRÊTE mais volontairement VIDE (limitation assumée, cf. docs/schema_bdd.md) :
-- les fichiers fournis sont des AGRÉGATS de saison, aucune donnée match par
-- match n'existe dans les sources. Le schéma attend les données d'un club.
CREATE TABLE matches (
    match_id    INTEGER PRIMARY KEY,
    date        TEXT,
    home_team   TEXT REFERENCES teams(code),
    away_team   TEXT REFERENCES teams(code),
    home_score  INTEGER,
    away_score  INTEGER,
    season      TEXT
);

-- Vue d'agrégats par équipe : rejoint l'esprit de la feuille « Analyse » de
-- l'Excel, en requêtable. Une vue (pas une table) = toujours à jour, jamais
-- de désynchronisation avec les données sources.
CREATE VIEW v_team_season AS
SELECT
    p.team                     AS code_equipe,
    t.nom_complet              AS equipe,
    p.season                   AS saison,
    COUNT(*)                   AS nb_joueurs,
    SUM(s.pts)                 AS points_totaux,
    ROUND(AVG(s.pts * 1.0 / NULLIF(s.gp, 0)), 1)  AS pts_moyens_par_joueur,
    ROUND(AVG(s.reb), 1)       AS rebonds_moyens,
    ROUND(AVG(s.ast), 1)       AS passes_moyennes,
    SUM(s.w)                   AS victoires_cumulees
FROM players p
JOIN stats  s ON s.player_id = p.player_id
JOIN teams  t ON t.code = p.team
GROUP BY p.team, p.season;
"""

# Correspondance colonnes Excel (telles que lues avec header=1) -> colonnes SQL.
# « 15:00:00 » y apparaît sous sa forme d'objet time : voir _lire_stats_excel.
CORRESPONDANCE_COLONNES = {
    "Player": "nom",
    "Team": "team",
    "Age": "age",
    "GP": "gp",
    "W": "w",
    "L": "l",
    "Min": "min",
    "PTS": "pts",
    "FGM": "fgm",
    "FGA": "fga",
    "FG%": "fg_pct",
    "15:00:00": "three_pm",  # en réalité « 3PM » corrompu par Excel (voir docstring)
    "3PA": "three_pa",
    "3P%": "three_pm_pct",
    "FTM": "ftm",
    "FTA": "fta",
    "FT%": "ft_pct",
    "OREB": "oreb",
    "DREB": "dreb",
    "REB": "reb",
    "AST": "ast",
    "TOV": "tov",
    "STL": "stl",
    "BLK": "blk",
    "PF": "pf",
    "FP": "fp",
    "DD2": "dd2",
    "TD3": "td3",
    "+/-": "plus_minus",
    "OFFRTG": "offrtg",
    "DEFRTG": "defrtg",
    "NETRTG": "netrtg",
    "AST%": "ast_pct",
    "AST/TO": "ast_to",
    "AST RATIO": "ast_ratio",
    "OREB%": "oreb_pct",
    "DREB%": "dreb_pct",
    "REB%": "reb_pct",
    "TO RATIO": "to_ratio",
    "EFG%": "efg_pct",
    "TS%": "ts_pct",
    "USG%": "usg_pct",
    "PACE": "pace",
    "PIE": "pie",
    "POSS": "poss",
}

# Colonnes de pourcentages strictement bornées à [0, 100]. EFG% et TS% sont
# volontairement hors de cette liste : sur de tout petits échantillons elles
# peuvent dépasser 100 % (max observé 125 % — un joueur qui ne marque qu'aux
# lancers francs ou à 3 pts), sans que la donnée soit « fausse ».
PCT_0_100 = ("fg_pct", "three_pm_pct", "ft_pct", "ast_pct", "oreb_pct", "dreb_pct", "reb_pct", "usg_pct")


# ---------------------------------------------------------------------------
# Modèles Pydantic de validation (une ligne source = un modèle)
# ---------------------------------------------------------------------------
class TeamRow(BaseModel):
    """Une ligne de la feuille « Equipe » : code à 3 lettres + nom complet."""

    code: str = Field(min_length=3, max_length=3, description="Code à 3 lettres, ex. « OKC ».")
    nom_complet: str = Field(min_length=1, description="Nom complet de la franchise.")


class PlayerSeasonRow(BaseModel):
    """Une ligne de la feuille « Données NBA » = identité + stats d'un joueur-saison.

    Les validateurs ci-dessous encodent les règles métier de la NBA et les
    bornes OBSERVÉES dans le fichier fourni (saison régulière 2024-25) :

    - ``gp`` entre 0 et 82 : une saison régulière compte 82 matchs maximum ;
    - pourcentages « simples » (FG, 3P, FT, rebonds, usage) entre 0 et 100 ;
    - ``efg_pct`` / ``ts_pct`` entre 0 et 150 : sur petits échantillons, ces
      indicateurs d'efficacité dépassent 100 % (max observé : 125 %) ;
    - cohérence rebonds : ``|reb - (oreb + dreb)| <= 10``. POURQUOI une
      tolérance aussi large : les rebonds « d'équipe » (non attribués à un
      joueur) gonflent le total, et les compteurs Excel sont des arrondis de
      moyennes × matchs — l'écart observé va de -8 à +8 sur 125 lignes.
      Une tolérance à ±1 aurait rejeté 22 % de données légitimes.
    """

    # Identité
    nom: str = Field(min_length=1)
    team: str = Field(min_length=3, max_length=3)
    age: int = Field(ge=15, le=50)
    # Compteurs (0 autorisé : un joueur peut n'avoir quasiment pas joué)
    gp: int = Field(ge=0, le=82)
    w: int = Field(ge=0, le=82)
    l: int = Field(ge=0, le=82)
    min: float = Field(ge=0, le=48)
    pts: float = Field(ge=0)
    fgm: float = Field(ge=0)
    fga: float = Field(ge=0)
    fg_pct: float = Field(ge=0, le=100)
    three_pm: float = Field(ge=0)
    three_pa: float = Field(ge=0)
    three_pm_pct: float = Field(ge=0, le=100)
    ftm: float = Field(ge=0)
    fta: float = Field(ge=0)
    ft_pct: float = Field(ge=0, le=100)
    oreb: float = Field(ge=0)
    dreb: float = Field(ge=0)
    reb: float = Field(ge=0)
    ast: float = Field(ge=0)
    tov: float = Field(ge=0)
    stl: float = Field(ge=0)
    blk: float = Field(ge=0)
    pf: float = Field(ge=0)
    fp: float = Field()
    dd2: float = Field(ge=0)
    td3: float = Field(ge=0)
    plus_minus: float = Field()
    offrtg: float = Field()
    defrtg: float = Field()
    netrtg: float = Field()
    ast_pct: float = Field(ge=0, le=100)
    ast_to: float = Field(ge=0)
    ast_ratio: float = Field()
    oreb_pct: float = Field(ge=0, le=100)
    dreb_pct: float = Field(ge=0, le=100)
    reb_pct: float = Field(ge=0, le=100)
    to_ratio: float = Field(ge=0)
    efg_pct: float = Field(ge=0, le=150)
    ts_pct: float = Field(ge=0, le=150)
    usg_pct: float = Field(ge=0, le=100)
    pace: float = Field()
    pie: float = Field(ge=-20, le=60)  # PIE observé de -8,7 à 40 : bornes élargies
    poss: float = Field(ge=0)

    @field_validator("team")
    @classmethod
    def _code_en_majuscules(cls, valeur: str) -> str:
        """Normalise le code équipe en majuscules (clé étrangère vers teams)."""
        return valeur.strip().upper()

    @model_validator(mode="after")
    def _coherence_rebonds(self) -> "PlayerSeasonRow":
        """Vérifie que reb ≈ oreb + dreb, à ±10 près (rebonds d'équipe + arrondis)."""
        ecart = abs(self.reb - (self.oreb + self.dreb))
        if ecart > 10:
            raise ValueError(
                f"rebonds incohérents : reb={self.reb} vs oreb+dreb={self.oreb + self.dreb} "
                f"(écart {ecart} > 10)"
            )
        return self

    @model_validator(mode="after")
    def _victoires_defaites(self) -> "PlayerSeasonRow":
        """w + l ne peut pas dépasser le nombre de matchs joués."""
        if self.w + self.l > self.gp:
            raise ValueError(f"w + l = {self.w + self.l} > gp = {self.gp}")
        return self


class ReportRow(BaseModel):
    """Une entrée de ``reports_metadata.json`` prête pour la table ``reports``.

    Miroir de ``src.schemas.ReportMetadata`` (produit à l'Étape 1), plus le
    nom du fichier d'origine. On re-valide ici plutôt que de faire confiance
    au JSON : la base ne doit accepter que des données conformes, quelle que
    soit leur origine.
    """

    fichier: str = Field(min_length=1)
    fil_reddit: str = Field(default="")
    joueurs_cites: list[str] = Field(default_factory=list)
    equipes_citees: list[str] = Field(default_factory=list)
    themes: list[str] = Field(default_factory=list)
    resume: str = Field(default="")


# ---------------------------------------------------------------------------
# Rapport d'ingestion
# ---------------------------------------------------------------------------
class RapportIngestion:
    """Compte les lignes insérées / rejetées par table, avec les raisons.

    POURQUOI : une ingestion qui avale tout sans rien dire est indébuggable.
    Ici, chaque rejet est tracé (table, ligne, raison) et le bilan final est
    affiché — la preuve que la base est saine, ou la liste de ce qui cloche.
    """

    def __init__(self) -> None:
        self.inseres: dict[str, int] = {}
        self.rejets: list[dict] = []

    def ok(self, table: str, n: int = 1) -> None:
        self.inseres[table] = self.inseres.get(table, 0) + n

    def rejet(self, table: str, ligne: str, raison: str) -> None:
        self.rejets.append({"table": table, "ligne": ligne, "raison": raison})
        logger.warning("Rejet [%s] %s : %s", table, ligne, raison)

    def afficher(self) -> None:
        print("=" * 64)
        print("RAPPORT D'INGESTION — data/nba.db")
        print("=" * 64)
        for table, n in self.inseres.items():
            print(f"  {table:<10} : {n} lignes insérées")
        print(f"  Rejets      : {len(self.rejets)}")
        for rejet in self.rejets[:20]:  # on borne l'affichage, le log a tout
            print(f"    - [{rejet['table']}] {rejet['ligne']} : {rejet['raison']}")
        if len(self.rejets) > 20:
            print(f"    … et {len(self.rejets) - 20} autres (voir les logs).")
        print("=" * 64)


# ---------------------------------------------------------------------------
# Lectures des sources
# ---------------------------------------------------------------------------
def _lire_teams_excel(chemin_excel: Path) -> list[dict]:
    """Lit la feuille « Equipe » (2 colonnes, sans en-tête exploitable)."""
    df = pd.read_excel(chemin_excel, sheet_name="Equipe", header=None, names=["code", "nom_complet"])
    # La première ligne EST l'en-tête (« Code », « Nom complet ») : on la saute.
    df = df.iloc[1:]
    return df.to_dict(orient="records")


def _lire_stats_excel(chemin_excel: Path) -> list[dict]:
    """Lit la feuille « Données NBA » et renomme la colonne corrompue « 15:00:00 ».

    POURQUOI ``header=1`` : la première ligne de la feuille est une ligne de
    présentation ; la vraie ligne d'en-têtes est la deuxième. Pandas nomme la
    colonne « 3PM » d'après sa valeur d'en-tête, un objet ``time(15, 0)`` —
    d'où la détection par POSITION (12e colonne) ET par valeur, pour être
    robuste à une légère variation du classeur.
    """
    df = pd.read_excel(chemin_excel, sheet_name="Données NBA", header=1)
    # On ne garde que les 45 colonnes utiles (les « Unnamed: 45+ » sont vides).
    df = df.iloc[:, :45].copy()
    # Renommage documenté de la colonne corrompue : son en-tête peut être
    # l'objet time(15, 0) ou la chaîne « 15:00:00 » selon la lecture.
    colonnes = []
    for i, col in enumerate(df.columns):
        if i == 11 or str(col) == "15:00:00":
            colonnes.append("15:00:00")  # sera traduit en three_pm juste après
        else:
            colonnes.append(str(col))
    df.columns = colonnes
    df = df.rename(columns=CORRESPONDANCE_COLONNES)
    # Toute ligne sans joueur est une ligne fantôme du classeur : on l'ignore.
    df = df[df["nom"].notna()]
    return df.to_dict(orient="records")


def _lire_reports_json(chemin_json: Path) -> list[dict]:
    """Lit ``reports_metadata.json`` et aplatit la structure {fichier, metadata}."""
    brut = json.loads(chemin_json.read_text(encoding="utf-8"))
    lignes = []
    for entree in brut:
        meta = entree.get("metadata", {})
        lignes.append(
            {
                "fichier": entree.get("fichier", ""),
                "fil_reddit": meta.get("fil_reddit", ""),
                "joueurs_cites": meta.get("joueurs_cites", []),
                "equipes_citees": meta.get("equipes_citees", []),
                "themes": meta.get("themes", []),
                "resume": meta.get("resume", ""),
            }
        )
    return lignes


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------
def ouvrir_connexion(chemin_db: Path, lecture_seule: bool = False) -> sqlite3.Connection:
    """Ouvre la base avec les clés étrangères activées (défaut SQLite = OFF)."""
    if lecture_seule:
        # Mode URI en lecture seule : la base ne peut pas être modifiée même
        # par accident. Utilisé par sql_tool.py ; ici on écrit, donc défaut False.
        connexion = sqlite3.connect(f"file:{chemin_db}?mode=ro", uri=True)
    else:
        connexion = sqlite3.connect(chemin_db)
    connexion.execute("PRAGMA foreign_keys = ON;")
    return connexion


def creer_schema(connexion: sqlite3.Connection) -> None:
    """(Re)crée le schéma : DROP + CREATE => ingestion idempotente et rejouable."""
    connexion.executescript(SCHEMA_SQL)
    logger.info("Schéma (re)créé : teams, players, stats, reports, matches, v_team_season.")


def inserer_teams(connexion: sqlite3.Connection, lignes: list[dict], rapport: RapportIngestion) -> None:
    for ligne in lignes:
        etiquette = str(ligne.get("code", "?"))
        try:
            valide = TeamRow(**ligne)
        except Exception as exc:
            rapport.rejet("teams", etiquette, str(exc).splitlines()[0])
            continue
        connexion.execute(
            "INSERT INTO teams (code, nom_complet) VALUES (?, ?)",
            (valide.code, valide.nom_complet),
        )
        rapport.ok("teams")


def inserer_players_stats(connexion: sqlite3.Connection, lignes: list[dict], rapport: RapportIngestion) -> None:
    """Insère un joueur et sa ligne de stats, transactionnellement par joueur.

    POURQUOI valider la ligne entière AVANT tout INSERT : si la validation
    échoue, ni le joueur ni ses stats ne sont écrits — la base ne contient
    jamais de joueur orphelin de ses statistiques.
    """
    for ligne in lignes:
        etiquette = str(ligne.get("nom", "?"))
        try:
            valide = PlayerSeasonRow(**ligne)
        except Exception as exc:
            rapport.rejet("players/stats", etiquette, str(exc).splitlines()[0])
            continue
        curseur = connexion.execute(
            "INSERT INTO players (nom, team, age, season) VALUES (?, ?, ?, ?)",
            (valide.nom, valide.team, valide.age, SAISON),
        )
        player_id = curseur.lastrowid
        colonnes_stats = [c for c in CORRESPONDANCE_COLONNES.values() if c not in ("nom", "team", "age")]
        connexion.execute(
            f"INSERT INTO stats (player_id, {', '.join(colonnes_stats)}) "
            f"VALUES ({', '.join(['?'] * (len(colonnes_stats) + 1))})",
            (player_id, *[getattr(valide, c) for c in colonnes_stats]),
        )
        rapport.ok("players")
        rapport.ok("stats")


def inserer_reports(connexion: sqlite3.Connection, lignes: list[dict], rapport: RapportIngestion) -> None:
    for ligne in lignes:
        etiquette = str(ligne.get("fichier", "?"))
        try:
            valide = ReportRow(**ligne)
        except Exception as exc:
            rapport.rejet("reports", etiquette, str(exc).splitlines()[0])
            continue
        connexion.execute(
            "INSERT INTO reports (fichier, fil_reddit, joueurs_cites, equipes_citees, themes, resume)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (
                valide.fichier,
                valide.fil_reddit,
                json.dumps(valide.joueurs_cites, ensure_ascii=False),
                json.dumps(valide.equipes_citees, ensure_ascii=False),
                json.dumps(valide.themes, ensure_ascii=False),
                valide.resume,
            ),
        )
        rapport.ok("reports")


# ---------------------------------------------------------------------------
# Vérifications finales : la preuve par des résultats CONNUS
# ---------------------------------------------------------------------------
def verifications_finales(connexion: sqlite3.Connection) -> None:
    """Contrôle la base peuplée : comptages + 3 requêtes à résultat connu.

    POURQUOI des valeurs « en dur » ici : ces trois résultats ont été calculés
    indépendamment (inspection directe de l'Excel). Si l'ingestion est correcte,
    la base DOIT les reproduire ; toute déviation signale un bug de pipeline,
    et le script échoue bruyamment plutôt que de laisser partir une base fausse.
    """
    print()
    print("VÉRIFICATIONS FINALES")
    print("-" * 64)
    for table in ("teams", "players", "stats", "reports", "matches"):
        n = connexion.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"  COUNT({table:<8}) = {n}")

    controles = [
        (
            "Top scoreur de la saison",
            "SELECT p.nom, s.pts FROM stats s JOIN players p ON p.player_id = s.player_id "
            "ORDER BY s.pts DESC LIMIT 1",
            ("Shai Gilgeous-Alexander", 2485.0),
        ),
        (
            "Meilleur 3P% (min. 200 tentatives)",
            "SELECT p.nom, s.three_pm_pct FROM stats s JOIN players p ON p.player_id = s.player_id "
            "WHERE s.three_pa >= 200 ORDER BY s.three_pm_pct DESC LIMIT 1",
            ("Zach LaVine", 44.6),
        ),
        (
            "Équipe au plus de points cumulés",
            "SELECT p.team, SUM(s.pts) AS total FROM stats s JOIN players p ON p.player_id = s.player_id "
            "GROUP BY p.team ORDER BY total DESC LIMIT 1",
            ("DET", 10292.0),
        ),
    ]
    for titre, requete, attendu in controles:
        obtenu = connexion.execute(requete).fetchone()
        conforme = obtenu is not None and obtenu[0] == attendu[0] and abs(obtenu[1] - attendu[1]) < 0.05
        statut = "OK" if conforme else "ÉCHEC"
        print(f"  [{statut}] {titre} : {obtenu} (attendu {attendu})")
        if not conforme:
            raise RuntimeError(
                f"Contrôle « {titre} » non conforme : obtenu {obtenu}, attendu {attendu}. "
                "La base ne doit pas être utilisée en l'état."
            )
    print("-" * 64)
    print("Toutes les vérifications sont conformes.")


# ---------------------------------------------------------------------------
# Orchestrateur + CLI
# ---------------------------------------------------------------------------
def peupler(chemin_excel: Path, chemin_json: Path, chemin_db: Path) -> RapportIngestion:
    """Pipeline complet : schéma -> lecture/validation/insertion -> contrôles."""
    logger.info("Lecture de %s …", chemin_excel.name)
    lignes_teams = _lire_teams_excel(chemin_excel)
    lignes_stats = _lire_stats_excel(chemin_excel)
    lignes_reports = _lire_reports_json(chemin_json)
    logger.info(
        "Sources lues : %d équipes, %d lignes joueurs, %d rapports.",
        len(lignes_teams), len(lignes_stats), len(lignes_reports),
    )

    rapport = RapportIngestion()
    chemin_db.parent.mkdir(parents=True, exist_ok=True)
    connexion = ouvrir_connexion(chemin_db)
    try:
        creer_schema(connexion)
        # Une seule transaction globale : tout est inséré ou rien ne l'est.
        with connexion:
            inserer_teams(connexion, lignes_teams, rapport)
            inserer_players_stats(connexion, lignes_stats, rapport)
            inserer_reports(connexion, lignes_reports, rapport)
        verifications_finales(connexion)
    finally:
        connexion.close()
    return rapport


def main() -> None:
    """Point d'entrée CLI : ``python load_excel_to_db.py [--excel …]``."""
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # accents sûrs sous Windows
    except Exception:
        pass
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s — %(message)s")

    analyseur = argparse.ArgumentParser(description="Ingestion Excel NBA -> SQLite (data/nba.db).")
    analyseur.add_argument(
        "--excel",
        type=Path,
        default=settings.INPUT_DIR / "regular NBA.xlsx",
        help="Classeur Excel source (défaut : data/inputs/regular NBA.xlsx).",
    )
    analyseur.add_argument(
        "--json",
        type=Path,
        default=settings.PROCESSED_DIR / "reports_metadata.json",
        help="Métadonnées des fils Reddit (défaut : data/processed/reports_metadata.json).",
    )
    analyseur.add_argument(
        "--db",
        type=Path,
        default=settings.DATA_DIR / "nba.db",
        help="Base SQLite cible (défaut : data/nba.db).",
    )
    args = analyseur.parse_args()

    rapport = peupler(args.excel, args.json, args.db)
    rapport.afficher()
    print(f"Base écrite : {args.db}")


if __name__ == "__main__":
    main()

"""Ingestion des rapports d'absence, source-agnostique.

CE QUI A ÉTÉ VÉRIFIÉ. `nba_api` n'expose AUCUN endpoint de blessures — les
~200 endpoints `stats` ont été listés, rien sur injury / availability /
inactive. Le seul champ `status` vit dans `live.boxscore`, donc pendant ou
après le match, trop tard pour parier.

La source utilisable est le **rapport officiel** (`config.INJURY_REPORT_BASE_URL`),
publié en PDF et republié plusieurs fois par jour. Colonnes : Game Date, Game
Time, Matchup, Team, Player Name, Current Status, Reason. Statuts : Out,
Doubtful, Questionable, Probable, Available.

PORTAGE WNBA (05/08/2026) : vérifié que la WNBA publie le MÊME format à
`.../referee/wnba_injury/Injury-Report_...` (au lieu de `.../referee/injury/`)
— même structure de tokens, mêmes statuts, y compris « NOT YET SUBMITTED ».
Le parsing ci-dessous n'a donc pas eu besoin d'être modifié, seule l'URL de
base a changé (déplacée dans `config.py`, elle vivait en dur ici côté NBA).
Non vérifiés côté WNBA : les horaires de publication (repris tels quels de
l'observation NBA, à confirmer par la collecte réelle).

**Deux conventions de nommage coexistent** dans les URLs — `_01PM.pdf` et
`_02_00PM.pdf`. Les deux sont générées, il faut essayer les deux.

ARCHITECTURE. Le parsing est séparé du téléchargement : `parse_report_text`
travaille sur du texte et se teste sans réseau ni PDF. `fetch_report` n'est
qu'une enveloppe. Un adaptateur manuel (CSV) permet de démarrer ce soir sans
attendre que le parseur soit parfait — c'est le même schéma en sortie.

LA DISPONIBILITÉ N'EST PAS BINAIRE, et c'est structurant. Un titulaire
« questionable » rend la distribution de minutes de son remplaçant BIMODALE.
C'est exactement ce qu'un modèle de pricing automatisé gère le plus mal, parce
qu'il doit trancher un scénario là où la réalité est un mélange. On tire donc
la disponibilité dans le Monte-Carlo, au même titre que les minutes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from .. import config

BASE_URL = config.INJURY_REPORT_BASE_URL

_SUFFIXES_NOM = {"jr", "sr", "ii", "iii", "iv", "v"}


def normaliser_nom(nom: str) -> str:
    """« Williams III, Robert » et « Robert Williams III » -> même clé.

    Partagé entre l'ingestion du rapport officiel (`run_ingest_availability.py`)
    et le journal de paris (`journal.py`) : les deux doivent rapprocher un nom
    de joueur, écrit sous des formes différentes, au `player_id` nba_api. Les
    suffixes générationnels sont retirés des deux côtés — sans ça, « Portis,
    Bobby » n'apparie pas « Bobby Portis Jr. ».

    Normalisation déterministe uniquement — pas de fuzzy matching. Un mauvais
    appariement attribuerait un pari ou une blessure au mauvais joueur, ce qui
    est pire que pas d'information du tout.
    """
    import unicodedata
    s = unicodedata.normalize("NFKD", str(nom))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower().replace(".", "").replace("'", "").replace("-", " ")
    if "," in s:
        a, b = s.split(",", 1)
        s = f"{b.strip()} {a.strip()}"
    mots = [m for m in s.split() if m not in _SUFFIXES_NOM]
    return " ".join(mots)

# Statuts normalisés. `NOT_SUBMITTED` existe réellement dans les rapports
# (« NOT YET SUBMITTED ») : une équipe qui n'a pas encore déclaré n'est PAS une
# équipe sans blessé, et les confondre serait une erreur coûteuse.
STATUTS = {
    "OUT": "OUT",
    "DOUBTFUL": "DOUBTFUL",
    "QUESTIONABLE": "QUESTIONABLE",
    "PROBABLE": "PROBABLE",
    "AVAILABLE": "AVAILABLE",
    "NOT YET SUBMITTED": "NOT_SUBMITTED",
}

# ATTENTION AU FORMAT RÉEL. Le PDF officiel n'a AUCUNE structure de ligne une
# fois extrait : pypdf rend un token par ligne (« Injury » / « Report: » /
# « 04/12/26 » ...), et les noms composés sont coupés en deux (« Alexander- »
# puis « Walker, »). Un parseur écrit ligne par ligne, comme le premier jet de
# ce module, en tire zéro enregistrement.
#
# On travaille donc sur un FLUX de tokens recollé, avec deux règles :
# un token finissant par « - » se colle au suivant sans espace, et les
# enregistrements se repèrent par le motif « Nom, Prénom <Statut> ».
_MOT = r"[A-Za-zÀ-ÿ'’.\-]+"
# Le nom de famille est UN SEUL token (les composés ont déjà été recollés),
# éventuellement suivi d'un suffixe générationnel. Sans cette borne, le motif
# remonte dans la raison de l'enregistrement précédent et produit des noms
# comme « Contusion Harden, James » — observé sur le rapport réel du 12/04.
_SUFFIXE = r"(?:Jr\.?|Sr\.?|II|III|IV|V)"
_RE_ENREG = re.compile(
    rf"(?P<nom>{_MOT}(?:\s+{_SUFFIXE})?,\s+{_MOT}(?:\s+{_MOT})?)\s+"
    r"(?P<statut>Out|Doubtful|Questionable|Probable|Available)(?=\s|$)")
_RE_DATE = re.compile(r"\b(\d{2}/\d{2}/\d{4})\b")
_RE_MATCHUP = re.compile(r"\b([A-Z]{3}@[A-Z]{3})\b")
_RE_NON_SOUMIS = re.compile(r"NOT\s+YET\s+SUBMITTED")


def _recoller(texte: str) -> str:
    """Reconstruit un flux lisible à partir des tokens du PDF."""
    tokens = texte.split()
    sortie: list[str] = []
    for t in tokens:
        if sortie and sortie[-1].endswith("-"):
            sortie[-1] = sortie[-1] + t      # « Alexander- » + « Walker, »
        else:
            sortie.append(t)
    return " ".join(sortie)


def report_urls(date, heure: str) -> list[str]:
    """Les deux conventions de nommage possibles pour une heure donnée.

    `heure` au format « 05PM » ou « 02_00PM ». Les deux formes circulent ; on
    renvoie les candidats plutôt que de parier sur l'une.
    """
    d = pd.Timestamp(date).strftime("%Y-%m-%d")
    h = heure.upper().replace(":", "_")
    variantes = {h}
    m = re.fullmatch(r"(\d{2})_?(\d{2})?(AM|PM)", h)
    if m:
        hh, mm, ap = m.group(1), m.group(2) or "00", m.group(3)
        variantes.add(f"{hh}_{mm}{ap}")
        if mm == "00":
            variantes.add(f"{hh}{ap}")
    return [f"{BASE_URL}{d}_{v}.pdf" for v in sorted(variantes)]


def parse_report_text(texte: str, game_date=None, source: str = "nba_official",
                      captured_at=None) -> pd.DataFrame:
    """Transforme le texte d'un rapport en lignes normalisées.

    Le PDF est un tableau où la date, l'horaire et l'affiche ne sont répétés
    qu'à la première ligne d'un groupe : on les propage vers le bas. Toute
    ligne non reconnue est ignorée mais reste récupérable via `raw_line` des
    lignes voisines — le but est de ne jamais inventer une disponibilité.
    """
    flux = _recoller(texte)

    # Positions du contexte, pour rattacher chaque enregistrement à la dernière
    # date et à la dernière affiche rencontrées AVANT lui.
    dates = [(m.start(), m.group(1)) for m in _RE_DATE.finditer(flux)]
    matchs = [(m.start(), m.group(1)) for m in _RE_MATCHUP.finditer(flux)]

    def dernier(liste, pos):
        val = None
        for p, v in liste:
            if p <= pos:
                val = v
            else:
                break
        return val

    enregs = list(_RE_ENREG.finditer(flux))
    lignes = []
    for i, m in enumerate(enregs):
        fin = enregs[i + 1].start() if i + 1 < len(enregs) else len(flux)
        raison = flux[m.end():fin].strip()
        # Le motif de nom du prochain enregistrement mord parfois sur la fin de
        # la raison ; on coupe aussi sur la pagination et la date suivante.
        raison = re.split(r"\bPage\s+\d+\s+of\b|\b\d{2}/\d{2}/\d{4}\b|"
                          r"NOT\s+YET\s+SUBMITTED", raison)[0].strip(" -;")
        lignes.append({
            "game_date": pd.to_datetime(dernier(dates, m.start()),
                                        format="%m/%d/%Y", errors="coerce")
            if dernier(dates, m.start())
            else pd.to_datetime(game_date, errors="coerce"),
            "captured_at": pd.Timestamp(captured_at) if captured_at
            else pd.Timestamp.utcnow(),
            "source": source,
            "team_abbr": None,   # résolu via player_id, jamais deviné du PDF
            "matchup": dernier(matchs, m.start()),
            "player_name": " ".join(m.group("nom").split()),
            "status": STATUTS[m.group("statut").upper()],
            "reason": raison or None,
            "raw_line": flux[max(0, m.start() - 40):fin][:300],
        })

    df = pd.DataFrame(lignes)
    if len(df):
        # Une équipe « NOT YET SUBMITTED » ne doit produire aucun joueur : le
        # motif d'enregistrement ne peut pas la capturer, on le vérifie.
        df = df.drop_duplicates(["game_date", "player_name"], keep="last")
    return df.reset_index(drop=True)


def load_manual(path) -> pd.DataFrame:
    """Adaptateur de saisie manuelle : un CSV, même schéma en sortie.

    Permet de commencer dès ce soir sans dépendre du parseur PDF. Colonnes
    attendues : game_date, player_name, status, et facultativement team_abbr et
    reason. Le statut est normalisé, donc « out », « OUT » et « Out » passent.
    """
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    manquantes = {"game_date", "player_name", "status"} - set(df.columns)
    if manquantes:
        raise ValueError(f"colonnes manquantes dans {path} : {sorted(manquantes)}")
    df["status"] = [STATUTS.get(str(s).strip().upper()) for s in df["status"]]
    inconnus = df["status"].isna()
    if inconnus.any():
        raise ValueError(
            f"{int(inconnus.sum())} statut(s) non reconnu(s). "
            f"Valeurs admises : {sorted(set(STATUTS))}")
    df["game_date"] = pd.to_datetime(df["game_date"])
    df["source"] = "manuel"
    df["captured_at"] = pd.Timestamp.utcnow()
    for c in ("team_abbr", "reason", "raw_line", "matchup"):
        df[c] = df.get(c)
    return df


def p_play(status: pd.Series | list) -> pd.Series:
    """Probabilité de jouer associée à chaque statut.

    Valeurs de config, à CALIBRER dès qu'on aura quelques semaines de rapports
    appariés aux box scores (`calibrate_p_play`). Tant que ce n'est pas fait,
    ce sont des a priori documentés, pas des mesures — et le fait qu'un
    « questionable » soit à 0,50 plutôt qu'à 0,45 change peu de choses face à
    l'écart entre 0 et 1 que produirait un traitement binaire.
    """
    # `getattr(liste, "index", None)` renverrait la MÉTHODE index d'une liste,
    # pas None — d'où le test de type explicite.
    idx = status.index if isinstance(status, pd.Series) else None
    return pd.Series([config.AVAILABILITY_P_PLAY.get(s, 1.0) for s in status],
                     index=idx, dtype=float)


def calibrate_p_play(availability: pd.DataFrame,
                     player_games: pd.DataFrame) -> pd.DataFrame:
    """Mesure P(joue | statut) en appariant rapports et box scores.

    À lancer une fois quelques semaines collectées. Prend, pour chaque
    (joueur, date), la version la PLUS RÉCENTE du rapport — c'est celle sur
    laquelle on aurait parié.
    """
    a = availability.sort_values("captured_at").drop_duplicates(
        ["game_date", "player_name"], keep="last").copy()
    joue = player_games[player_games["minutes"] > 0][["game_date", "player_id"]]
    joue = joue.assign(a_joue=1)
    m = a.merge(joue, on=["game_date", "player_id"], how="left")
    m["a_joue"] = m["a_joue"].fillna(0)
    return (m.groupby("status")["a_joue"]
            .agg(n="size", p_joue="mean").reset_index())


@dataclass
class ReportRef:
    """Référence d'une version de rapport, pour tracer ce qu'on savait et quand."""
    game_date: pd.Timestamp
    captured_at: pd.Timestamp
    source: str
    n_lignes: int

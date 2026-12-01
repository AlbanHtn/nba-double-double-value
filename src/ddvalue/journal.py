"""Journal des paris — concrétise `docs/PRE_REGISTRATION_NBA.md` §2-§5.

Ce module ne redéfinit AUCUNE règle. Le pré-enregistrement gelé reste la seule
autorité ; ce qui suit se contente de le confronter à chaque pari loggé et
d'écrire le verdict noir sur blanc, plutôt que de le laisser à la mémoire.

**Le code avertit, il ne bloque pas — sauf sur un point.** Loguer un pari
« réel » (`is_paper=False`) qui échoue à l'une des cinq conditions de §2 exige
un `--hors-regle` explicite avec un motif écrit. Un pari papier qui échoue peut
aussi être refusé pour la même raison : le compte de « 200 paris papier » du
§4 ne veut dire quelque chose que si chaque pari qui le compose respectait
réellement la règle au moment où il a été pris — pas reconstruit après coup.

**Le P(DD) vérifié est celui de la liste pré-match.** Un pari se logue AVANT
le coup d'envoi, sur la ligne que `run_slate_pregame.py` a écrite dans
`slate_prediction` pour ce joueur ce soir-là : le journal confronte à §2 le
chiffre qui a déclenché le pari, il n'en recalcule pas un autre. Avant le
03/10/2026, il rejouait `pipeline.predict_slate`, qui exige le box score du
soir : impossible avant le match, autre modèle, et rapport d'absence de toute
la journée (audit 2026-10, C5).

**Condition 5 (« aucune donnée manquante ou périmée »), vérifiée à l'heure du
pari** (`placed_at`, heure locale, convertie vers l'heure du rapport) : une
ligne de liste existe et a été calculée avant le pari ; au moins une version
du rapport d'absence était publiée ; le statut du joueur dans les versions
publiées avant le pari est celui avec lequel la liste a été calculée (même
règle que le pipeline : la dernière version qui le mentionne). Une version
publiée APRÈS le pari n'entre jamais en compte. La seule fraîcheur que le code
ne voit pas est celle du box score : la liste n'en utilise que d'antérieurs.
Comparer le seul statut du joueur suffit tant que son P(DD) ne dépend pas de
celui de ses coéquipiers, c'est-à-dire tant que `minutes.reallocation` n'est
pas branché dans `predict_pregame_slate` : le brancher impose d'étendre ce
contrôle à l'équipe.

**Marché figé à DD/Oui.** `docs/PRE_REGISTRATION_NBA.md` §1 restreint le côté joué
au Oui uniquement pour toute la phase de mesure. Ce module ne prend donc même
pas `market`/`side` en paramètre — les élargir serait une décision de
protocole (§6 l'interdit explicitement), pas un détail d'implémentation.

**Un seul prix.** Winamax n'affiche jamais de cote Non : depuis l'amendement
du 01/10/2026 (§9), la condition 2 compare `p_model` à la probabilité
implicite brute `1/cote_oui` (`pricing.value.cote_mini_prix_unique`), sans
dévigage. Aucune cote Non n'est demandée. Depuis l'amendement du 03/10/2026,
`p_model` est `P(DD | joue)` : Winamax rembourse un pari sur un non-partant,
seul le cas où le joueur joue compte (résultat VOID sinon, hors des comptes).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field

import duckdb
import numpy as np
import pandas as pd

from . import config, pipeline
from .ingest.availability import normaliser_nom
from .analysis import calibration as CAL
from .pricing import value as V

BOOKS_CONNUS = {"winamax", "unibet", "betclic"}   # opérateurs du protocole (§1, gelé)
# Opérateurs acceptés pour les seuls paris hors règle (DECISIONS 2026-10-19) :
# jamais dans le protocole (§6 interdit d'en ajouter un), suivis à part.
BOOKS_HORS_PROTOCOLE = {"bet365"}
# Marqueur écrit dans `bet.notes` de tout pari hors protocole ; `etat_mesure`
# exclut ces paris des comptes du protocole.
MARQUEUR_HORS_PROTOCOLE = "HORS PROTOCOLE"

# Périmètre gelé (docs/PRE_REGISTRATION_NBA.md §1) — valeurs du profil de la
# ligue courante (`leagues/<ligue>.py`), exposées ici pour que la vérification
# à l'enregistrement reste lisible ; la référence reste le document gelé.
SEGMENT_ARCHETYPE = config.SEGMENT_ARCHETYPE
SEGMENT_MIN_MINUTES = config.SEGMENT_MIN_MINUTES
SEGMENT_MAX_MINUTES = config.SEGMENT_MAX_MINUTES

# Alias de saisie connus : la forme qu'un utilisateur tape spontanément (celle
# affichée par un opérateur) ne correspond pas toujours au nom officiel
# nba_api. Corrigés un par un, vérifiés — pas de fuzzy matching. Trouvés en
# croisant un relevé de noms saisis chez Winamax (28/07/2026).
ALIAS_NOM = {
    "nicolas claxton": "nic claxton",
    "day ron sharpe": "dayron sharpe",
    "alexandre sarr": "alex sarr",
}


class ResolutionError(ValueError):
    """Nom de joueur ou match introuvable / ambigu — jamais deviné."""


@dataclass
class VerificationDeclenchement:
    """Confrontation d'un pari aux cinq conditions de §2, une par une."""
    p_model: float
    p_implicite: float      # 1/cote_oui, marge incluse (amendement du 01/10/2026)
    edge_pp: float
    ev_per_unit: float
    seuil_cote: float | None
    archetype: str
    minutes_prevues: float
    segment_ok: bool
    edge_ok: bool
    cote_ok: bool
    ev_ok: bool
    donnees_ok: bool
    raisons_echec: list[str] = field(default_factory=list)
    model_version: str | None = None   # celle de la liste qui a produit p_model

    @property
    def toutes_ok(self) -> bool:
        return (self.segment_ok and self.edge_ok and self.cote_ok
                and self.ev_ok and self.donnees_ok)


def _version_modele() -> str:
    """Hash court du commit git courant — pour savoir plus tard quelle version
    du modèle a produit ce `p_model`. Repli propre si git est indisponible."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True,
            text=True, timeout=5, cwd=config.ROOT).stdout.strip() or "inconnu"
    except Exception:
        return "inconnu"


def resoudre_joueur(con: duckdb.DuckDBPyConnection, nom_ou_id: str
                    ) -> tuple[int, str]:
    """Nom (tel que tapé) ou player_id -> (player_id, nom officiel nba_api).

    Recherche déterministe en trois passes : identifiant numérique direct,
    normalisation exacte (+ alias connus), puis recherche par sous-chaîne à
    disambiguation explicite. Jamais de correspondance approximative silencieuse
    — un mauvais rapprochement attribuerait le pari au mauvais joueur.
    """
    if str(nom_ou_id).strip().isdigit():
        pid = int(nom_ou_id)
        r = con.execute(
            "SELECT DISTINCT player_name FROM player_game WHERE player_id = ?",
            [pid]).fetchone()
        if not r:
            raise ResolutionError(f"aucun joueur avec player_id={pid} en base.")
        return pid, r[0]

    noms = con.execute(
        "SELECT DISTINCT player_id, player_name FROM player_game").df()
    cle = {normaliser_nom(n): (int(i), n)
          for i, n in zip(noms["player_id"], noms["player_name"])}

    saisi = normaliser_nom(nom_ou_id)
    saisi = ALIAS_NOM.get(saisi, saisi)
    if saisi in cle:
        return cle[saisi]

    candidats = {k: v for k, v in cle.items() if saisi in k or k in saisi}
    if len(candidats) == 1:
        return next(iter(candidats.values()))
    if len(candidats) > 1:
        noms_cand = sorted(v[1] for v in candidats.values())
        raise ResolutionError(
            f"'{nom_ou_id}' est ambigu, {len(candidats)} correspondances : "
            f"{noms_cand}. Précise le nom complet ou passe le player_id.")
    raise ResolutionError(
        f"'{nom_ou_id}' ne correspond à aucun joueur connu. Vérifie "
        f"l'orthographe ou passe le player_id nba_api directement.")


def _heure_rapport(ts: pd.Timestamp) -> pd.Timestamp:
    """Heure locale naïve -> heure naïve du rapport d'absence (`captured_at`)."""
    return (pd.Timestamp(ts).tz_localize(config.FUSEAU_LOCAL, ambiguous=True,
                                         nonexistent="shift_forward")
            .tz_convert(config.INJURY_REPORT_TZ).tz_localize(None))


def _statuts_publies(con: duckdb.DuckDBPyConnection, date: pd.Timestamp,
                     placed_at: pd.Timestamp) -> pd.DataFrame:
    """Versions du rapport du soir publiées au plus tard à `placed_at`."""
    return con.execute(
        "SELECT player_id, status, captured_at FROM player_availability "
        "WHERE game_date = ? AND captured_at <= ? AND player_id IS NOT NULL",
        [pd.Timestamp(date).date(), _heure_rapport(placed_at)]).df()


def _ligne_liste(con: duckdb.DuckDBPyConnection, date: pd.Timestamp,
                 player_id: int) -> dict | None:
    r = con.execute(
        # P(DD | joue) ; listes antérieures au 03/10/2026 : p_dd / p_joue
        # (exact au bruit Monte-Carlo près : pas de DD sans jouer).
        "SELECT archetype, minutes_prevues, p_dd, "
        "COALESCE(p_dd_joue, p_dd / NULLIF(p_joue, 0)) AS p_dd_joue, "
        "status, team_id, opp_team_id, "
        "predicted_at, model_version FROM slate_prediction "
        "WHERE slate_date = ? AND player_id = ?",
        [pd.Timestamp(date).date(), player_id]).df()
    return None if r.empty else r.iloc[0].to_dict()


def evaluer_pari(con: duckdb.DuckDBPyConnection, *, joueur: str,
                 date: pd.Timestamp, cote_oui: float,
                 placed_at: pd.Timestamp | None = None
                 ) -> tuple[VerificationDeclenchement, int, str | None]:
    """Confronte aux cinq conditions de §2 le P(DD) de la liste pré-match qui
    a déclenché le pari, à l'heure du pari (`placed_at`, heure locale,
    maintenant par défaut). N'écrit rien. Retourne aussi le `game_ref`
    pré-match (None sans ligne de liste)."""
    date = pd.Timestamp(date).normalize()
    placed_at = pd.Timestamp(placed_at) if placed_at is not None else pd.Timestamp.now()
    player_id, nom_officiel = resoudre_joueur(con, joueur)

    ligne = _ligne_liste(con, date, player_id)
    publies = _statuts_publies(con, date, placed_at)
    raisons: list[str] = []
    if ligne is None:
        raisons.append("aucune ligne de liste pré-match pour ce joueur ce soir "
                       "(lancer run_slate_pregame.py avant de parier)")
    elif pd.isna(ligne["predicted_at"]) or pd.Timestamp(ligne["predicted_at"]) > placed_at:
        raisons.append(f"liste calculée après le pari (predicted_at="
                       f"{ligne['predicted_at']}, pari à {placed_at})")
    if publies.empty:
        raisons.append("aucun rapport d'absence publié avant le pari pour cette date")
    elif ligne is not None:
        dernier = (publies.sort_values("captured_at")
                   .drop_duplicates("player_id", keep="last")
                   .set_index("player_id"))
        statut_pari = (dernier.loc[player_id, "status"]
                       if player_id in dernier.index else None)
        statut_liste = None if pd.isna(ligne["status"]) else ligne["status"]
        if statut_pari != statut_liste:
            raisons.append(f"statut au rapport publié avant le pari : {statut_pari}, "
                           f"liste calculée avec : {statut_liste} — relancer "
                           f"run_slate_pregame.py")

    if raisons:
        return (VerificationDeclenchement(
            p_model=float("nan"), p_implicite=float("nan"),
            edge_pp=float("nan"), ev_per_unit=float("nan"),
            seuil_cote=None, archetype="?", minutes_prevues=float("nan"),
            segment_ok=False, edge_ok=False, cote_ok=False, ev_ok=False,
            donnees_ok=False, raisons_echec=raisons),
            player_id, None)

    game_ref = pipeline.pregame_game_id(date, ligne["team_id"], ligne["opp_team_id"])
    p_model = float(ligne["p_dd_joue"])           # P(DD | joue), amendement 03/10
    archetype = str(ligne["archetype"])
    minutes_prevues = float(ligne["minutes_prevues"])

    # Amendement du 01/10/2026 (§9) : un seul prix, écart contre 1/cote brut.
    p_implicite = 1.0 / cote_oui
    edge_pp = (p_model - p_implicite) * 100.0
    ev_per_unit = p_model * cote_oui - 1.0
    seuil = V.cote_mini_prix_unique(p_model)

    segment_ok = (archetype == SEGMENT_ARCHETYPE
                 and SEGMENT_MIN_MINUTES <= minutes_prevues <= SEGMENT_MAX_MINUTES)
    edge_ok = edge_pp >= config.VALUE_THRESHOLD_PP
    cote_ok = seuil is not None and cote_oui >= seuil
    ev_ok = ev_per_unit > 0

    if not segment_ok:
        raisons.append(f"hors segment gelé (archétype={archetype}, "
                       f"minutes prévues={minutes_prevues:.1f}, requis "
                       f"'{SEGMENT_ARCHETYPE}' entre {SEGMENT_MIN_MINUTES:.0f} "
                       f"et {SEGMENT_MAX_MINUTES:.0f})")
    if not edge_ok:
        raisons.append(f"edge {edge_pp:+.2f} pt < seuil "
                       f"{config.VALUE_THRESHOLD_PP:.1f} pt")
    if not cote_ok:
        raisons.append(f"cote {cote_oui:.2f} < seuil modèle "
                       f"{seuil:.2f}" if seuil else
                       "aucune cote ne suffit (p_model sous le seuil d'edge)")
    if not ev_ok:
        raisons.append(f"espérance non positive ({ev_per_unit:+.3f}/unité)")

    return (VerificationDeclenchement(
        p_model=p_model, p_implicite=p_implicite,
        edge_pp=edge_pp, ev_per_unit=ev_per_unit, seuil_cote=seuil,
        archetype=archetype, minutes_prevues=minutes_prevues,
        segment_ok=segment_ok, edge_ok=edge_ok, cote_ok=cote_ok, ev_ok=ev_ok,
        donnees_ok=True, raisons_echec=raisons,
        model_version=ligne["model_version"]),
        player_id, game_ref)


def _prochain_id(con: duckdb.DuckDBPyConnection, table: str, colonne: str) -> int:
    r = con.execute(f"SELECT COALESCE(MAX({colonne}), 0) + 1 FROM {table}").fetchone()
    return int(r[0])


def enregistrer_pari(con: duckdb.DuckDBPyConnection, *, joueur: str,
                     date: pd.Timestamp, book: str, cote_oui: float,
                     is_paper: bool = True,
                     stake_units: float = 1.0, hors_regle: bool = False,
                     motif: str | None = None,
                     placed_at: pd.Timestamp | None = None
                     ) -> tuple[int, VerificationDeclenchement]:
    """Évalue un pari et l'écrit dans `bet` + `odds_snapshot`.

    Refuse d'écrire si le pari échoue à une des cinq conditions de §2, SAUF si
    `hors_regle=True` ET `motif` est fourni — auquel cas le pari est quand même
    loggé, mais `notes` porte en toutes lettres qu'il sort du protocole gelé et
    pourquoi. Aucune donnée n'est perdue, aucun écart n'est silencieux.
    """
    book_n = book.strip().lower()
    if book_n in BOOKS_HORS_PROTOCOLE and not hors_regle:
        raise ValueError(f"book '{book}' hors du §1 du pré-enregistrement : accepté "
                         "seulement avec hors_regle=True et un motif.")
    if book_n not in BOOKS_CONNUS | BOOKS_HORS_PROTOCOLE:
        raise ValueError(f"book '{book}' inconnu — attendu {sorted(BOOKS_CONNUS)} "
                         f"(§1 du pré-enregistrement), ou {sorted(BOOKS_HORS_PROTOCOLE)} "
                         "hors règle.")
    if cote_oui <= 1.0:
        raise ValueError("la cote décimale doit être > 1.0.")

    placed_at = pd.Timestamp(placed_at) if placed_at is not None else pd.Timestamp.now()
    verif, player_id, game_id = evaluer_pari(
        con, joueur=joueur, date=date, cote_oui=cote_oui, placed_at=placed_at)

    if not verif.toutes_ok and not hors_regle:
        raise ValueError(
            "ce pari échoue au(x) condition(s) de §2 : "
            + "; ".join(verif.raisons_echec)
            + ". Relance avec hors_regle=True et un motif si c'est voulu, "
              "ou passe ton chemin.")
    if hors_regle and not motif:
        raise ValueError("hors_regle=True exige un motif (traçabilité §6).")

    bet_id = _prochain_id(con, "bet", "bet_id")
    date = pd.Timestamp(date).normalize()

    notes = []
    if not verif.donnees_ok:
        notes.append("DONNÉES INCOMPLÈTES : " + "; ".join(verif.raisons_echec))
    if hors_regle:
        # Déclaré hors règle = hors protocole, même si les conditions passent
        # (pari chez un opérateur hors §1, par exemple).
        raisons = list(verif.raisons_echec) if verif.donnees_ok else []
        if book_n in BOOKS_HORS_PROTOCOLE:
            raisons.append(f"opérateur {book_n} hors §1")
        notes.append(MARQUEUR_HORS_PROTOCOLE + " (" + ("; ".join(raisons) or "déclaré hors règle")
                     + f") — motif déclaré : {motif}")

    bet_row = pd.DataFrame([{
        "bet_id": bet_id, "placed_at": placed_at, "is_paper": is_paper,
        "book": book_n, "game_ref": game_id, "player_ref": str(player_id),
        "market": "DD", "side": "YES", "odds_taken": cote_oui,
        "odds_closing": None, "stake_units": stake_units,
        "p_model": verif.p_model if verif.donnees_ok else None,
        # Colonne nommée avant l'amendement du 01/10/2026 : porte depuis
        # la probabilité implicite brute 1/cote_oui, plus une valeur dévigée.
        "p_market_dev": verif.p_implicite if verif.donnees_ok else None,
        "edge": verif.edge_pp if verif.donnees_ok else None,
        "result": None, "pnl_units": None,
        "model_version": verif.model_version or _version_modele(),
        "notes": " | ".join(notes) if notes else None,
    }])
    con.execute("INSERT INTO bet SELECT * FROM bet_row")

    snap_id = _prochain_id(con, "odds_snapshot", "snapshot_id")
    snap = pd.DataFrame([{
        "snapshot_id": snap_id, "captured_at": placed_at, "book": book_n,
        "sport": config.LEAGUE_LABEL, "game_ref": game_id, "tipoff_at": None,
        "player_ref": str(player_id), "market": "DD", "line": None,
        "side": "YES", "odds": cote_oui, "is_closing": False,
        "max_stake": None, "raw": None,
    }])
    con.execute("INSERT INTO odds_snapshot SELECT * FROM snap")

    return bet_id, verif


def cloturer_pari(con: duckdb.DuckDBPyConnection, bet_id: int,
                  cote_oui_cloture: float,
                  captured_at: pd.Timestamp | None = None) -> None:
    """Enregistre la cote de clôture — ce qui rend le CLV calculable (vue `bet_clv`)."""
    r = con.execute("SELECT game_ref, player_ref, book FROM bet WHERE bet_id = ?",
                    [bet_id]).fetchone()
    if not r:
        raise ValueError(f"bet_id={bet_id} introuvable.")
    game_ref, player_ref, book = r
    captured_at = pd.Timestamp(captured_at) if captured_at is not None else pd.Timestamp.now()

    con.execute("UPDATE bet SET odds_closing = ? WHERE bet_id = ?",
               [cote_oui_cloture, bet_id])
    snap_id = _prochain_id(con, "odds_snapshot", "snapshot_id")
    snap = pd.DataFrame([{
        "snapshot_id": snap_id, "captured_at": captured_at, "book": book,
        "sport": config.LEAGUE_LABEL, "game_ref": game_ref, "tipoff_at": None,
        "player_ref": player_ref, "market": "DD", "line": None,
        "side": "YES", "odds": cote_oui_cloture, "is_closing": True,
        "max_stake": None, "raw": None,
    }])
    con.execute("INSERT INTO odds_snapshot SELECT * FROM snap")


def resoudre_resultat(con: duckdb.DuckDBPyConnection, bet_id: int,
                      resultat: str) -> float:
    """WIN / LOSE / VOID -> met à jour `result` et calcule `pnl_units`."""
    resultat = resultat.strip().upper()
    if resultat not in ("WIN", "LOSE", "VOID"):
        raise ValueError("resultat doit être WIN, LOSE ou VOID.")
    r = con.execute("SELECT odds_taken, stake_units FROM bet WHERE bet_id = ?",
                    [bet_id]).fetchone()
    if not r:
        raise ValueError(f"bet_id={bet_id} introuvable.")
    odds_taken, stake = r
    pnl = ({"WIN": stake * (odds_taken - 1.0), "LOSE": -stake, "VOID": 0.0}
           [resultat])
    con.execute("UPDATE bet SET result = ?, pnl_units = ? WHERE bet_id = ?",
               [resultat, pnl, bet_id])
    return pnl


def etat_mesure(con: duckdb.DuckDBPyConnection) -> dict:
    """Progression vers les seuils de décision de §4-§5 — lecture, rien n'agit.

    Les paris hors protocole (marqueur dans `notes`) n'entrent dans aucun
    compte du protocole ; leur bilan est donné à part (`*_hors_protocole`)."""
    tous = con.execute("SELECT * FROM bet").df()
    hors = tous["notes"].fillna("").str.contains(MARQUEUR_HORS_PROTOCOLE, regex=False)
    df = tous[~hors]
    out: dict = {"n_total": len(tous)}
    h = tous[hors]
    h_res = h[h["result"].notna()]
    out["n_hors_protocole"] = len(h)
    out["n_hors_protocole_resolus"] = len(h_res)
    out["pnl_hors_protocole_units"] = float(h_res["pnl_units"].sum()) if len(h_res) else 0.0
    for label, sous in (("papier", df[df["is_paper"]]),
                        ("reel", df[~df["is_paper"]])):
        clos = sous[sous["odds_closing"].notna()]
        resolus = sous[sous["result"].notna()]
        out[f"n_{label}"] = len(sous)
        out[f"n_{label}_avec_clv"] = len(clos)
        if len(clos):
            clv_pct = (clos["odds_taken"] / clos["odds_closing"] - 1.0) * 100.0
            out[f"clv_moyen_{label}_pct"] = float(clv_pct.mean())
        else:
            out[f"clv_moyen_{label}_pct"] = None
        out[f"n_{label}_resolus"] = len(resolus)
        out[f"pnl_{label}_units"] = float(resolus["pnl_units"].sum()) if len(resolus) else 0.0
        # Amendement du 03/10/2026 : un pari remboursé (VOID, joueur absent)
        # ne compte ni vers les 200 / 300 paris ni dans le test d'arrêt.
        comptes = resolus[resolus["result"].isin(["WIN", "LOSE"])
                          & resolus["p_model"].notna()]
        out[f"n_{label}_compte_protocole"] = len(comptes)
        out[f"arret_{label}"] = (
            CAL.test_arret(comptes["p_model"].to_numpy(),
                           (comptes["result"] == "WIN").to_numpy())
            if len(comptes) else None)

    # Repères du protocole gelé (docs/PRE_REGISTRATION_NBA.md §4-§5), en LECTURE
    # seule : ce module ne déclenche jamais automatiquement un arrêt, il donne
    # juste où on en est par rapport aux seuils écrits.
    out["seuil_decision_papier"] = 200
    out["seuil_revue_reel_1"] = 300
    out["seuil_revue_reel_2"] = 500
    out["seuil_drawdown_units"] = -40.0
    if len(df[~df["is_paper"]]):
        cum = df[~df["is_paper"]].sort_values("placed_at")["pnl_units"].fillna(0).cumsum()
        pic = cum.cummax()
        out["drawdown_actuel_units"] = float((cum - pic).min()) if len(cum) else 0.0
    else:
        out["drawdown_actuel_units"] = 0.0
    return out

"""Validation du journal de paris (`journal.py`), sur vérité connue.

Le journal confronte un pari à `docs/PRE_REGISTRATION_NBA.md` §2 AVANT le
coup d'envoi, avec le P(DD) de la liste pré-match qui l'a déclenché (ligne de
`slate_prediction`), jamais un modèle recalculé après coup (audit 2026-10, C5).

Questions :
1. `resoudre_joueur` retrouve-t-il un joueur par id, par nom exact, et
   refuse-t-il un nom inconnu ou ambigu plutôt que de deviner ?
2. Avant le match (aucun box score du soir en base), `evaluer_pari`
   conclut-il, avec EXACTEMENT le P(DD) de la liste pré-match ?
3. Refuse-t-il de conclure quand une donnée manque ou est périmée : aucun
   rapport d'absence publié avant le pari, aucune ligne de liste, liste
   calculée après le pari, statut du joueur changé depuis la liste ? Une
   version du rapport publiée APRÈS le pari est-elle ignorée (heure de l'Est
   du rapport contre heure locale du pari) ?
4. Les cinq conditions de §2 sont-elles évaluées correctement, dans les deux
   sens (pari qui passe, pari hors segment) ?
5. `enregistrer_pari` refuse-t-il d'écrire un pari hors-régle sans motif
   explicite, et l'écrit-il quand même avec `hors_regle` + motif ?
6. `cloture` / `resultat` / `etat_mesure` calculent-ils juste (CLV, pnl,
   drawdown) sur des chiffres connus par construction ?
7. Falsifier l'avenir change-t-il la décision prise sur une date passée ?
   (il ne doit pas — même discipline que `test_pipeline_synthetic.py`)

Aucun accès réseau, aucune écriture dans data/<ligue>/ddvalue.duckdb : tout tourne
sur une connexion DuckDB en mémoire.
"""

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, journal, pipeline
from ddvalue.pricing import value as V

N_EQUIPES = 6
N_JOUEURS = 8
N_MATCHS = 50
DEBUT = pd.Timestamp("2024-10-15")
COBAYE = (0, 0)     # (team, player) -> 'big', minutes ~26, dans le segment
BANC = (0, 1)       # bench player -> minutes ~8, hors segment quel que soit l'archétype
N_SIMS_TEST = 4000   # comme les autres tests : suffisant pour la vérité, rapide


def check(label, cond):
    print(f"  [{'OK' if cond else 'FAIL'}] {label}")
    assert cond, label


def simuler(seed: int = 71) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    base_min = {(t, p): float(rng.uniform(12, 30))
               for t in range(N_EQUIPES) for p in range(N_JOUEURS)}
    sigma_min = {(t, p): 6.0 for t in range(N_EQUIPES) for p in range(N_JOUEURS)}
    taux = {(t, p): {"pts": rng.uniform(.10, .22), "reb": rng.uniform(.04, .12),
                    "ast": rng.uniform(.02, .08)}
           for t in range(N_EQUIPES) for p in range(N_JOUEURS)}
    # Le cobaye : archétype 'big' sans ambiguïté (reb36 très haut, ast36
    # quasi nul), minutes stables au centre du segment gelé [20, 34].
    base_min[COBAYE] = 26.0
    sigma_min[COBAYE] = 3.0
    taux[COBAYE] = {"pts": 0.12, "reb": 0.18, "ast": 0.01}
    # Le joueur de banc : hors segment par les MINUTES, quel que soit son
    # archétype — sert de témoin négatif pour la condition 1 de §2.
    base_min[BANC] = 8.0
    sigma_min[BANC] = 2.0

    pl, te = [], []
    for si, saison in enumerate(("S1", "S2")):
        jour = DEBUT + pd.Timedelta(days=400 * si)
        for g in range(N_MATCHS):
            jour += pd.Timedelta(days=2)
            for m in range(N_EQUIPES // 2):
                a, b = 2 * m, 2 * m + 1
                gid = f"{saison}-{g}-{m}"
                for t, opp in ((a, b), (b, a)):
                    te.append({"season": saison, "season_type": "RS",
                              "game_id": gid, "game_date": jour, "team_id": t,
                              "team_abbr": f"T{t}", "opp_abbr": f"T{opp}",
                              "minutes": 240.0,
                              "fga": float(rng.integers(80, 95)),
                              "fta": float(rng.integers(15, 30)),
                              "tov": float(rng.integers(8, 20)),
                              "oreb": float(rng.integers(6, 15)),
                              "reb": float(rng.integers(38, 52))})
                    for p in range(N_JOUEURS):
                        if (t, p) not in (COBAYE, BANC) and rng.uniform() < 0.10:
                            continue          # DNP occasionnel, sauf nos deux témoins
                        mn = float(np.clip(
                            rng.normal(base_min[(t, p)], sigma_min[(t, p)]), 0, 44))
                        poss = 100.0 * mn / 48.0
                        pl.append({
                            "season": saison, "season_type": "RS",
                            "game_id": gid, "game_date": jour,
                            "player_id": t * 100 + p, "player_name": f"J{t}_{p}",
                            "team_id": t, "team_abbr": f"T{t}", "opp_abbr": f"T{opp}",
                            "minutes": mn,
                            **{c: float(rng.poisson(taux[(t, p)][c] * poss))
                               for c in config.CATEGORIES},
                        })
    return pd.DataFrame(pl), pd.DataFrame(te)


def _inserer(con: duckdb.DuckDBPyConnection, table: str, df: pd.DataFrame) -> None:
    if df.empty:
        return
    cols = list(df.columns)
    con.register("_tmp", df)
    con.execute(f"INSERT INTO {table} ({', '.join(cols)}) "
               f"SELECT {', '.join(cols)} FROM _tmp")
    con.unregister("_tmp")


def construire_base(pg: pd.DataFrame, tg: pd.DataFrame,
                    avail: pd.DataFrame | None = None) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.execute(config.SCHEMA_PATH.read_text(encoding="utf-8"))
    _inserer(con, "player_game", pg)
    _inserer(con, "team_game", tg)
    if avail is not None and not avail.empty:
        _inserer(con, "player_availability", avail)
    return con


def ecrire_liste(con: duckdb.DuckDBPyConnection, pg: pd.DataFrame,
                 tg: pd.DataFrame, date: pd.Timestamp, rapport: pd.DataFrame | None,
                 predicted_at: pd.Timestamp) -> pd.DataFrame:
    """Ce que `run_slate_pregame.py` écrit dans `slate_prediction` (colonnes
    lues par le journal). Roster et affiches pris dans le box score du soir —
    triche autorisée pour le test seulement : en production, la carte."""
    roster = pg.loc[pg["game_date"] == date, ["player_id", "team_id"]].drop_duplicates()
    m = tg.loc[tg["game_date"] == date, ["game_id", "team_id"]]
    m = m.merge(m, on="game_id")
    m = m[m["team_id_x"] != m["team_id_y"]]
    slate = pipeline.predict_pregame_slate(
        pg, tg, date, roster, list(zip(m["team_id_x"], m["team_id_y"])),
        season="S2", n_sims=N_SIMS_TEST, availability=rapport)
    log = slate.assign(slate_date=date.date(), predicted_at=predicted_at,
                       model_version="test")
    _inserer(con, "slate_prediction", log[[
        "slate_date", "player_id", "team_id", "opp_team_id", "archetype",
        "status", "p_joue", "minutes_prevues", "p_dd", "p_dd_joue",
        "model_version", "predicted_at"]])
    return slate


def main() -> None:
    pg, tg = simuler()
    dates_s2 = sorted(pg.loc[pg["season"] == "S2", "game_date"].unique())
    date = pd.Timestamp(dates_s2[len(dates_s2) // 2])
    avant = pg["game_date"] < date
    pg_avant, tg_avant = pg[avant], tg[tg["game_date"] < date]
    print(f"{len(pg)} lignes joueur-match, {len(tg)} lignes équipe-match, "
         f"soirée du {date.date()} (hiver : Paris = heure de l'Est + 6 h)")

    # Horloges : le rapport est horodaté en heure de l'Est (sa propre
    # version), la liste et le pari en heure locale (Paris).
    def heure_est(h, m=0):
        return date + pd.Timedelta(hours=h, minutes=m)

    def heure_paris(h, m=0):
        return date + pd.Timedelta(hours=h, minutes=m)

    cobaye = COBAYE[0] * 100 + COBAYE[1]
    v17h = pd.DataFrame({
        "game_date": [date], "captured_at": [heure_est(17)], "source": ["manuel"],
        "team_abbr": ["T2"], "player_name": ["J2_3"], "player_id": [203],
        "status": ["QUESTIONABLE"],
    })
    # Version publiée à 18h30 ET : le cobaye passe OUT -- APRÈS le pari de
    # 23h30 à Paris (17h30 ET), avant celui de 0h45 (18h45 ET).
    v18h30 = pd.DataFrame({
        "game_date": [date], "captured_at": [heure_est(18, 30)], "source": ["manuel"],
        "team_abbr": ["T0"], "player_name": ["J0_0"], "player_id": [cobaye],
        "status": ["OUT"],
    })
    liste_a = heure_paris(23)          # liste calculée à 23h00 Paris = 17h00 ET
    pari_a = heure_paris(23, 30)       # pari à 23h30 Paris = 17h30 ET

    con = construire_base(pg_avant, tg_avant, v17h)
    slate = ecrire_liste(con, pg, tg, date, v17h, liste_a)

    print("\n### 1. resoudre_joueur")
    pid, nom = journal.resoudre_joueur(con, "J0_0")
    check("nom exact -> bon player_id", pid == cobaye)
    pid2, _ = journal.resoudre_joueur(con, str(pid))
    check("player_id numérique -> même joueur", pid2 == pid)
    pid3, _ = journal.resoudre_joueur(con, "j0_0")
    check("insensible à la casse", pid3 == pid)
    try:
        journal.resoudre_joueur(con, "Nom Totalement Inconnu Xyz")
        check("nom inconnu -> ResolutionError", False)
    except journal.ResolutionError:
        check("nom inconnu -> ResolutionError", True)
    try:
        journal.resoudre_joueur(con, "J0_")
        check("nom ambigu -> ResolutionError", False)
    except journal.ResolutionError:
        check("nom ambigu -> ResolutionError", True)

    print("\n### 2. Avant le match : le P(DD) de la liste, au bit près")
    check("aucun box score du soir en base",
          con.execute("SELECT COUNT(*) FROM team_game WHERE game_date = ?",
                      [date]).fetchone()[0] == 0)
    v0, pid_cobaye, gref = journal.evaluer_pari(
        con, joueur="J0_0", date=date, cote_oui=2.5, placed_at=pari_a)
    ligne = slate.set_index("player_id").loc[cobaye]
    print(f"  cobaye : p_model={v0.p_model:.4f}, liste={ligne['p_dd']:.4f}, "
          f"game_ref={gref}")
    check("le pari s'évalue avant le match", v0.donnees_ok is True)
    check("p_model = P(DD | joue) de la liste pré-match, au bit près",
          v0.p_model == float(ligne["p_dd_joue"]))

    # Amendement du 03/10/2026 : pari remboursé si non-partant -> p_model est
    # P(DD | joue). J2_3 est QUESTIONABLE au rapport de 17h : P(DD | joue)
    # diffère de P(DD) ; le journal doit lire la première.
    l_q = slate.set_index("player_id").loc[203]
    v_q, _, _ = journal.evaluer_pari(
        con, joueur="J2_3", date=date, cote_oui=2.5, placed_at=pari_a)
    print(f"  QUESTIONABLE : P(DD)={l_q['p_dd']:.4f}, P(DD|joue)={l_q['p_dd_joue']:.4f}, "
          f"p_model={v_q.p_model:.4f}")
    check("QUESTIONABLE : P(DD | joue) > P(DD) dans la liste",
          float(l_q["p_dd_joue"]) > float(l_q["p_dd"]))
    check("QUESTIONABLE : p_model = P(DD | joue), au bit près",
          v_q.p_model == float(l_q["p_dd_joue"]))
    con.execute("UPDATE slate_prediction SET p_dd_joue = NULL WHERE player_id = 203")
    v_q_ancienne, _, _ = journal.evaluer_pari(
        con, joueur="J2_3", date=date, cote_oui=2.5, placed_at=pari_a)
    check("liste antérieure au 03/10 (sans colonne) : p_model = P(DD) / P(joue)",
          abs(v_q_ancienne.p_model - float(l_q["p_dd"]) / float(l_q["p_joue"])) < 1e-12)
    con.execute("UPDATE slate_prediction SET p_dd_joue = ? WHERE player_id = 203",
                [float(l_q["p_dd_joue"])])
    check("archétype et minutes prévues = ceux de la liste",
          v0.archetype == ligne["archetype"]
          and v0.minutes_prevues == float(ligne["minutes_prevues"]))
    check("game_ref = identifiant pré-match du pipeline",
          gref == pipeline.pregame_game_id(date, ligne["team_id"], ligne["opp_team_id"]))
    check("version du modèle = celle de la liste", v0.model_version == "test")

    print("\n### 3. Données manquantes ou périmées : refus de conclure")
    con_x = construire_base(pg_avant, tg_avant, None)
    ecrire_liste(con_x, pg, tg, date, None, liste_a)
    v, _, _ = journal.evaluer_pari(con_x, joueur="J0_0", date=date, cote_oui=2.5,
                                   placed_at=pari_a)
    check("sans rapport d'absence : refus, raison « rapport »",
          v.donnees_ok is False and v.toutes_ok is False
          and any("rapport" in r for r in v.raisons_echec))
    con_x.close()

    con_x = construire_base(pg_avant, tg_avant, v17h)
    v, _, gref_x = journal.evaluer_pari(con_x, joueur="J0_0", date=date, cote_oui=2.5,
                                        placed_at=pari_a)
    check("sans liste pré-match : refus, raison « liste »",
          v.donnees_ok is False and any("liste" in r for r in v.raisons_echec)
          and gref_x is None)
    con_x.close()

    v, _, _ = journal.evaluer_pari(con, joueur="J0_0", date=date, cote_oui=2.5,
                                   placed_at=heure_paris(22, 50))
    check("liste calculée après le pari : refus",
          v.donnees_ok is False and any("après le pari" in r for r in v.raisons_echec))

    con_v2 = construire_base(pg_avant, tg_avant, pd.concat([v17h, v18h30]))
    ecrire_liste(con_v2, pg, tg, date, v17h, liste_a)
    v, _, _ = journal.evaluer_pari(con_v2, joueur="J0_0", date=date, cote_oui=2.5,
                                   placed_at=pari_a)
    check("version du rapport publiée APRÈS le pari (18h30 ET > 17h30 ET) ignorée",
          v.donnees_ok is True and v.p_model == v0.p_model)
    v, _, _ = journal.evaluer_pari(con_v2, joueur="J0_0", date=date, cote_oui=2.5,
                                   placed_at=heure_paris(24, 45))
    print(f"  pari à 0h45 Paris : {v.raisons_echec}")
    check("statut changé depuis la liste (OUT à 18h30 ET, pari à 18h45 ET) : refus",
          v.donnees_ok is False and any("statut" in r for r in v.raisons_echec))
    con_v2.close()

    print("\n### 4. Les cinq conditions de §2, dans les deux sens")
    print(f"  cobaye : archétype={v0.archetype}, minutes_prevues="
         f"{v0.minutes_prevues:.1f}, p_model={v0.p_model:.3f}")
    check("le cobaye est classé 'big' par construction", v0.archetype == "big")
    check("les minutes prévues sont dans le segment gelé [20,34]",
         journal.SEGMENT_MIN_MINUTES <= v0.minutes_prevues <= journal.SEGMENT_MAX_MINUTES)
    check("segment_ok est vrai pour le cobaye", v0.segment_ok is True)

    v_banc, _, _ = journal.evaluer_pari(
        con, joueur="J0_1", date=date, cote_oui=2.5, placed_at=pari_a)
    print(f"  banc : archétype={v_banc.archetype}, minutes_prevues="
         f"{v_banc.minutes_prevues:.1f}")
    check("le joueur de banc a des minutes hors segment",
         not (journal.SEGMENT_MIN_MINUTES <= v_banc.minutes_prevues
              <= journal.SEGMENT_MAX_MINUTES))
    check("segment_ok est faux pour le joueur de banc", v_banc.segment_ok is False)
    check("toutes_ok est faux pour le joueur de banc", v_banc.toutes_ok is False)
    check("la raison mentionne le segment",
         any("segment" in r for r in v_banc.raisons_echec))

    # Amendement du 01/10/2026 (§9) : un seul prix, p_model − 1/cote ≥ 2 pt.
    seuil = V.cote_mini_prix_unique(v0.p_model)
    check("une cote seuil existe à ce p_model (sinon reconstruire le scénario)",
         seuil is not None)
    check("le seuil vaut 1/(p_model − 0,02)",
         abs(seuil - 1.0 / (v0.p_model - config.VALUE_THRESHOLD_PP / 100.0)) < 1e-12)
    cote_oui_pass = seuil * 1.05
    v_pass, _, _ = journal.evaluer_pari(
        con, joueur="J0_0", date=date, cote_oui=cote_oui_pass, placed_at=pari_a)
    print(f"  scénario PASS : cote={cote_oui_pass:.2f} (seuil {seuil:.2f}) "
         f"-> edge={v_pass.edge_pp:+.2f}pt, EV={v_pass.ev_per_unit:+.3f}, "
         f"toutes_ok={v_pass.toutes_ok}")
    check("la cote au-dessus du seuil déclenche value", v_pass.toutes_ok is True)
    check("l'edge est mesuré contre 1/cote brute, sans dévigage",
         abs(v_pass.edge_pp - (v_pass.p_model - 1.0 / cote_oui_pass) * 100.0) < 1e-9
         and abs(v_pass.p_implicite - 1.0 / cote_oui_pass) < 1e-12)

    # Juste sous le seuil : espérance encore positive, edge < 2 pt. C'est le
    # seuil de 2 pt qui doit refuser, pas l'espérance (l'ancienne règle via
    # min_odds_for_value aurait accepté ce pari).
    cote_oui_fail = seuil * 0.99
    v_fail, _, _ = journal.evaluer_pari(
        con, joueur="J0_0", date=date, cote_oui=cote_oui_fail, placed_at=pari_a)
    print(f"  scénario FAIL : cote={cote_oui_fail:.2f} (seuil {seuil:.2f}) "
         f"-> edge={v_fail.edge_pp:+.2f}pt, EV={v_fail.ev_per_unit:+.3f}, "
         f"toutes_ok={v_fail.toutes_ok}")
    check("juste sous le seuil : EV positive mais edge < 2 pt, pas value",
         v_fail.ev_ok and not v_fail.edge_ok and v_fail.toutes_ok is False)

    print("\n### 5. enregistrer_pari respecte le garde-fou hors-règle")
    bet_id_pass, verif_pass = journal.enregistrer_pari(
        con, joueur="J0_0", date=date, book="winamax", cote_oui=cote_oui_pass,
        is_paper=True, placed_at=pari_a)
    check("un pari qui passe s'enregistre sans erreur", bet_id_pass >= 1)
    check("son verdict est bien 'value'", verif_pass.toutes_ok is True)
    ecrit = con.execute("SELECT game_ref, p_model, model_version FROM bet "
                        "WHERE bet_id = ?", [bet_id_pass]).fetchone()
    check("le pari porte le game_ref pré-match, le p_model et la version de la liste",
          ecrit[0] == gref and ecrit[1] == v0.p_model and ecrit[2] == "test")

    try:
        journal.enregistrer_pari(
            con, joueur="J0_0", date=date, book="winamax", cote_oui=cote_oui_fail,
            is_paper=True, placed_at=pari_a)
        check("un pari hors protocole sans hors_regle est refusé", False)
    except ValueError:
        check("un pari hors protocole sans hors_regle est refusé", True)

    try:
        journal.enregistrer_pari(
            con, joueur="J0_0", date=date, book="winamax", cote_oui=cote_oui_fail,
            is_paper=True, hors_regle=True, placed_at=pari_a)
        check("hors_regle sans motif est refusé", False)
    except ValueError:
        check("hors_regle sans motif est refusé", True)

    bet_id_hr, verif_hr = journal.enregistrer_pari(
        con, joueur="J0_0", date=date, book="winamax", cote_oui=cote_oui_fail,
        is_paper=True, hors_regle=True,
        motif="test synthétique", placed_at=pari_a)
    check("hors_regle + motif s'enregistre", bet_id_hr == bet_id_pass + 1)
    notes = con.execute("SELECT notes FROM bet WHERE bet_id = ?",
                        [bet_id_hr]).fetchone()[0]
    check("les notes tracent le hors-protocole et le motif",
         "HORS PROTOCOLE" in notes and "test synthétique" in notes)

    print("\n### 5 bis. Opérateur hors §1 (bet365) : hors règle seulement")
    try:
        journal.enregistrer_pari(
            con, joueur="J0_0", date=date, book="bet365", cote_oui=cote_oui_pass,
            is_paper=True, placed_at=pari_a)
        check("bet365 sans hors_regle est refusé, même sur un pari value", False)
    except ValueError:
        check("bet365 sans hors_regle est refusé, même sur un pari value", True)
    try:
        journal.enregistrer_pari(
            con, joueur="J0_0", date=date, book="pmu", cote_oui=cote_oui_pass,
            is_paper=True, hors_regle=True, motif="x", placed_at=pari_a)
        check("opérateur inconnu refusé, même hors règle", False)
    except ValueError:
        check("opérateur inconnu refusé, même hors règle", True)
    bet_id_365, verif_365 = journal.enregistrer_pari(
        con, joueur="J0_0", date=date, book="bet365", cote_oui=cote_oui_pass,
        is_paper=True, hors_regle=True, motif="repérage manuel", placed_at=pari_a)
    notes_365 = con.execute("SELECT notes FROM bet WHERE bet_id = ?", [bet_id_365]).fetchone()[0]
    check("bet365 hors règle : conditions §2 remplies, mais marqué HORS PROTOCOLE",
          verif_365.toutes_ok and "HORS PROTOCOLE" in notes_365 and "bet365" in notes_365)

    print("\n### 6. cloture / resultat / etat_mesure sur chiffres connus")
    n_snap_avant = con.execute("SELECT COUNT(*) FROM odds_snapshot").fetchone()[0]
    cote_cloture = cote_oui_pass * 0.9   # la cote a baissé -> CLV positif
    journal.cloturer_pari(con, bet_id_pass, cote_cloture)
    n_snap_apres = con.execute("SELECT COUNT(*) FROM odds_snapshot").fetchone()[0]
    check("la clôture ajoute exactement une ligne odds_snapshot",
         n_snap_apres == n_snap_avant + 1)
    odds_closing = con.execute(
        "SELECT odds_closing FROM bet WHERE bet_id = ?", [bet_id_pass]).fetchone()[0]
    check("odds_closing est bien enregistrée", abs(odds_closing - cote_cloture) < 1e-9)
    clv_attendu = (cote_oui_pass / cote_cloture - 1.0) * 100.0
    clv_mesure = con.execute(
        "SELECT clv_pct FROM bet_clv WHERE bet_id = ?", [bet_id_pass]).fetchone()[0]
    check(f"le CLV de la vue bet_clv est juste ({clv_mesure * 100:.2f} % attendu "
         f"{clv_attendu:.2f} %)", abs(clv_mesure * 100 - clv_attendu) < 1e-6)

    stake = 1.0
    pnl_win = journal.resoudre_resultat(con, bet_id_pass, "WIN")
    check("pnl WIN = stake * (cote - 1)",
         abs(pnl_win - stake * (cote_oui_pass - 1.0)) < 1e-9)
    pnl_lose = journal.resoudre_resultat(con, bet_id_hr, "LOSE")
    check("pnl LOSE = -stake", abs(pnl_lose - (-stake)) < 1e-9)
    journal.resoudre_resultat(con, bet_id_365, "WIN")

    bet_id_void, _ = journal.enregistrer_pari(
        con, joueur="J0_0", date=date, book="unibet", cote_oui=cote_oui_pass,
        is_paper=False, placed_at=pari_a)
    pnl_void = journal.resoudre_resultat(con, bet_id_void, "VOID")
    check("pnl VOID = 0", pnl_void == 0.0)

    etat = journal.etat_mesure(con)
    check("n_total compte tous les paris, hors protocole compris", etat["n_total"] == 4)
    check("n_papier ne compte que le pari papier du protocole", etat["n_papier"] == 1)
    check("les 2 paris hors protocole sont comptés à part",
          etat["n_hors_protocole"] == 2 and etat["n_hors_protocole_resolus"] == 2)
    check("P&L hors protocole = LOSE (−1) + WIN bet365 (cote − 1)",
          abs(etat["pnl_hors_protocole_units"] - (cote_oui_pass - 2.0)) < 1e-9)
    check("n_reel compte le pari réel", etat["n_reel"] == 1)
    check("n_papier_resolus : le seul WIN du protocole", etat["n_papier_resolus"] == 1
          and abs(etat["pnl_papier_units"] - (cote_oui_pass - 1.0)) < 1e-9)
    check("pnl_reel reflète le VOID", etat["pnl_reel_units"] == 0.0)
    # Amendement du 03/10/2026 : le VOID ne compte pas pour le protocole.
    check("compte protocole papier : le pari hors règle (LOSE) est exclu",
          etat["n_papier_compte_protocole"] == 1)
    check("compte protocole réel : le VOID est exclu", etat["n_reel_compte_protocole"] == 0
          and etat["arret_reel"] is None)
    pm = con.execute("SELECT p_model, result FROM bet WHERE is_paper AND result "
                     "IN ('WIN', 'LOSE') AND coalesce(notes, '') NOT LIKE '%HORS PROTOCOLE%' "
                     "ORDER BY bet_id").df()
    y = (pm["result"] == "WIN").astype(float).to_numpy()
    p = pm["p_model"].to_numpy()
    z_main = float((y - p).sum() / np.sqrt((p * (1 - p)).sum()))
    check("z du test d'arrêt = Σ(y − p)/√Σp(1 − p), écrit à la main",
          abs(etat["arret_papier"]["z"] - z_main) < 1e-12)
    print(f"  état : {etat}")

    print("\n### 7. Falsifier l'avenir ne change pas la décision")
    pg_faux = pg.copy()
    tg_faux = tg.copy()
    fut_pg = pg_faux["game_date"] > date
    fut_tg = tg_faux["game_date"] > date
    for c in config.CATEGORIES:
        pg_faux.loc[fut_pg, c] = pg_faux.loc[fut_pg, c] * 5.0 + 20.0
    pg_faux.loc[fut_pg, "minutes"] = np.clip(
        pg_faux.loc[fut_pg, "minutes"] * 0.2, 0, 48)
    tg_faux.loc[fut_tg, "fga"] = tg_faux.loc[fut_tg, "fga"] * 1.7

    con_faux = construire_base(pg_faux[pg_faux["game_date"] < date],
                               tg_faux[tg_faux["game_date"] < date], v17h)
    ecrire_liste(con_faux, pg_faux, tg_faux, date, v17h, liste_a)
    v_faux, _, _ = journal.evaluer_pari(
        con_faux, joueur="J0_0", date=date, cote_oui=cote_oui_pass, placed_at=pari_a)
    ecart = abs(v_faux.p_model - v0.p_model)
    print(f"  écart de p_model après falsification du futur : {ecart:.10f}")
    check(f"aucune fuite temporelle sur p_model ({ecart:.2e})", ecart < 1e-9)
    check("le verdict de value est inchangé", v_faux.toutes_ok == v_pass.toutes_ok)
    con_faux.close()

    con.close()
    print("\nTous les tests sont passés.")


if __name__ == "__main__":
    main()

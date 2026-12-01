"""M1 — backtest du chemin PRÉ-MATCH sur une saison tenue à l'écart.

    DDVALUE_LEAGUE=nba python scripts/run_pregame_backtest.py
    DDVALUE_LEAGUE=nba python scripts/run_pregame_backtest.py --n-sims 5000 --limite 10

POURQUOI (audit 2026-10, C1, C2, C3, C7). Le chemin opérationnel
(`pipeline.predict_pregame_slate`, appelé par `run_slate_pregame.py`) tourne
en NBA avec des paramètres de forme récente (`FORM_*`) hérités de la WNBA et
jamais mesurés en NBA. En synthétique, ce bruit fabrique de faux edges que la
règle `P − 1/cote ≥ 2 pt` sélectionne. Cette mesure dit si c'est le cas sur
la vraie saison NBA.

PROTOCOLE, FIXÉ AVANT LANCEMENT (`docs/AUDIT_2026-10.md` §3, M1) :
- saison de test `config.MINUTES_TEST_SEASON` (2025-26) ; chaque soirée
  appelle `predict_pregame_slate`, qui tronque lui-même à `< date` ; les priors
  ne voient que les saisons antérieures ;
- roster = joueurs présents au box score du soir (biais assumé : la
  composition est connue, comme dans `predict_slate`) ; pas de rapport
  d'absence : sur des joueurs qui ont joué, P(DD | joue) n'en dépend pas
  (amendement du 03/10/2026), la variante « avec rapport » de l'audit
  donnerait les mêmes chiffres ;
- deux bras : (a) profil tel quel ; (b) `FORM_*` neutralisés sur la mémoire
  longue du chemin `walk_forward` NBA (demi-vie 15, prior 10 matchs, taux
  quasi cumulés, pas d'élargissement de sigma par la présence) ;
- population : segment gelé (archétype de N−1 = big, minutes prévues dans
  [20, 34]), découpé en matchs d'équipe 1-15 et reste ;
- D1 : sur le segment, matchs 1-15, bras (a) rejeté si `calibration_test`
  donne p < 0,05, ou si l'IC95 % par grappe joueur du biais moyen `P − y`
  exclut 0 avec |biais| ≥ 2 pt ;
- D2 : joueur-soirs du segment (a) où `P_a − P_b ≥ 2 pt` : si l'IC95 % par
  grappe de `moyenne(P_a) − moyenne(y)` exclut 0 et vaut au moins 2 pt, le
  signal de forme est du bruit ;
- décision : D1 ou D2 vrai -> bras (b) en production ; sinon `FORM_*`
  validés. Si (b) échoue aussi D1, le constat C7 se confirme : le dire, ne pas
  compenser par un réglage. Aucun balayage.

Lecture seule sur la base. Sorties : `reports/<ligue>/pregame_backtest_report.txt`
(versionné) et `pregame_backtest.csv` (gitignoré).
"""

from __future__ import annotations

import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, db, pipeline
from ddvalue.analysis import calibration as C
from ddvalue.possessions import pace as PACE

BRAS = {
    "a": {},                                      # profil tel quel
    "b": {"FORM_HALF_LIFE_SHORT": 15.0,           # = MINUTES_HALF_LIFE_GAMES NBA
          "FORM_SHORT_WEIGHT": 1.0,
          "FORM_PRIOR_WEIGHT_GAMES": 10.0,        # = MINUTES_PRIOR_WEIGHT_GAMES NBA
          "FORM_HALF_LIFE_RATES": 1e9,            # taux quasi cumulés (poids 1 à 1e-9 près)
          "FORM_PRESENCE_SIGMA_BOOST": 0.0},      # mécanisme WNBA, neutralisé
}
# Audit M5, étape 2 : production (= b depuis M1) + réallocation après absence
# déclarée. Nourri par le rapport d'absence du soir (toutes versions du jour).
BRAS["r"] = {**BRAS["b"], "PREGAME_REALLOCATION": True}
MATCHS_DEBUT = 15          # « matchs d'équipe 1-15 » (audit M1)
SEUIL_BIAIS = 0.02         # 2 pt
N_BOOT = 2000


@contextmanager
def bras(params: dict):
    """Applique temporairement les paramètres d'un bras à `config`."""
    avant = {k: getattr(config, k) for k in params}
    try:
        for k, v in params.items():
            setattr(config, k, v)
        yield
    finally:
        for k, v in avant.items():
            setattr(config, k, v)


def biais_grappe(p: np.ndarray, y: np.ndarray, grappes: np.ndarray,
                 n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float, float]:
    """Biais moyen `P − y` et son IC95 % par bootstrap de grappes (joueur) :
    on retire des joueurs entiers, pas des lignes (stats-pieges.md)."""
    p, y, grappes = np.asarray(p, float), np.asarray(y, float), np.asarray(grappes)
    moy = float(np.mean(p - y))
    ids, inv = np.unique(grappes, return_inverse=True)
    s_resid = np.bincount(inv, weights=p - y)
    s_n = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    tirages = rng.integers(0, len(ids), (n_boot, len(ids)))
    boot = s_resid[tirages].sum(axis=1) / s_n[tirages].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return moy, float(lo), float(hi)


def dans_segment(d: pd.DataFrame) -> pd.Series:
    return ((d["archetype"] == config.SEGMENT_ARCHETYPE)
            & d["minutes_prevues"].between(config.SEGMENT_MIN_MINUTES,
                                           config.SEGMENT_MAX_MINUTES))


def decision(res: pd.DataFrame) -> dict:
    """Critères D1 / D2 sur le tableau long (une ligne par bras, joueur, soir)."""
    out: dict = {}
    for b in ("a", "b"):
        d = res[(res["bras"] == b) & dans_segment(res) & (res["game_idx"] < MATCHS_DEBUT)]
        if len(d) == 0:
            out[f"D1_{b}"] = None
            continue
        t = C.calibration_test(d["p"].to_numpy(), d["y"].to_numpy())
        m, lo, hi = biais_grappe(d["p"], d["y"], d["player_id"])
        exclut = lo > 0 or hi < 0
        out[f"D1_{b}"] = {"n": len(d), "ece": t.ece, "ece_null": t.ece_null_mean,
                          "p_value": t.p_value, "biais": m, "ic": (lo, hi),
                          "rejet": bool(t.p_value < 0.05
                                        or (exclut and abs(m) >= SEUIL_BIAIS))}
    a = res[res["bras"] == "a"].set_index(["date", "player_id"])
    bb = res[res["bras"] == "b"].set_index(["date", "player_id"])
    commun = a.join(bb[["p"]], rsuffix="_b", how="inner")
    sub = commun[dans_segment(commun) & (commun["p"] - commun["p_b"] >= SEUIL_BIAIS)]
    if len(sub):
        m, lo, hi = biais_grappe(sub["p"], sub["y"], sub.index.get_level_values("player_id"))
        out["D2"] = {"n": len(sub), "biais": m, "ic": (lo, hi),
                     "rejet": bool(lo > 0 and m >= SEUIL_BIAIS)}
    else:
        out["D2"] = {"n": 0, "biais": float("nan"), "ic": (float("nan"),) * 2,
                     "rejet": False}
    d1a = out["D1_a"]["rejet"] if out["D1_a"] else False
    out["bras_b_en_production"] = bool(d1a or out["D2"]["rejet"])
    return out


def soiree(pg: pd.DataFrame, tg: pd.DataFrame, date: pd.Timestamp, saison: str,
           idx_equipe: pd.DataFrame, n_sims: int,
           availability: pd.DataFrame | None = None) -> pd.DataFrame:
    """Une soirée de la saison de test, un bras (celui de `config` à l'appel)."""
    soir = pg[pg["game_date"] == date]
    roster = soir[["player_id", "team_id"]].drop_duplicates("player_id")
    m = tg.loc[tg["game_date"] == date, ["game_id", "team_id"]]
    m = m.merge(m, on="game_id")
    m = m[m["team_id_x"] != m["team_id_y"]]
    pred = pipeline.predict_pregame_slate(
        pg, tg, date, roster, list(zip(m["team_id_x"], m["team_id_y"])),
        season=saison, n_sims=n_sims, availability=availability)
    if pred.empty:
        return pred
    reel = soir.assign(y=(((soir["pts"] >= config.DD_THRESHOLD).astype(int)
                           + (soir["reb"] >= config.DD_THRESHOLD).astype(int)
                           + (soir["ast"] >= config.DD_THRESHOLD).astype(int)) >= 2)
                       .astype(float))[["player_id", "game_id", "team_id", "y"]]
    out = pred[["player_id", "archetype", "minutes_prevues", "p_dd_joue"]].merge(
        reel, on="player_id", how="inner").rename(columns={"p_dd_joue": "p"})
    out = out.merge(idx_equipe, on=["game_id", "team_id"], how="left")
    out["date"] = date
    return out


def backtest(pg: pd.DataFrame, tg: pd.DataFrame, saison: str, n_sims: int,
             dates: list | None = None, journal=print,
             bras_choisis: tuple = ("a", "b"),
             avail: pd.DataFrame | None = None) -> pd.DataFrame:
    idx_equipe = (PACE.team_game_index(tg)[["game_id", "team_id", "team_game_idx"]]
                  .rename(columns={"team_game_idx": "game_idx"}))
    if dates is None:
        dates = sorted(pg.loc[pg["season"] == saison, "game_date"].unique())
    morceaux = []
    for b in bras_choisis:
        params = BRAS[b]
        t0 = time.time()
        with bras(params):
            for i, date in enumerate(dates):
                av = (avail[avail["game_date"] == date]
                      if params.get("PREGAME_REALLOCATION") and avail is not None else None)
                r = soiree(pg, tg, pd.Timestamp(date), saison, idx_equipe, n_sims, av)
                if len(r):
                    morceaux.append(r.assign(bras=b))
                if (i + 1) % 20 == 0:
                    journal(f"  bras {b} : {i + 1}/{len(dates)} soirées "
                            f"({time.time() - t0:.0f} s)")
    return pd.concat(morceaux, ignore_index=True) if morceaux else pd.DataFrame()


def rapport(res: pd.DataFrame, dec: dict, saison: str, n_sims: int) -> str:
    def ligne_d1(b):
        d = dec[f"D1_{b}"]
        if not d:
            return f"  bras ({b}) : aucune ligne"
        return (f"  bras ({b}) : n = {d['n']}, ECE {d['ece']:.2f} pt (réf. nulle "
                f"{d['ece_null']:.2f}), p = {d['p_value']:.3f} ; biais P − y "
                f"{100*d['biais']:+.2f} pt, IC95 % grappe [{100*d['ic'][0]:+.2f} ; "
                f"{100*d['ic'][1]:+.2f}] -> {'REJET' if d['rejet'] else 'non rejeté'}")
    L = ["=" * 78, f"M1 — BACKTEST DU CHEMIN PRÉ-MATCH ({config.LEAGUE}, saison {saison})",
         "=" * 78, "",
         f"Monte-Carlo : {n_sims} tirages par soirée. Soirées : "
         f"{res['date'].nunique()}. Lignes : {len(res)} (deux bras).",
         "P = P(DD | joue), roster = joueurs présents au box score (biais assumé).",
         "Bras (b) : " + ", ".join(f"{k} = {v}" for k, v in BRAS['b'].items()), "",
         f"--- D1 : segment {config.SEGMENT_ARCHETYPE} {config.SEGMENT_MIN_MINUTES:.0f}-"
         f"{config.SEGMENT_MAX_MINUTES:.0f} min, matchs d'équipe 1-{MATCHS_DEBUT} ---",
         ligne_d1("a"), ligne_d1("b"), "",
         f"--- D2 : segment (a) où P_a − P_b ≥ {100*SEUIL_BIAIS:.0f} pt ---",
         (f"  n = {dec['D2']['n']}, moyenne(P_a) − moyenne(y) = "
          f"{100*dec['D2']['biais']:+.2f} pt, IC95 % grappe "
          f"[{100*dec['D2']['ic'][0]:+.2f} ; {100*dec['D2']['ic'][1]:+.2f}] -> "
          f"{'BRUIT' if dec['D2']['rejet'] else 'non concluant / signal'}"), "",
         "--- Pour information : reste de la saison (matchs 16+), segment ---"]
    for b in ("a", "b"):
        d = res[(res["bras"] == b) & dans_segment(res) & (res["game_idx"] >= MATCHS_DEBUT)]
        if len(d):
            t = C.calibration_test(d["p"].to_numpy(), d["y"].to_numpy())
            m, lo, hi = biais_grappe(d["p"], d["y"], d["player_id"])
            L.append(f"  bras ({b}) : n = {len(d)}, p = {t.p_value:.3f}, biais "
                     f"{100*m:+.2f} pt [{100*lo:+.2f} ; {100*hi:+.2f}]")
    L += ["", "=" * 78,
          "DÉCISION (critères fixés avant lancement, audit M1) : "
          + ("bras (b) EN PRODUCTION (FORM_* neutralisés pour la NBA)"
             if dec["bras_b_en_production"] else "FORM_* VALIDÉS pour la NBA"),
          "Réserve : AVAILABILITY_P_PLAY mesuré sur cette même saison (sans effet ici :",
          "P(DD | joue) n'en dépend pas). Roster connu d'avance : couverture surestimée.",
          "=" * 78]
    return "\n".join(L)


def main() -> None:
    for flux in (sys.stdout, sys.stderr):
        try:
            flux.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = sys.argv[1:]
    n_sims = int(args[args.index("--n-sims") + 1]) if "--n-sims" in args else config.JOINT_N_SIMS
    limite = int(args[args.index("--limite") + 1]) if "--limite" in args else None
    saison = config.MINUTES_TEST_SEASON

    con = db.connect(read_only=True)
    pg = con.execute("SELECT * FROM player_game WHERE season_type = 'RS'").df()
    tg = con.execute("SELECT * FROM team_game WHERE season_type = 'RS'").df()
    con.close()
    pg["game_date"] = pd.to_datetime(pg["game_date"])
    tg["game_date"] = pd.to_datetime(tg["game_date"])

    dates = sorted(pg.loc[pg["season"] == saison, "game_date"].unique())
    if limite:
        dates = dates[:limite]
    suffixe = "" if limite is None else f"_limite{limite}"
    # --tranche k/n : une soirée sur n à partir de la k-ième (calcul parallèle)
    if "--tranche" in args:
        k, n = map(int, args[args.index("--tranche") + 1].split("/"))
        dates = dates[k::n]
        suffixe += f"_t{k}"
    # --bras a|b : une seule variante, écrite à part (deux processus en
    # parallèle) ; --combiner : relit les deux et décide. Sans option : tout.
    if "--bras" in args:
        b = args[args.index("--bras") + 1]
        print(f"{len(dates)} soirées de {saison}, {n_sims} tirages, bras {b}", flush=True)
        avail = None
        if BRAS[b].get("PREGAME_REALLOCATION"):
            con = db.connect(read_only=True)
            avail = con.execute("SELECT game_date, player_id, status, captured_at "
                                "FROM player_availability WHERE player_id IS NOT NULL").df()
            con.close()
            avail["game_date"] = pd.to_datetime(avail["game_date"])
        res = backtest(pg, tg, saison, n_sims, dates,
                       journal=lambda m: print(m, flush=True), bras_choisis=(b,),
                       avail=avail)
        res.to_csv(config.REPORTS_DIR / f"pregame_backtest{suffixe}_bras_{b}.csv", index=False)
        print(f"bras {b} terminé : {len(res)} lignes", flush=True)
        return
    if "--combiner" in args:
        res = pd.concat([pd.read_csv(config.REPORTS_DIR / f"pregame_backtest{suffixe}_bras_{b}.csv",
                                     parse_dates=["date"], dtype={"game_id": str})
                         for b in ("a", "b")], ignore_index=True)
    else:
        print(f"{len(dates)} soirées de {saison}, {n_sims} tirages, bras {list(BRAS)}")
        res = backtest(pg, tg, saison, n_sims, dates)
    dec = decision(res)
    txt = rapport(res, dec, saison, n_sims)
    print(txt)
    res.to_csv(config.REPORTS_DIR / f"pregame_backtest{suffixe}.csv", index=False)
    (config.REPORTS_DIR / f"pregame_backtest_report{suffixe}.txt").write_text(
        txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

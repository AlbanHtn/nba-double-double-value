"""Comparateur de soirée : P(DD | joue) de l'algo face à l'historique du joueur.

    DDVALUE_LEAGUE=nba  python scripts/run_reference_slate.py 2026-10-21
    DDVALUE_LEAGUE=wnba python scripts/run_reference_slate.py 2026-08-16

DIAGNOSTIC SEULEMENT (DECISIONS 2026-10-11) : un écart signalé appelle un
audit du modèle (règle 3), jamais un pari en plus ou en moins
(`PRE_REGISTRATION_NBA.md` §6).

Entrées, toutes en lecture seule : la liste du soir (`slate_prediction`,
écrite par `run_slate_pregame.py`) et le rapport d'absence dans la base de
production ; l'historique dans `REFERENCE_DB_PATH`, complété par les saisons
de production absentes de la référence (saison en cours). Historique tronqué à
la veille : aucune fuite.

Référence : DD% historique pondéré par N(minutes prévues, σ de l'algo), la
seule comparable à P(DD | joue). Écart signalé si > REFERENCE_Z_ECART
erreurs-types avec n effectif >= REFERENCE_MIN_NEFF. Les stats par minute
supposent un rôle constant : un soir où un membre de la rotation est déclaré
absent, la base SOUS-ESTIME le joueur (c'est l'edge informationnel) — signalé.
Sortie : `reports/<ligue>/slate_reference_<date>.txt` (gitignoré).
"""

import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, db
from ddvalue.analysis import reference as RF
from ddvalue.minutes import reallocation as RA
from ddvalue.pricing import value as V

COLS = "season, player_id, player_name, team_id, game_id, game_date, minutes, pts, reb, ast, stl, blk"


def main() -> None:
    for flux in (sys.stdout, sys.stderr):
        try:
            flux.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    date = pd.Timestamp(sys.argv[1])
    saison = config.saison_de(date)

    con = db.connect(read_only=True)
    liste = con.execute("SELECT * FROM slate_prediction WHERE slate_date = ?",
                        [date.date()]).df()
    if liste.empty:
        con.close()
        raise SystemExit(f"Aucune liste pré-match pour le {date.date()} : lancer "
                         "run_slate_pregame.py d'abord.")
    prod = con.execute(f"SELECT {COLS} FROM player_game WHERE season_type = 'RS'").df()
    avail = con.execute("SELECT player_id, status, captured_at FROM player_availability "
                        "WHERE game_date = ? AND player_id IS NOT NULL", [date.date()]).df()
    con.close()
    ref = duckdb.connect(str(config.REFERENCE_DB_PATH), read_only=True)
    hist = ref.execute(f"SELECT {COLS} FROM player_game WHERE season_type = 'RS'").df()
    ref.close()
    hist = pd.concat([hist, prod[~prod["season"].isin(set(hist["season"]))]],
                     ignore_index=True)
    for d in (prod, hist):
        d["game_date"] = pd.to_datetime(d["game_date"])

    # Rotation déclarée absente ce soir, par équipe (pour l'alerte « rôle non constant »)
    equipes = sorted(set(liste["team_id"]))
    rot = RA.rotation_avant(prod, date, saison, equipes)
    av = avail.sort_values("captured_at").drop_duplicates("player_id", keep="last")
    declares = set(av.loc[av["status"].isin(config.REALLOC_STATUTS_ABSENTS), "player_id"]
                   .astype("int64"))
    noms = prod.drop_duplicates("player_id", keep="last").set_index("player_id")["player_name"]
    absents = {t: {noms.get(p, str(p)) for p in rot[t] if int(p) in declares} for t in equipes}

    ordre = sorted(set(config.REFERENCE_SEASONS) | set(config.SEASONS))
    res = RF.comparer_soiree(liste, hist, date, saison, ordre, absents)
    res["cote_mini"] = res["p_algo"].map(V.cote_mini_prix_unique)
    res["value"] = res["cote"].notna() & res["cote_mini"].notna() & (res["cote"] >= res["cote_mini"])
    res["seg"] = ((res["archetype"] == config.SEGMENT_ARCHETYPE)
                  & res["minutes"].between(config.SEGMENT_MIN_MINUTES, config.SEGMENT_MAX_MINUTES))
    res = res.sort_values("p_algo", ascending=False)

    L = ["=" * 118, f"COMPARATEUR HISTORIQUE — {date.date()} ({config.LEAGUE}, saison {saison})",
         "=" * 118,
         "DIAGNOSTIC SEULEMENT : un écart signalé appelle un audit du modèle, jamais un pari",
         "en plus ou en moins (pré-enregistrement §6).",
         f"P algo = P(DD | joue). Réf = DD% historique pondéré par N(min, σ), saison et N−1 "
         f"(poids {config.REFERENCE_DECAY:g}).",
         f"Signal ⚑ si |écart| > {config.REFERENCE_Z_ECART:g} se (fluctuation attendue si l'algo a raison) et n effectif >= "
         f"{config.REFERENCE_MIN_NEFF}. Fenêtre ±{config.REFERENCE_WINDOW_MIN:g} min et logit : "
         "minutes RÉALISÉES, non comparables directement.", "",
         f"  {'joueur':<22}{'seg':>4}{'min':>6}{'σ':>5}{'P algo':>8}{'réf':>7}{'n_eff':>7}"
         f"{'écart':>8}{'±2se':>7}{'':>3}{'fen.':>7}{'logit':>7}{'cote':>7}{'mini':>7}{'val':>5}",
         "  " + "-" * 116]
    f = lambda x, w=7, k=1: f"{100*x:{w}.{k}f}" if pd.notna(x) else f"{'—':>{w}}"
    for r in res.itertuples():
        L.append(f"  {str(r.joueur)[:21]:<22}{'✓' if r.seg else '':>4}{r.minutes:6.1f}{r.sigma:5.1f}"
                 f"{f(r.p_algo, 8)}{f(r.p_ref)}{r.n_eff:7.0f}{f(r.ecart, 8)}"
                 f"{f(config.REFERENCE_Z_ECART * r.se)}{'⚑' if r.signal else '':>3}"
                 f"{f(r.dd_fenetre)}{f(r.dd_logit)}"
                 f"{f'{r.cote:.2f}' if pd.notna(r.cote) else '—':>7}"
                 f"{f'{r.cote_mini:.2f}' if pd.notna(r.cote_mini) else '—':>7}"
                 f"{'OUI' if r.value else '':>5}")
        if r.alertes:
            L.append(f"      ⚠ {r.alertes}")
    n_sig = int(res["signal"].sum())
    L += ["", f"{n_sig} écart(s) signalé(s) sur {len(res)} joueurs. Valeurs en points de %, "
          "cote mini = règle actuelle 1/(P − 0,02).", "=" * 118]
    txt = "\n".join(L)
    print(txt)
    out = config.REPORTS_DIR / f"slate_reference_{date.date()}.txt"
    out.write_text(txt + "\n", encoding="utf-8")
    print(f"(écrit dans {out})")


if __name__ == "__main__":
    main()

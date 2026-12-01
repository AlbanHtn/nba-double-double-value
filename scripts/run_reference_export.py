"""Export CSV de la présaison pour lecture personnelle (DECISIONS 2026-10-12).

    DDVALUE_LEAGUE=nba python scripts/run_reference_fetch.py --presaison
    DDVALUE_LEAGUE=nba python scripts/run_reference_export.py

Deux fichiers dans `reports/<ligue>/` (gitignorés), séparateur « ; » et virgule
décimale pour Excel en français :
- `presaison_<saison>_joueurs.csv` : un joueur par ligne, moyennes de
  présaison, DD (définition officielle, avec STL et BLK), et la saison
  régulière précédente en regard ;
- `presaison_<saison>_matchs.csv` : les box scores de présaison, match par match.

AUCUN usage dans le modèle ni dans une décision de pari : minutes de présaison
non représentatives de la rotation (pré-enregistrement §1).
"""

import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config
from ddvalue.analysis import reference as RF

STATS = ["minutes", "pts", "reb", "ast", "stl", "blk"]


def resume(d, suffixe=""):
    g = d.groupby("player_id")
    out = g[STATS].mean().round(1)
    out.insert(0, "mj", g.size())
    out["dd"] = g["dd_off"].sum()
    out["dd_pct"] = (100 * g["dd_off"].mean()).round(0)
    return out.add_suffix(suffixe)


def main() -> None:
    for flux in (sys.stdout, sys.stderr):
        try:
            flux.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    saison = config.SEASONS[-1]
    code = config.REFERENCE_PRESEASON[0]
    prec = config.REFERENCE_SEASONS[-1]
    con = duckdb.connect(str(config.REFERENCE_DB_PATH), read_only=True)
    gl = con.execute("SELECT * FROM player_game WHERE (season = ? AND season_type = ?) "
                     "OR (season = ? AND season_type = 'RS')", [saison, code, prec]).df()
    con.close()
    nba = set(gl.loc[gl["season_type"] == "RS", "team_abbr"].dropna())   # pas d'équipe étrangère
    pre = RF.drapeaux_dd(gl[(gl["season_type"] == code) & gl["team_abbr"].isin(nba)])
    if pre.empty:
        raise SystemExit(f"Aucune présaison {saison} en base : lancer run_reference_fetch.py --presaison.")
    rs = RF.drapeaux_dd(gl[gl["season_type"] == "RS"])

    ident = (pre.sort_values("game_date").drop_duplicates("player_id", keep="last")
             .set_index("player_id")[["player_name", "team_abbr"]])
    tab = ident.join(resume(pre)).join(resume(rs, f"_{prec}"))
    tab = tab.sort_values(["dd", "reb", "pts"], ascending=False)

    opts = dict(sep=";", decimal=",", encoding="utf-8-sig")
    f_j = config.REPORTS_DIR / f"presaison_{saison}_joueurs.csv"
    tab.reset_index(drop=True).to_csv(f_j, index=False, **opts)
    cols = ["game_date", "player_name", "team_abbr", "opp_abbr"] + STATS + ["dd_off"]
    f_m = config.REPORTS_DIR / f"presaison_{saison}_matchs.csv"
    (pre.sort_values(["game_date", "team_abbr", "minutes"], ascending=[True, True, False])[cols]
     .rename(columns={"dd_off": "dd"}).to_csv(f_m, index=False, **opts))

    print(f"Présaison {saison} : {pre['game_id'].nunique()} matchs, {len(tab)} joueurs, "
          f"du {pre['game_date'].min().date()} au {pre['game_date'].max().date()}.")
    print("\nJoueurs avec au moins un DD en présaison :")
    vus = tab[tab["dd"] > 0][["player_name", "team_abbr", "mj", "minutes", "pts", "reb", "ast",
                              "dd", f"mj_{prec}", f"dd_pct_{prec}"]]
    print(vus.to_string(index=False))
    print(f"\n-> {f_j}\n-> {f_m}")


if __name__ == "__main__":
    main()

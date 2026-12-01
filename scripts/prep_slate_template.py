"""Gabarit de carte pré-match : le programme du soir + les candidates plausibles.

    python scripts/prep_slate_template.py               # ce soir (heure locale)
    python scripts/prep_slate_template.py 2026-08-09

Écrit un fichier au MÊME FORMAT que les cotes que tu colles à la main
(`Côtes_de_la_nuit_WNBA_JJ-MM-AA.txt`), mais avec des lignes `Nom - ` vides
à la place des cotes : il ne reste qu'à supprimer les joueuses sans marché
Winamax et taper le chiffre après le tiret pour les autres, puis passer le
fichier à `run_slate_pregame.py` tel quel.

D'OÙ VIENNENT LES DEUX LISTES.

1. Le programme du soir : `ScoreboardV2` (nba_api, league_id WNBA), pas une
   supposition — mêmes matchs que ceux affichés sur les sites officiels.
2. Les candidates par équipe : toute joueuse dont le DERNIER match connu
   (`player_game`) est avec l'une des deux équipes du match ET dont le taux
   de double-double RÉEL sur la saison en cours dépasse
   `config.SLATE_TEMPLATE_DD_RATE_MIN` (2 % par défaut), avec au moins
   `config.SLATE_TEMPLATE_MIN_GAMES` matchs joués pour éviter qu'un DD isolé
   sur 1 match ne gonfle artificiellement le taux. C'est un taux DÉCRIT
   depuis les box scores, pas une probabilité du modèle pour ce match précis
   (qui suppose déjà connu le roster qu'on cherche justement à construire).

Ne remplace pas `run_slate_pregame.py` : ce script ne fait aucune prédiction,
juste le tri grossier qui fait gagner du temps avant de coller les cotes.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, db


def matchs_du_soir(date: pd.Timestamp) -> pd.DataFrame:
    """Programme officiel WNBA pour `date` -- team_id, ville, nom d'équipe."""
    from nba_api.stats.endpoints import scoreboardv2

    sb = scoreboardv2.ScoreboardV2(game_date=date.strftime("%Y-%m-%d"),
                                   league_id=config.LEAGUE_ID, day_offset=0)
    # ScoreboardV2 renvoie chaque match en double en 2026-27 (constaté le
    # 20/10/2026, endpoint déprécié) : un match = un GAME_ID.
    gh = sb.game_header.get_data_frame().drop_duplicates("GAME_ID")
    ls = sb.line_score.get_data_frame()
    if gh.empty:
        return pd.DataFrame(columns=["game_id", "team_id_a", "team_id_b"])
    noms = ls[["TEAM_ID", "TEAM_CITY_NAME", "TEAM_NAME"]].drop_duplicates().set_index("TEAM_ID")
    rows = []
    for _, r in gh.iterrows():
        a, b = int(r["VISITOR_TEAM_ID"]), int(r["HOME_TEAM_ID"])
        rows.append({
            "game_id": r["GAME_ID"], "team_id_a": a, "team_id_b": b,
            "nom_a": f"{noms.loc[a, 'TEAM_CITY_NAME']} {noms.loc[a, 'TEAM_NAME']}" if a in noms.index else f"team {a}",
            "nom_b": f"{noms.loc[b, 'TEAM_CITY_NAME']} {noms.loc[b, 'TEAM_NAME']}" if b in noms.index else f"team {b}",
        })
    return pd.DataFrame(rows)


def candidates_par_equipe(pg: pd.DataFrame, team_id: int) -> pd.DataFrame:
    """Joueuses dont le dernier match connu est avec `team_id`, triées par
    taux de DD réel décroissant, filtrées par `config.SLATE_TEMPLATE_*`."""
    saison = pg.loc[pg["game_date"] == pg["game_date"].max(), "season"].iloc[0]
    cur = pg[pg["season"] == saison]

    dernier = (cur.sort_values("game_date")
              .drop_duplicates("player_id", keep="last")
              .set_index("player_id")["team_id"])
    ici = dernier[dernier == team_id].index

    d = cur[cur["player_id"].isin(ici)].copy()
    d["dd"] = (((d["pts"] >= config.DD_THRESHOLD).astype(int)
               + (d["reb"] >= config.DD_THRESHOLD).astype(int)
               + (d["ast"] >= config.DD_THRESHOLD).astype(int)) >= 2)
    g = d.groupby("player_id").agg(
        player_name=("player_name", "last"), n_games=("dd", "size"), n_dd=("dd", "sum"))
    g["taux_dd"] = g["n_dd"] / g["n_games"]
    g = g[(g["n_games"] >= config.SLATE_TEMPLATE_MIN_GAMES)
         & (g["taux_dd"] >= config.SLATE_TEMPLATE_DD_RATE_MIN)]
    return g.sort_values("taux_dd", ascending=False).reset_index()


def main() -> None:
    for flux in (sys.stdout, sys.stderr):
        try:
            flux.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    date = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else pd.Timestamp.now().normalize()

    matchs = matchs_du_soir(date)
    if matchs.empty:
        raise SystemExit(f"Aucun match {config.LEAGUE_LABEL} trouvé le {date.date()} (ScoreboardV2).")
    print(f"{len(matchs)} match(s) le {date.date()}")

    con = db.connect(read_only=True)
    pg = con.execute("SELECT * FROM player_game WHERE season_type = 'RS'").df()
    con.close()
    pg["game_date"] = pd.to_datetime(pg["game_date"])

    L = []
    total = 0
    for _, m in matchs.iterrows():
        L.append(f"{m['nom_a']} - {m['nom_b']} :")
        L.append("")
        for team_id, nom in ((m["team_id_a"], m["nom_a"]), (m["team_id_b"], m["nom_b"])):
            cands = candidates_par_equipe(pg, team_id)
            if cands.empty:
                continue
            for _, c in cands.iterrows():
                L.append(f"{c['player_name']} - ")
                total += 1
        L.append("")

    rapport = "\n".join(L).rstrip() + "\n"
    out = (config.COTES_DIR
          / f"Côtes_de_la_nuit_{config.LEAGUE_LABEL}_{date.strftime('%d-%m-%y')}.txt")
    if out.exists():
        out = config.COTES_DIR / f"Côtes_de_la_nuit_{config.LEAGUE_LABEL}_{date.strftime('%d-%m-%y')}_gabarit.txt"
        print(f"(un fichier existe déjà pour cette date -- écrit dans {out.name} "
              f"pour ne pas l'écraser)")
    out.write_text(rapport, encoding="utf-8")
    print(f"{total} joueuses candidates, {len(matchs)} match(s) -> {out}")
    print("Reste à : supprimer les joueuses sans marché, coller les cotes, "
         "puis lancer run_slate_pregame.py sur ce fichier.")


if __name__ == "__main__":
    main()

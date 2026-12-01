"""Page HTML de lecture des joueurs (lecture personnelle, DECISIONS 2026-10-13).

    DDVALUE_LEAGUE=nba python scripts/run_reference_html.py
    (ou double-clic sur scripts/maj_joueurs.bat : présaison + CSV + page)

Sources, lecture seule : `reference.duckdb` (saisons régulières historiques et
présaison 'PRE') et, pour les saisons absentes de la référence (saison en
cours), la base de production, alimentée chaque matin par la tâche Matin.
Sortie : `reports/<ligue>/joueurs.html`, autonome, sans réseau (gitignorée).
Matchs détaillés : saison régulière précédente et blocs de la saison en cours.
Onglet « À suivre » (`reference.reperage`, DECISIONS 2026-10-17) : potentiel à
minutes hautes, minutes récentes, liste personnelle `config.REPERAGE_LISTE_PATH`
(un nom par ligne, base de « Ma liste », que la page modifie dans le
navigateur) et, en saison, rotation déclarée absente ce jour (dernier rapport en
base au moment de la génération). Tous les joueurs de saison régulière de la
période sont embarqués, pour qu'un joueur ajouté depuis la page s'affiche.
AUCUN usage dans le modèle ni dans une décision de pari.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config
from ddvalue.analysis import reference as RF
from ddvalue.pricing import value as V
from ddvalue.analysis import bilan as BL
from ddvalue.ingest.availability import normaliser_nom

COLS = ("season, season_type, game_id, game_date, player_id, player_name, team_abbr, "
        "opp_abbr, is_home, minutes, pts, reb, ast, stl, blk")
GABARIT = Path(__file__).resolve().parent / "templates" / "joueurs.html"


def main() -> None:
    for flux in (sys.stdout, sys.stderr):
        try:
            flux.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ref = duckdb.connect(str(config.REFERENCE_DB_PATH), read_only=True)
    gl = ref.execute(f"SELECT {COLS} FROM player_game").df()
    ref.close()
    avertissement = None
    courante = config.SEASONS[-1]
    jour = pd.Timestamp.now(tz=config.INJURY_REPORT_TZ).normalize().tz_localize(None)
    prod_cour, avail, soir = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    slate_solde = pd.DataFrame()
    try:
        con = duckdb.connect(str(config.DB_PATH), read_only=True)
        prod = con.execute(f"SELECT {COLS} FROM player_game WHERE season_type = 'RS'").df()
        prod_cour = con.execute("SELECT season, game_id, game_date, player_id, player_name, team_id, "
                                "team_abbr, minutes FROM player_game WHERE season_type = 'RS' "
                                "AND season = ?", [courante]).df()
        avail = con.execute("SELECT game_date, captured_at, player_id, status FROM player_availability "
                            "WHERE game_date = ?", [jour.date()]).df()
        # Onglet « Ce soir » : listes pré-match de l'algo depuis la veille (bilan de
        # la nuit + soirées à venir) ; à défaut, la dernière (lecture seule).
        soir = con.execute("SELECT * FROM slate_prediction WHERE slate_date >= ?",
                           [(jour - pd.Timedelta(days=1)).date()]).df()
        if soir.empty:
            soir = con.execute("SELECT * FROM slate_prediction WHERE slate_date = "
                               "(SELECT max(slate_date) FROM slate_prediction)").df()
        slate_solde = con.execute("SELECT * FROM slate_prediction WHERE bilan_at IS NOT NULL").df()
        con.close()
        deja = set(gl.loc[gl["season_type"] == "RS", "season"])
        gl = pd.concat([gl, prod[~prod["season"].isin(deja)]], ignore_index=True)
    except duckdb.Error as exc:   # base de production verrouillée par une tâche
        avertissement = f"base de production illisible ({exc}) : saison en cours absente"
        print(f"⚠ {avertissement}")
    gl["game_date"] = pd.to_datetime(gl["game_date"])
    # Présaison : seulement les équipes NBA (un match contre une équipe étrangère
    # y ajoute des joueurs hors ligue, ex. « LON » le 12/10/2026).
    nba = set(gl.loc[gl["season_type"] == "RS", "team_abbr"].dropna())
    gl = gl[(gl["season_type"] == "RS") | gl["team_abbr"].isin(nba)]

    tab = RF.tableau_joueurs(gl)
    saisons = sorted(set(gl["season"]))
    blocs = [b for s in saisons for b in (f"{s} PRE", s) if b in set(tab["bloc"])]
    idx = {b: i for i, b in enumerate(blocs)}
    r = lambda x: round(float(x), 2)
    lignes = [[idx[t.bloc], int(t.player_id), int(t.gp), r(t.minutes), r(t.pts), r(t.reb),
               r(t.ast), r(t.stl), r(t.blk), int(t.dd), int(t.td), t.team_abbr or ""]
              for t in tab.itertuples()]
    noms = (gl.sort_values("game_date").drop_duplicates("player_id", keep="last")
            .set_index("player_id")["player_name"])

    rs_hist = sorted(set(gl.loc[(gl["season_type"] == "RS") & (gl["season"] < courante), "season"]))
    detail = {b for b in blocs if b.startswith(courante)} | set(rs_hist[-1:])
    m = RF.drapeaux_dd(gl)
    m["bloc"] = m["season"].where(m["season_type"] == "RS", m["season"] + " " + m["season_type"])
    m = m[m["bloc"].isin(detail)].sort_values("game_date", ascending=False)
    matchs = {}
    for t in m.itertuples():
        matchs.setdefault(int(t.player_id), []).append(
            [t.game_date.strftime("%Y-%m-%d"), idx[t.bloc], t.opp_abbr or "", int(bool(t.is_home)),
             round(float(t.minutes), 1), int(t.pts), int(t.reb), int(t.ast), int(t.stl), int(t.blk)])

    # Onglet « À suivre »
    ordre = sorted(set(config.REFERENCE_SEASONS) | set(config.SEASONS))
    liste, introuvables = [], []
    if config.REPERAGE_LISTE_PATH.exists():
        for nom in config.REPERAGE_LISTE_PATH.read_text(encoding="utf-8").splitlines():
            nom = nom.split("#")[0].strip()
            if nom:
                try:
                    liste.append(RF.trouver_joueur(gl, nom)[0])
                except ValueError as exc:
                    introuvables.append(str(exc))
    i_c = ordre.index(courante)
    periode = ordre[max(0, i_c - config.REPERAGE_SAISONS_PRECEDENTES): i_c + 1]
    embarques = set(liste) | set(gl.loc[(gl["season_type"] == "RS") & gl["season"].isin(periode),
                                        "player_id"].astype(int))
    # Période : identique quelle que soit la fenêtre (une fois) ; fenêtre et
    # cote seuil (qui suit la fenêtre, DECISIONS 2026-10-20) : une table par
    # (N, présaison).
    nb = lambda v, k=4: None if pd.isna(v) else round(float(v), k)
    rep = {"base": {}, "fen": {}}
    for f in config.REPERAGE_FENETRES:
        for pre in (0, 1):
            t = RF.reperage(gl, courante, ordre, f, bool(pre), forcer=embarques)
            if not rep["base"]:
                for x in t.itertuples():
                    rep["base"][int(x.player_id)] = [
                        x.team_abbr or "", int(x.n_rs), nb(x.dd_pct), int(x.n_hautes), int(x.dd_hautes),
                        nb(x.p_pot), int(bool(x.vu))]
            cote = lambda p: nb(V.cote_mini_prix_unique(p), 2) if pd.notna(p) else None
            rep["fen"][f"{f}|{pre}"] = {
                int(x.player_id): [int(x.n_rec), nb(x.min_rec), int(x.n_base), nb(x.min_base), nb(x.pts_rec),
                                   nb(x.reb_rec), nb(x.ast_rec), nb(x.s2_rec), int(x.dd_rec),
                                   x.dernier.strftime("%d/%m/%y") if pd.notna(x.dernier) else "",
                                   nb(x.p_seuil), cote(x.p_seuil), int(bool(x.seuil_hors_zone)),
                                   int(bool(x.seuil_transfert)), int(bool(x.seuil_fen_passee))]
                for x in t.itertuples() if x.n_rec > 0}
    absents, rapport = {}, None
    if len(prod_cour) and len(avail):
        absents = RF.absents_rotation(prod_cour, avail, jour, courante)
        rapport = pd.Timestamp(avail["captured_at"].max()).strftime("%d/%m %H:%M") + " ET"
    for x in introuvables:
        print(f"⚠ liste : {x}")

    # Onglet « Ce soir (algo) » : liste pré-match + cotes des opérateurs
    # (`cotes/<ligue>/cotes_JJ-MM-AA_3books.csv`, saisi à la main, facultatif).
    # Protocole = segment gelé ET cote Winamax, Unibet ou Betclic >= cote mini (bet365
    # hors §1, affichée pour information).
    soir_out = []
    tout_soir = soir
    for sd in sorted(set(pd.to_datetime(tout_soir["slate_date"]).dt.date)):
        sd = pd.Timestamp(sd)
        soir = tout_soir[pd.to_datetime(tout_soir["slate_date"]).dt.date == sd.date()].copy()
        books = config.COTES_DIR / f"cotes_{sd:%d-%m-%y}_3books.csv"
        cotes = pd.read_csv(books) if books.exists() else pd.DataFrame(columns=["joueur"])
        cotes["cle"] = cotes["joueur"].map(lambda n: normaliser_nom(str(n)))
        cotes = cotes.drop_duplicates("cle").set_index("cle")
        soir["cle"] = soir["player_name"].map(normaliser_nom)
        lignes_soir = []
        for x in soir.sort_values("p_dd_joue", ascending=False).itertuples():
            seg = (x.archetype == config.SEGMENT_ARCHETYPE
                   and config.SEGMENT_MIN_MINUTES <= x.minutes_prevues <= config.SEGMENT_MAX_MINUTES)
            c = cotes.loc[x.cle] if x.cle in cotes.index else {}
            prix = {b: (None if b not in c or pd.isna(c[b]) else float(c[b])) for b in ("winamax", "unibet", "betclic", "bet365")}
            mini = None if pd.isna(x.cote_mini) else float(x.cote_mini)
            val = {b: bool(mini and v and v >= mini) for b, v in prix.items()}
            lignes_soir.append([int(x.player_id), x.player_name, x.team_abbr, x.opp_abbr, x.archetype, int(seg),
                                round(float(x.minutes_prevues), 1), round(float(x.p_dd_joue), 4),
                                None if mini is None else round(mini, 2),
                                prix["winamax"], prix["unibet"], prix["bet365"],
                                int(seg and (val["winamax"] or val["unibet"] or val["betclic"])),
                                # bilan (après les matchs) : minutes, pts, reb, ast, DD réels
                                None if pd.isna(x.dd_reel) else [round(float(x.minutes_reel), 0), int(x.pts_reel),
                                                                 int(x.reb_reel), int(x.ast_reel), int(bool(x.dd_reel))],
                                prix["betclic"]])
        vus_soir = set(soir["cle"])
        ecartes = [str(j) for k, j in cotes["joueur"].items() if k not in vus_soir]
        soir_out.append({"date": f"{sd:%d/%m/%Y}", "lignes": lignes_soir, "ecartes": ecartes,
                    "fichier_cotes": books.name if books.exists() else None,
                    "calcule": pd.Timestamp(soir["predicted_at"].max()).strftime("%d/%m %H:%M")})

    # Onglet « Bilan » : paris que le protocole aurait déclenchés, mise fixe d'une unité
    # (`analysis.bilan`, sans journal de paris : DECISIONS 2026-10-24).
    bilan_out = None
    if len(slate_solde):
        dts = sorted(pd.to_datetime(slate_solde["slate_date"]).dt.normalize().unique())
        Pb = BL.paris_protocole(slate_solde, {d: BL.lire_cotes(config.COTES_DIR, d) for d in dts})
        pb = Pb[Pb["pari"] & Pb["issue"].isin(["WIN", "LOSE", "VOID"])].sort_values(["date", "p"], ascending=[True, False])
        jours, cumul = [], 0.0
        for d in dts:
            r = BL.resume(pb[pb["date"] == d])
            cumul += r["pnl"]
            jours.append([f"{d:%d/%m}", r["n"], r["gagnes"], round(r["attendus"], 2), round(r["pnl"], 2),
                          round(cumul, 2), round(r["pnl_kelly"], 2), round(r["mise_kelly"], 2)])
        tot = BL.resume(pb)
        s_ = pb[pb["issue"].isin(["WIN", "LOSE"])]
        # Vue HORS PROTOCOLE : bet365 admis comme opérateur (§1 le interdit à la mesure).
        Pe = BL.paris_protocole(slate_solde, {d: BL.lire_cotes(config.COTES_DIR, d) for d in dts},
                                books=BL.COLONNES_COTES)
        se = Pe[Pe["pari"] & Pe["issue"].isin(["WIN", "LOSE"])]
        ajoutes = se.merge(s_[["date", "player_id"]], on=["date", "player_id"], how="left", indicator=True)
        ajoutes = ajoutes[ajoutes["_merge"] == "left_only"]
        bilan_out = {
            "elargi": {k: round(v, 3) if v == v else None for k, v in BL.resume(se).items()},
            "n_ajoutes_bet365": int(len(ajoutes)), "pnl_ajoutes_bet365": round(float(ajoutes["pnl"].sum()), 2),
            "jours": jours, "total": {k: (None if (isinstance(v, float) and v != v) else round(v, 3)) for k, v in tot.items()},
            "winamax": {k: round(v, 3) if v == v else None for k, v in BL.resume(s_[s_["book"] == "winamax"]).items()},
            "sans15": {k: round(v, 3) if v == v else None for k, v in BL.resume(s_[s_["cote"] < 15]).items()},
            "sigma": round(float(((s_["p"] * (1 - s_["p"])).sum()) ** 0.5), 2) if len(s_) else None,
            "paris": [[f"{x.date:%d/%m}", x.joueur, x.equipe, round(x.p, 3), round(x.cote, 2), x.book, x.issue,
                       round(float(x.pnl), 2), x.minutes_prevues and round(x.minutes_prevues, 0),
                       None if x.minutes_reel is None else round(x.minutes_reel, 0), round(x.mise_kelly, 2)]
                      for x in pb.itertuples()]}

    fin = gl.groupby(gl["season"].where(gl["season_type"] == "RS", gl["season"] + " " + gl["season_type"]))
    meta = {"ligue": config.LEAGUE.upper(), "genere": datetime.now().strftime("%d/%m/%Y %H:%M"),
            "fin_bloc": {idx[b]: d.strftime("%d/%m/%Y") for b, d in fin["game_date"].max().items()
                         if b in idx},
            "matchs_bloc": {idx[b]: int(n) for b, n in fin["game_id"].nunique().items() if b in idx},
            "avertissement": avertissement,
            "reperage": {"m_hautes": config.REPERAGE_MINUTES_HAUTES, "m_pot": config.REPERAGE_MINUTES_POTENTIEL,
                         "fenetres": list(config.REPERAGE_FENETRES), "habitue": config.REPERAGE_DD_HABITUE,
                         "saisons": periode, "ligue": config.LEAGUE,
                         "jour": jour.strftime("%d/%m/%Y"), "rapport": rapport,
                         "en_saison": bool(len(prod_cour)), "introuvables": introuvables,
                         "seuil_fenetres": sorted(config.REPERAGE_SEUIL or {}),
                         "marge_pp": config.VALUE_THRESHOLD_PP}}
    donnees = {"meta": meta, "blocs": blocs, "lignes": lignes,
               "noms": {int(k): v for k, v in noms.items()}, "matchs": matchs,
               "rep": rep, "liste": liste, "absents": absents, "soir": soir_out, "bilan": bilan_out}
    js = json.dumps(donnees, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = GABARIT.read_text(encoding="utf-8").replace("/*__DONNEES__*/", js)
    out = config.REPORTS_DIR / "joueurs.html"
    out.write_text(html, encoding="utf-8")
    print(f"{len(blocs)} blocs ({blocs[0]} → {blocs[-1]}), {len(lignes)} lignes joueur-bloc, "
          f"{sum(map(len, matchs.values()))} matchs détaillés, {out.stat().st_size / 1e6:.1f} Mo")
    print(f"-> {out}")


if __name__ == "__main__":
    main()

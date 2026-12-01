"""Liste pré-match : P(DD) et cote mini, à partir d'une carte de cotes texte.

    python scripts/run_slate_pregame.py "cotes/wnba/Côtes_de_la_nuit_WNBA_05-08-26.txt" 2026-08-05

Contrairement à `run_slate.py`, ne dépend PAS du box score du soir : les
joueuses évaluées sont EXACTEMENT celles listées dans le fichier, l'équipe et
l'adversaire viennent de l'en-tête de chaque match. Voir
`pipeline.predict_pregame_slate` pour le détail (baseline minutes, pace,
taux recalculés une fois sur tout l'historique disponible, sans `shift`).

FORMAT ATTENDU DU FICHIER :

    Équipe A - Équipe B :

    Nom Joueuse - cote
    Nom Joueuse - cote
    ...

    Équipe C - Équipe D :
    ...

RAPPEL QUI N'EST PAS UN DÉTAIL. La cote de la carte est affichée à titre de
comparaison, jamais utilisée pour calculer P(DD) : le modèle ne voit que les
box scores passés. Si la cote affichée atteint la cote mini, c'est value au
sens du modèle : `P(DD | joue) − 1/cote ≥ 2 pt`, marge du book incluse, sans
hypothèse d'overround ; P(DD | joue) parce qu'un pari sur un non-partant est
remboursé (amendements du 01/10 et du 03/10/2026, `docs/DECISIONS.md`).

`--apercu` : accepte le gabarit de `prep_slate_template.py` tel quel (lignes
« Nom - » sans cote) pour voir P(DD) et la cote mini avant d'avoir les cotes.
`cote_carte` reste NULL dans `slate_prediction` ; la relance avec les vraies
cotes écrase ces lignes (même clé date, joueur).
"""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, db, pipeline
from ddvalue.analysis import calibration as C
from ddvalue.ingest.availability import normaliser_nom as normaliser
from ddvalue.pricing import value as V
from ddvalue.rates import player_rates as R

HEADER_RE = re.compile(r"^(.+?)\s*-\s*(.+?)\s*:\s*$")
# Cote entière acceptée : Winamax affiche « 15 », pas « 15,00 » (13 lignes
# ignorées sans message le 20/10/2026 avant correction).
JOUEUSE_RE = re.compile(r"^(.+?)\s*-\s*(\d+(?:[.,]\d+)?)\s*$")
# `--apercu` : le gabarit (lignes « Nom - » sans cote) passe tel quel, cote absente.
JOUEUSE_APERCU_RE = re.compile(r"^(.+?)\s*-\s*(\d+(?:[.,]\d+)?)?\s*$")

P_MIN_AFFICHE = 0.05
P_MAX_AFFICHE = 0.75


def parse_odds_file(chemin: str, apercu: bool = False) -> pd.DataFrame:
    """Retourne une ligne par joueuse : team_a, team_b, player_name, cote."""
    lignes = Path(chemin).read_text(encoding="utf-8").splitlines()
    rows = []
    equipe_a = equipe_b = None
    for ligne in lignes:
        ligne = ligne.strip()
        if not ligne:
            continue
        m_h = HEADER_RE.match(ligne)
        if m_h:
            equipe_a, equipe_b = m_h.group(1).strip(), m_h.group(2).strip()
            continue
        m_j = (JOUEUSE_APERCU_RE if apercu else JOUEUSE_RE).match(ligne)
        if m_j and equipe_a:
            rows.append({
                "team_a": equipe_a, "team_b": equipe_b,
                "player_name": m_j.group(1).strip(),
                "cote": float(m_j.group(2).replace(",", ".")) if m_j.group(2) else np.nan,
            })
    return pd.DataFrame(rows)


def lignes_non_lues(chemin: str, apercu: bool = False) -> list[str]:
    """Lignes du fichier qui ne sont ni un en-tête de match, ni une ligne
    `Nom - cote` lue : elles disparaissent SANS message dans `parse_odds_file`
    (une cote entière « 15 » ignorée le 20/10/2026, 13 lignes sur 35)."""
    equipe, out = None, []
    for ligne in Path(chemin).read_text(encoding="utf-8").splitlines():
        ligne = ligne.strip()
        if not ligne:
            continue
        if HEADER_RE.match(ligne):
            equipe = ligne
        elif not ((JOUEUSE_APERCU_RE if apercu else JOUEUSE_RE).match(ligne) and equipe):
            out.append(ligne)
    return out


def resoudre_equipe(nom: str) -> str | None:
    """Nom d'équipe -> `team_abbr`, par mot-clé de VILLE (cf. config.py)."""
    n = nom.lower()
    for ville, abbr in config.CITY_TO_ABBR.items():
        if ville in n:
            return abbr
    return None


def main() -> None:
    for flux in (sys.stdout, sys.stderr):
        try:
            flux.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    apercu = "--apercu" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--apercu"]
    if len(args) < 2:
        raise SystemExit(__doc__)
    chemin, date_str = args[0], args[1]
    date = pd.Timestamp(date_str)

    carte = parse_odds_file(chemin, apercu)
    if carte.empty:
        raise SystemExit(f"Aucune ligne reconnue dans {chemin} — vérifier le format.")
    print(f"{len(carte)} joueuses lues, {carte[['team_a','team_b']].drop_duplicates().shape[0]} matchs")
    n_lues = len(carte)
    illisibles = lignes_non_lues(chemin, apercu)
    if illisibles:
        print(f"\n⚠ {len(illisibles)} LIGNE(S) DU FICHIER NON LUES (format de cote ou de nom à vérifier) :")
        for l in illisibles:
            print(f"    {l}")

    con = db.connect(read_only=True)
    pg = con.execute("SELECT * FROM player_game WHERE season_type = 'RS'").df()
    tg = con.execute("SELECT * FROM team_game WHERE season_type = 'RS'").df()
    try:
        avail = con.execute(
            "SELECT player_id, status, captured_at FROM player_availability "
            "WHERE game_date = ? AND player_id IS NOT NULL", [date.date()]).df()
    except Exception:
        avail = None
    # historique des évaluations STRICTEMENT antérieures à la liste, pour le
    # marqueur ★ / ✗ (informatif : n'entre dans aucun calcul ci-dessous)
    try:
        hist = con.execute("SELECT * FROM slate_prediction WHERE slate_date < ?",
                           [date.date()]).df()
    except Exception:
        hist = pd.DataFrame()
    con.close()
    marqueur = (C.suivi_par_joueur(hist, avant=date).set_index("player_id")["marqueur"]
                if len(hist) else pd.Series(dtype=object))
    pg["game_date"] = pd.to_datetime(pg["game_date"])
    tg["game_date"] = pd.to_datetime(tg["game_date"])
    n_av = len(avail) if avail is not None else 0

    # --- résolution équipes --------------------------------------------------
    abbr_to_team = (tg[["team_abbr", "team_id"]].drop_duplicates()
                    .set_index("team_abbr")["team_id"].to_dict())
    carte["abbr_a"] = carte["team_a"].map(resoudre_equipe)
    carte["abbr_b"] = carte["team_b"].map(resoudre_equipe)
    non_resolues = carte[carte["abbr_a"].isna() | carte["abbr_b"].isna()]
    if len(non_resolues):
        print(f"ÉQUIPES NON RÉSOLUES ({len(non_resolues)} lignes) — ignorées :")
        for t in set(non_resolues["team_a"]) | set(non_resolues["team_b"]):
            print(f"    {t}")
        carte = carte.dropna(subset=["abbr_a", "abbr_b"])
    carte["team_id_a"] = carte["abbr_a"].map(abbr_to_team)
    carte["team_id_b"] = carte["abbr_b"].map(abbr_to_team)

    # --- résolution joueuses --------------------------------------------------
    connues = pg.drop_duplicates("player_id")[["player_id", "player_name"]]
    cle = {normaliser(n): int(i) for i, n in
           zip(connues["player_id"], connues["player_name"])}
    carte["player_id"] = [cle.get(normaliser(n)) for n in carte["player_name"]]
    ratees = carte[carte["player_id"].isna()]
    if len(ratees):
        print(f"\nJOUEUSES NON RÉSOLUES ({len(ratees)}) — absentes de la liste, "
              f"jamais devinées :")
        for n in sorted(set(ratees["player_name"])):
            print(f"    {n}")
    carte = carte.dropna(subset=["player_id"]).copy()
    carte["player_id"] = carte["player_id"].astype(int)

    # L'en-tête du match dit QUELLES DEUX équipes jouent, pas QUI joue pour
    # laquelle — une carte de cotes liste souvent les deux effectifs sous un
    # même en-tête. L'équipe de chaque joueuse vient de son dernier match RÉEL
    # (pg), pas d'une supposition sur sa position dans le fichier : une
    # joueuse échangée en cours de saison (ex. Kelsey Plum, LAS -> PHX,
    # 06/08/2026) casserait sinon silencieusement le pace ET la baseline de
    # minutes de sa VRAIE équipe.
    dernier_match = (pg.sort_values("game_date")
                     .drop_duplicates("player_id", keep="last")
                     .set_index("player_id")["team_id"])
    carte["team_id_reel"] = carte["player_id"].map(dernier_match)
    incoherent = carte[~carte.apply(
        lambda r: r["team_id_reel"] in (r["team_id_a"], r["team_id_b"]), axis=1)]
    if len(incoherent):
        print(f"\nJOUEUSES DONT L'ÉQUIPE RÉELLE NE CORRESPOND À AUCUN CÔTÉ DU "
              f"MATCH LISTÉ ({len(incoherent)}) — ignorées, à vérifier à la main :")
        for _, r in incoherent.drop_duplicates("player_id").iterrows():
            print(f"    {r['player_name']} (équipe connue : team_id={r['team_id_reel']}, "
                  f"match listé : {r['team_a']} - {r['team_b']})")
        carte = carte[carte.apply(
            lambda r: r["team_id_reel"] in (r["team_id_a"], r["team_id_b"]), axis=1)]

    print(f"\nCONTRÔLE DES LIGNES : {n_lues + len(illisibles)} dans le fichier, {n_lues} lues, "
          f"{len(carte)} retenues pour l'algo ; écartées : {len(illisibles)} illisibles, "
          f"{len(non_resolues)} d'équipe non résolue, {len(ratees)} joueuses inconnues de la base (recrues ou faute de frappe), "
          f"{len(incoherent)} équipe incohérente (transferts : pas encore joué pour leur nouvelle équipe).")
    carte["team_id"] = carte["team_id_reel"]
    carte["opp_team_id"] = np.where(carte["team_id"] == carte["team_id_a"],
                                    carte["team_id_b"], carte["team_id_a"])

    roster = carte[["player_id", "team_id"]].drop_duplicates()
    matchups = list(carte[["team_id", "opp_team_id"]].drop_duplicates()
                    .itertuples(index=False, name=None))
    # les deux sens du même match (A vs B et B vs A) : nécessaire pour que
    # predict_pregame_pace calcule le rating des deux équipes.
    matchups = sorted(set(matchups) | {(b, a) for a, b in matchups})

    slate = pipeline.predict_pregame_slate(pg, tg, date, roster, matchups,
                                           availability=avail)
    if slate.empty:
        raise SystemExit("Aucune prédiction produite — vérifier qu'il existe "
                         "au moins une saison antérieure en base.")

    slate = slate.merge(
        carte.drop_duplicates("player_id")[["player_id", "team_a", "team_b", "cote"]],
        on="player_id", how="left")
    equipes_abbr = tg[["team_id", "team_abbr"]].drop_duplicates("team_id").set_index(
        "team_id")["team_abbr"]
    slate["equipe"] = slate["team_id"].map(equipes_abbr)
    slate["adv"] = slate["opp_team_id"].map(equipes_abbr)

    # --- taux de DD saison (référence "habituelle") + signal de décrochage --
    saison = config.saison_de(date)   # pas la saison du dernier match en base
    dd_saison = R.season_dd_rate(pg, saison).set_index("player_id")["taux_dd_saison"]
    slate["taux_dd_saison"] = slate["player_id"].map(dd_saison).fillna(0.0)
    slate["decrochage"] = (
        (slate["taux_dd_saison"] <= config.SLATE_SURGE_SEASON_MAX)
        & (slate["p_dd"] >= config.SLATE_SURGE_MIN_AFFICHE)
        & (slate["p_dd"] >= config.SLATE_SURGE_RATIO_MIN
           * slate["taux_dd_saison"].clip(lower=1e-6)))

    # Fenêtre d'affichage habituelle, ÉLARGIE pour ne jamais masquer un
    # décrochage (bug réel trouvé le 08/08/2026 : Ezi Magbegor, P(DD) 4,7 %,
    # value, invisible dans le rapport imprimé à cause du seuil à 5 %).
    aff = slate[((slate["p_dd"] >= P_MIN_AFFICHE) & (slate["p_dd"] <= P_MAX_AFFICHE))
               | slate["decrochage"]].copy()
    aff = aff.sort_values("p_dd", ascending=False)

    def cote_mini_de(p_dd_joue: float) -> float | None:
        # Un seul prix : écart de 2 pt contre 1/cote brute (amendement 01/10),
        # sur P(DD | joue) : pari remboursé si non-partant (amendement 03/10).
        return V.cote_mini_prix_unique(float(p_dd_joue))

    aff["cote_mini"] = aff["p_dd_joue"].map(cote_mini_de)
    aff["is_value"] = (aff["cote_mini"].notna() & aff["cote"].notna()
                       & (aff["cote"] >= aff["cote_mini"]))

    L = ["=" * 110,
        f"LISTE PRÉ-MATCH — {date.date()} (à partir de {Path(chemin).name})",
        "=" * 110, "",
        f"{carte['player_id'].nunique()} joueuses résolues sur {len(carte)+len(ratees)} listées | "
        f"{len(aff)} affichées ({100*P_MIN_AFFICHE:.0f}-{100*P_MAX_AFFICHE:.0f} % "
        f"ou décrochage détecté)",
        f"rapport d'absence : {n_av} lignes appariées pour cette date"
        if n_av else "rapport d'absence : AUCUN — P(joue) = 1 pour tous",
        "",
        f"  P(DD) recalibré par la forme récente (demi-vies de "
        f"{config.FORM_HALF_LIFE_SHORT:g} matchs d'équipe pour les minutes,",
        f"  {config.FORM_HALF_LIFE_RATES:g} pour les taux, poids croissant vers les plus récents — décision du",
        "  08/08/2026, cf. docs/JOURNAL.md). « saison » = taux de DD",
        "  RÉEL sur la saison, la référence \"habituelle\". Un grand écart entre",
        "  les deux, surtout si « saison » est faible, marque un DÉCROCHAGE :",
        "  exactement le cas visé — temps de jeu et scoring qui montent",
        "  récemment, plus vite que les books DD (peu sophistiqués) ne l'intègrent.",
        "",
        "  Réserve non résolue (cf. docs/ETAT_WNBA.md §3) : la marginale pts",
        "  reste mal calibrée pour les joueuses à faible usage. Le signal de",
        "  décrochage peut aussi amplifier ce bruit, pas seulement un vrai",
        "  changement de forme — à lire avec cette réserve en tête.",
        "",
        "  « cote mini » = 1/(P(DD|j) − 0,02) : écart de 2 pt contre la probabilité",
        "  implicite de la cote, marge incluse, sans hypothèse d'overround.",
        "  « P(DD|j) » = P(DD) si le joueur joue : un pari sur un non-partant est",
        "  remboursé, c'est donc elle qui décide (amendement du 03/10/2026).",
        "  « cote carte » = celle du fichier fourni, jamais utilisée pour",
        "  calculer P(DD). « value » = cote carte ≥ cote mini.",
        "  « suivi » = marqueur ★ / ✗ sur les soirées antérieures (DECISIONS",
        "  2026-10-01), informatif : ne filtre ni ne déclenche aucun pari.",
        f"  « seg » = ✓ si dans le segment gelé ({config.SEGMENT_ARCHETYPE}, "
        f"{config.SEGMENT_MIN_MINUTES:.0f}-{config.SEGMENT_MAX_MINUTES:.0f} min "
        f"prévues) : hors segment, une value n'est pas un pari (log_bet refuse).", "",
        f"  {'joueuse':<22}{'éq':>4}{'adv':>5}{'arch':>10}{'st':>4}{'P(j)':>6}"
        f"{'min':>7}{'±':>5}{'P(DD)':>8}{'P(DD|j)':>9}"
        f"{'pts % (att.)':>13}{'reb % (att.)':>13}{'ast % (att.)':>13}"
        f"{'saison':>8}{'écart':>7}"
        f"{'cote mini':>11}{'cote carte':>12}{'value':>7}{'seg':>5}{'décr.':>6}{'suivi':>6}",
        "  " + "-" * 180]

    def dans_segment(r) -> bool:
        return (r["archetype"] == config.SEGMENT_ARCHETYPE
                and config.SEGMENT_MIN_MINUTES <= r["minutes_prevues"]
                <= config.SEGMENT_MAX_MINUTES)

    ST_COURT = {"OUT": "OUT", "DOUBTFUL": "D", "QUESTIONABLE": "Q",
               "PROBABLE": "P", "AVAILABLE": "A"}
    noms_map = pg.drop_duplicates("player_id").set_index("player_id")["player_name"]
    def marg_s(p: float, attendu: float) -> str:
        return f"{100*p:5.1f}% ({attendu:4.1f})"

    for _, r in aff.iterrows():
        cote_mini, cote_carte = r["cote_mini"], r.get("cote")
        cote_mini_s = f"{cote_mini:11.2f}" if pd.notna(cote_mini) else f"{'—':>11}"
        cote_carte_s = f"{cote_carte:12.2f}" if pd.notna(cote_carte) else f"{'—':>12}"
        L.append(
            f"  {str(noms_map.get(r['player_id'], '?'))[:21]:<22}"
            f"{str(r['equipe']):>4}{str(r['adv']):>5}{str(r['archetype']):>10}"
            f"{ST_COURT.get(r['status'], '—') if r['status'] else '—':>4}"
            f"{r['p_joue']:6.2f}"
            f"{r['minutes_prevues']:7.1f}{r['sigma']:5.1f}"
            f"{100*r['p_dd']:7.1f}%{100*r['p_dd_joue']:8.1f}%"
            f"{marg_s(r['p_pts'], r['pred_pts']):>13}"
            f"{marg_s(r['p_reb'], r['pred_reb']):>13}"
            f"{marg_s(r['p_ast'], r['pred_ast']):>13}"
            f"{100*r['taux_dd_saison']:7.1f}%{r['ecart_pt']:+7.2f}"
            f"{cote_mini_s}{cote_carte_s}{'OUI' if r['is_value'] else '':>7}"
            f"{'✓' if dans_segment(r) else '':>5}"
            f"{'⚡' if r['decrochage'] else '':>6}"
            f"{marqueur.get(r['player_id'], ''):>6}")

    rapport = "\n".join(L)
    print(rapport)
    out = config.REPORTS_DIR / f"slate_pregame_{date.date()}.txt"
    out.write_text(rapport, encoding="utf-8")
    print(f"\n(liste écrite dans {out})")

    # --- historique : une ligne par joueuse évaluée, mise à jour avec le
    # résultat réel par run_slate_bilan.py une fois le match joué ------------
    try:
        version = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                 capture_output=True, text=True, cwd=Path(__file__).parent,
                                 timeout=5).stdout.strip() or None
    except Exception:
        version = None

    log = slate.copy()
    log["cote_mini"] = log["p_dd_joue"].map(cote_mini_de)
    log["is_value"] = (log["cote_mini"].notna() & log["cote"].notna()
                       & (log["cote"] >= log["cote_mini"]))
    log["slate_date"] = date.date()
    log["player_name"] = log["player_id"].map(noms_map)
    log["team_abbr"] = log["team_id"].map(equipes_abbr)
    log["opp_abbr"] = log["opp_team_id"].map(equipes_abbr)
    log = log.rename(columns={"cote": "cote_carte"})
    log["source_odds_file"] = Path(chemin).name
    log["model_version"] = version
    # Heure locale explicite (pas le now() de DuckDB, dont le fuseau dépend de
    # la session) : le journal la compare à l'heure locale du pari.
    log["predicted_at"] = pd.Timestamp.now()
    cols = ["slate_date", "player_id", "player_name", "team_id", "team_abbr",
           "opp_team_id", "opp_abbr", "archetype", "status", "p_joue",
           "minutes_prevues", "sigma_minutes", "p_dd", "p_dd_joue", "p_dd_indep", "ecart_pt",
           "p_pts", "p_reb", "p_ast", "pred_pts", "pred_reb", "pred_ast",
           "taux_dd_saison", "decrochage", "cote_mini", "cote_carte", "is_value",
           "source_odds_file", "model_version", "predicted_at"]

    con = db.connect()
    db.init_schema(con)
    n = db.upsert(con, "slate_prediction", log[cols], ["slate_date", "player_id"])
    con.close()
    print(f"({n} lignes enregistrées dans slate_prediction pour le bilan à venir)")


if __name__ == "__main__":
    main()

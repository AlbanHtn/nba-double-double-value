"""Journal des paris DD — confronte chaque pari à `docs/PRE_REGISTRATION_NBA.md` §2.

    python scripts/log_bet.py verifier "Julius Randle" 2026-04-12 --cote-oui 2.10
    python scripts/log_bet.py nouveau  "Julius Randle" 2026-04-12 --cote-oui 2.10 --book winamax
    python scripts/log_bet.py nouveau  "Julius Randle" 2026-04-12 --cote-oui 1.60 --book winamax --hors-regle --motif "test manuel"
    python scripts/log_bet.py cloture  42 --cote-oui 1.95
    python scripts/log_bet.py resultat 42 WIN
    python scripts/log_bet.py liste
    python scripts/log_bet.py etat

À lancer AVANT le coup d'envoi, après `run_slate_pregame.py` pour la soirée :
le P(DD) vérifié est celui de la liste pré-match (`slate_prediction`), et
seules comptent les versions du rapport d'absence publiées avant le pari.

Par défaut `nouveau` loggue un pari PAPIER (`is_paper=True`) — c'est la phase
en cours (§4). Passer `--reel` pour un pari réel ; le pré-enregistrement gelé
interdit toute mise réelle avant 200 paris papier et une calibration non
rejetée (amendement du 01/10/2026) ; ce script ne le vérifie pas à ta place,
c'est à toi de le respecter. Un seul prix : aucune cote Non n'est demandée.

Ce CLI utilise argparse (plutôt que le parsing manuel des autres scripts du
dépôt) parce qu'il expose plusieurs sous-commandes avec des options propres —
la complexité le justifie ici, contrairement aux scripts à un seul mode.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, db, journal


def _reconfigurer_utf8() -> None:
    for flux in (sys.stdout, sys.stderr):
        try:
            flux.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def _afficher_verification(v: "journal.VerificationDeclenchement") -> None:
    if not v.donnees_ok:
        print("DONNÉES INSUFFISANTES :")
        for r in v.raisons_echec:
            print(f"  - {r}")
        return
    print(f"  archétype={v.archetype}  minutes prévues={v.minutes_prevues:.1f}")
    print(f"  p_model={v.p_model:.3f}  p_implicite(1/cote)={v.p_implicite:.3f}")
    seuil_txt = f"{v.seuil_cote:.2f}" if v.seuil_cote else "aucun"
    print(f"  edge={v.edge_pp:+.2f} pt (seuil {config.VALUE_THRESHOLD_PP:.1f})  "
         f"EV/u={v.ev_per_unit:+.3f}  seuil de cote={seuil_txt}")
    verdict = "VALUE — les 5 conditions sont réunies" if v.toutes_ok else "PAS DE VALUE"
    print(f"  -> {verdict}")
    if not v.toutes_ok:
        for r in v.raisons_echec:
            print(f"     - {r}")


def cmd_verifier(con, args) -> None:
    v, _, _ = journal.evaluer_pari(
        con, joueur=args.joueur, date=args.date,
        cote_oui=args.cote_oui)
    _afficher_verification(v)


def cmd_nouveau(con, args) -> None:
    try:
        bet_id, v = journal.enregistrer_pari(
            con, joueur=args.joueur, date=args.date, book=args.book,
            cote_oui=args.cote_oui,
            is_paper=not args.reel, stake_units=args.stake,
            hors_regle=args.hors_regle, motif=args.motif)
    except ValueError as e:
        raise SystemExit(f"refusé : {e}")
    print(f"pari #{bet_id} enregistré ({'papier' if not args.reel else 'RÉEL'})")
    _afficher_verification(v)


def cmd_cloture(con, args) -> None:
    journal.cloturer_pari(con, args.bet_id, args.cote_oui)
    print(f"pari #{args.bet_id} : cote de clôture {args.cote_oui} enregistrée")


def cmd_resultat(con, args) -> None:
    pnl = journal.resoudre_resultat(con, args.bet_id, args.resultat)
    print(f"pari #{args.bet_id} : {args.resultat.upper()}, pnl={pnl:+.2f}u")


def cmd_liste(con, args) -> None:
    df = con.execute(
        "SELECT bet_id, placed_at, is_paper, book, player_ref, odds_taken, "
        "odds_closing, edge, result, pnl_units, notes FROM bet "
        "ORDER BY placed_at DESC LIMIT ?", [args.n]).df()
    if df.empty:
        print("aucun pari enregistré.")
        return
    with pd.option_context("display.max_rows", None, "display.width", 160):
        print(df.to_string(index=False))


def cmd_etat(con, args) -> None:
    e = journal.etat_mesure(con)
    print(f"total : {e['n_total']} paris, dont {e['n_hors_protocole']} hors protocole "
          f"(exclus de tout ce qui suit)")
    print(f"  hors protocole : {e['n_hors_protocole_resolus']} résolus, "
          f"P&L {e['pnl_hors_protocole_units']:+.2f}u")
    for label in ("papier", "reel"):
        print(f"\n{label} (protocole) : {e[f'n_{label}']} paris, "
             f"{e[f'n_{label}_avec_clv']} avec CLV, "
             f"{e[f'n_{label}_resolus']} résolus")
        clv = e[f"clv_moyen_{label}_pct"]
        print(f"  CLV moyen : {clv:+.2f} %" if clv is not None else "  CLV moyen : n/a")
        print(f"  P&L : {e[f'pnl_{label}_units']:+.2f}u")
    print(f"\nrepères protocole (§4-§5) : décision papier à "
         f"{e['seuil_decision_papier']}, revues réelles à "
         f"{e['seuil_revue_reel_1']}/{e['seuil_revue_reel_2']}, "
         f"arrêt si drawdown <= {e['seuil_drawdown_units']:.0f}u")
    print(f"drawdown actuel (réel) : {e['drawdown_actuel_units']:+.2f}u")


def main() -> None:
    _reconfigurer_utf8()
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="commande", required=True)

    def ajouter_pari_communs(sp):
        sp.add_argument("joueur", help="nom (ex: 'Julius Randle') ou player_id nba_api")
        sp.add_argument("date", help="date du match, AAAA-MM-JJ")
        sp.add_argument("--cote-oui", type=float, required=True, dest="cote_oui")

    sp = sub.add_parser("verifier", help="évalue un pari sans rien écrire en base")
    ajouter_pari_communs(sp)
    sp.set_defaults(func=cmd_verifier)

    sp = sub.add_parser("nouveau", help="enregistre un pari (bet + odds_snapshot)")
    ajouter_pari_communs(sp)
    sp.add_argument("--book", required=True,
                    choices=sorted(journal.BOOKS_CONNUS | journal.BOOKS_HORS_PROTOCOLE),
                    help="bet365 : seulement avec --hors-regle (hors §1, suivi à part)")
    sp.add_argument("--stake", type=float, default=1.0, help="en unités, 1.0 par défaut")
    sp.add_argument("--reel", action="store_true",
                    help="pari réel (défaut : papier)")
    sp.add_argument("--hors-regle", action="store_true", dest="hors_regle",
                    help="force l'enregistrement même si une condition de §2 échoue")
    sp.add_argument("--motif", default=None,
                    help="obligatoire avec --hors-regle : pourquoi ce pari sort du protocole")
    sp.set_defaults(func=cmd_nouveau)

    sp = sub.add_parser("cloture", help="enregistre la cote de clôture d'un pari")
    sp.add_argument("bet_id", type=int)
    sp.add_argument("--cote-oui", type=float, required=True, dest="cote_oui")
    sp.set_defaults(func=cmd_cloture)

    sp = sub.add_parser("resultat", help="résout un pari : WIN / LOSE / VOID")
    sp.add_argument("bet_id", type=int)
    sp.add_argument("resultat", choices=["WIN", "LOSE", "VOID", "win", "lose", "void"])
    sp.set_defaults(func=cmd_resultat)

    sp = sub.add_parser("liste", help="affiche les derniers paris")
    sp.add_argument("-n", type=int, default=20)
    sp.set_defaults(func=cmd_liste)

    sp = sub.add_parser("etat", help="résumé CLV / P&L / progression vs protocole")
    sp.set_defaults(func=cmd_etat)

    args = p.parse_args()
    con = db.connect()
    db.init_schema(con)
    try:
        args.func(con, args)
    finally:
        con.close()


if __name__ == "__main__":
    main()

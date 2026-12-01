"""Ingestion des rapports d'absence dans `player_availability`.

    python scripts/run_ingest_availability.py 2026-04-12
    python scripts/run_ingest_availability.py 2026-04-12 --heures 05PM 08_30PM
    python scripts/run_ingest_availability.py --manuel mes_absents.csv

Le mode `--manuel` existe pour que tu puisses commencer ce soir sans dépendre
du parseur PDF : un CSV `game_date,player_name,status[,team_abbr,reason]`
produit exactement le même schéma en base.

STRATÉGIE DE CAPTURE. Le rapport officiel est republié plusieurs fois par jour
(observé : 08h45, 12h30, 13h00, 14h00, 15h30, 16h00, 16h45, 17h00, 18h30,
20h30 ET). On les garde TOUTES, horodatées : c'est ce qui permettra de mesurer
après coup ce que valait l'information du matin par rapport à celle du soir —
et donc de savoir à quelle heure il faut réellement parier. Sans cet historique,
la question ne pourra jamais être tranchée autrement qu'à l'intuition.

RAPPROCHEMENT DES NOMS. Le rapport écrit « Nom, Prénom », nba_api écrit
« Prénom Nom ». L'appariement est fait ici de façon exacte après normalisation,
et ce qui ne s'apparie pas est CONSERVÉ avec `player_id` à NULL plutôt que
silencieusement jeté. Le fuzzy matching viendra si le taux d'échec le justifie —
ne pas le faire à l'aveugle est délibéré : un mauvais appariement attribue une
blessure au mauvais joueur, ce qui est pire que pas d'information du tout.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, db
from ddvalue.ingest import availability as A
# normaliser() vit dans ddvalue.ingest.availability (partagée avec journal.py,
# qui en a aussi besoin pour rapprocher un nom saisi à la main).
from ddvalue.ingest.availability import normaliser_nom as normaliser

# Heures de publication observées sur la saison 2025-26 (heure de l'Est).
HEURES_DEFAUT = ["08_30AM", "12_30PM", "01_00PM", "02_00PM", "03_30PM",
                 "05_00PM", "06_30PM", "08_30PM"]


def horodatage(date: pd.Timestamp, heure: str) -> pd.Timestamp:
    """« 05_00PM » -> 17h00 le jour dit. Heure de l'Est, conservée telle quelle.

    On ne convertit PAS en heure française : la version d'un rapport est
    identifiée par l'heure que la NBA lui donne, et la traduire compliquerait
    le rapprochement sans rien apporter.
    """
    import re as _re
    m = _re.fullmatch(r"(\d{1,2})[_:]?(\d{2})?(AM|PM)", heure.upper())
    if not m:
        return pd.Timestamp(date)
    h, mn, ap = int(m.group(1)), int(m.group(2) or 0), m.group(3)
    if ap == "PM" and h != 12:
        h += 12
    if ap == "AM" and h == 12:
        h = 0
    return pd.Timestamp(date).normalize() + pd.Timedelta(hours=h, minutes=mn)


def telecharger(url: str) -> str | None:
    import requests
    from pypdf import PdfReader
    import io
    try:
        r = requests.get(url, timeout=config.NBA_TIMEOUT,
                         headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code != 200 or not r.content[:4] == b"%PDF":
            return None
        lecteur = PdfReader(io.BytesIO(r.content))
        return "\n".join((p.extract_text() or "") for p in lecteur.pages)
    except Exception as e:
        print(f"    échec : {type(e).__name__} {e}")
        return None


def main() -> None:
    # Même défaut que run_all_checks.py et run_slate.py : sans forcer l'UTF-8,
    # un nom de joueur accentué fait planter ce script sur une console non
    # UTF-8 — précisément le mode d'exécution visé (tâche planifiée).
    for flux in (sys.stdout, sys.stderr):
        try:
            flux.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    args = sys.argv[1:]
    if "--manuel" in args:
        chemin = args[args.index("--manuel") + 1]
        df = A.load_manual(chemin)
        print(f"{len(df)} lignes lues depuis {chemin}")
    else:
        if args and args[0].startswith("--"):
            raise SystemExit(__doc__)
        # Pas de date fournie -> aujourd'hui À L'HEURE DE LA LIGUE (le rapport est
        # daté à New York) : après minuit à Paris, la date locale passait au
        # lendemain et le rapport de 18:30 ET était manqué (constaté le 22/10/2026).
        date = (pd.Timestamp(args[0]) if args else
                pd.Timestamp.now(tz=config.INJURY_REPORT_TZ).normalize().tz_localize(None))
        heures = (args[args.index("--heures") + 1:] if "--heures" in args
                  else HEURES_DEFAUT)
        morceaux = []
        for h in heures:
            for url in A.report_urls(date, h):
                print(f"  {url}")
                texte = telecharger(url)
                if not texte:
                    continue
                d = A.parse_report_text(texte, game_date=date,
                                        source="nba_official",
                                        captured_at=horodatage(date, h))
                print(f"    -> {len(d)} lignes")
                if len(d):
                    morceaux.append(d)
                break            # une convention de nommage a suffi
        if not morceaux:
            raise SystemExit(
                "Aucun rapport récupéré. Vérifier la date, ou utiliser "
                "--manuel en attendant.")
        df = pd.concat(morceaux, ignore_index=True)

    # --- rapprochement vers nba_api ---------------------------------------
    con = db.connect()
    noms = con.execute(
        "SELECT DISTINCT player_id, player_name FROM player_game").df()
    cle = {normaliser(n): int(i) for i, n in
           zip(noms["player_id"], noms["player_name"])}
    df["player_id"] = [cle.get(normaliser(n)) for n in df["player_name"]]

    n_ok = int(df["player_id"].notna().sum())
    print(f"\nappariement : {n_ok}/{len(df)} ({100*n_ok/max(len(df),1):.0f} %)")
    if n_ok < len(df):
        rates = sorted(set(df.loc[df["player_id"].isna(), "player_name"]))
        print(f"non appariés ({len(rates)}) : {rates[:15]}")
        print("  -> conservés en base avec player_id NULL, jamais inventés")

    cols = ["game_date", "captured_at", "source", "team_abbr", "player_name",
            "player_id", "status", "reason", "raw_line"]
    for c in cols:
        if c not in df.columns:
            df[c] = None
    db.init_schema(con)
    n = db.upsert(con, "player_availability", df[cols],
                  ["game_date", "captured_at", "source", "player_name"])
    total = con.execute("SELECT COUNT(*) FROM player_availability").fetchone()[0]
    con.close()
    print(f"{n} lignes insérées — {total} au total dans player_availability")


if __name__ == "__main__":
    main()

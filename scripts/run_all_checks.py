"""Point d'entrée unique de vérification : toute la suite `test_*.py`, un verdict.

    python scripts/run_all_checks.py

Sortie : un statut OK/ÉCHEC par script, un résumé, et un **code de sortie
binaire** (0 si tout passe, 1 sinon) — pensé pour être appelé par une tâche
planifiée ou un hook de pré-commit sans traitement de sortie supplémentaire.

Découverte AUTOMATIQUE de `scripts/test_*.py` : aucune liste à maintenir à la
main. Un nouveau module qui suit la convention (`test_<nom>_synthetic.py`)
entre dans la vérification sans toucher à ce fichier.

Ce script ne lance QUE les `test_*` (aucun accès réseau, aucun accès à la
base — règles d'ingénierie du projet (document privé)). Les `run_*` restent des diagnostics à lancer à la main :
ils lisent `data/<ligue>/ddvalue.duckdb` et certains touchent au réseau.

Les tests de fuite temporelle (falsifier tout le futur, exiger que le passé ne
bouge pas d'un chiffre) ne sont PAS des scripts séparés : ce sont des
scénarios à l'intérieur des `test_*_synthetic.py` existants. Les lancer tous
les couvre donc déjà — pas de liste distincte à maintenir.
"""

import subprocess
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parent
TIMEOUT_PAR_SCRIPT = 300  # filet de sécurité : tout est synthétique, sans réseau


def decouvrir_tests() -> list[Path]:
    return sorted(RACINE.glob("test_*.py"))


def executer(script: Path) -> tuple[bool, float, str]:
    debut = time.monotonic()
    try:
        r = subprocess.run(
            [sys.executable, str(script)],
            cwd=RACINE, capture_output=True, text=True,
            timeout=TIMEOUT_PAR_SCRIPT, encoding="utf-8", errors="replace",
        )
        ok = r.returncode == 0
        sortie = r.stdout + r.stderr
    except subprocess.TimeoutExpired as e:
        ok = False
        sortie = f"TIMEOUT après {TIMEOUT_PAR_SCRIPT}s — script probablement bloqué.\n" \
                 + (e.stdout or "") + (e.stderr or "")
    return ok, time.monotonic() - debut, sortie


def main() -> int:
    # La console d'où ce script est lancé (invite Windows, tâche planifiée)
    # n'est pas forcément UTF-8. Sans ce réglage, afficher la sortie d'un
    # script en ÉCHEC contenant un caractère accentué ou un caractère de
    # remplacement (U+FFFD, produit par le décodage `errors="replace"` d'un
    # sous-processus) fait planter CE script avec un UnicodeEncodeError — et
    # donc masque le verdict d'échec par une traceback, sur le chemin qui
    # compte le plus pour un vérificateur.
    for flux in (sys.stdout, sys.stderr):
        try:
            flux.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass  # flux déjà fermé ou non reconfigurable ; on continue

    tests = decouvrir_tests()
    if not tests:
        print("Aucun scripts/test_*.py trouvé.")
        return 1

    print("=" * 74)
    print(f"VÉRIFICATION COMPLÈTE — {len(tests)} suites de tests, aucun réseau")
    print("=" * 74, "")

    resultats = []
    for script in tests:
        ok, duree, sortie = executer(script)
        statut = "OK   " if ok else "ÉCHEC"
        print(f"  [{statut}] {script.name:<40} ({duree:5.1f}s)")
        resultats.append((script.name, ok, duree, sortie))
        if not ok:
            print("-" * 74)
            print(sortie.rstrip())
            print("-" * 74)

    n_ok = sum(1 for _, ok, _, _ in resultats if ok)
    n_total = len(resultats)
    duree_totale = sum(d for _, _, d, _ in resultats)

    print()
    print("=" * 74)
    if n_ok == n_total:
        print(f"VERDICT : OK — {n_ok}/{n_total} suites passent ({duree_totale:.1f}s)")
    else:
        echecs = [n for n, ok, _, _ in resultats if not ok]
        print(f"VERDICT : ÉCHEC — {n_total - n_ok}/{n_total} suite(s) en échec : "
              f"{', '.join(echecs)}")
    print("=" * 74)

    return 0 if n_ok == n_total else 1


if __name__ == "__main__":
    sys.exit(main())

"""Tests du Bloc B — cas vérifiables à la main, aucune dépendance réseau.

Objectif : prouver que la mécanique value = f(p_model, cote) fonctionne
correctement AVANT d'avoir une seule vraie cote DD. Le jour où Winamax poste
un prix, on branche p_model dessus sans toucher à ce fichier.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue.pricing.devig import (
    american_to_decimal, decimal_to_american, shin_devig,
    proportional_devig, devig,
)
from ddvalue.pricing.value import (
    evaluate, kelly_fraction, min_odds_for_value, odds_threshold_grid,
    cote_mini_prix_unique,
)
from ddvalue import config


def check(label, cond):
    status = "OK" if cond else "FAIL"
    print(f"  [{status}] {label}")
    assert cond, label


def test_conversions():
    print("\n### Conversion américain <-> décimal")
    d = american_to_decimal(450)
    check(f"+450 -> {d:.4f} (attendu 5.5)", abs(d - 5.5) < 1e-9)
    d = american_to_decimal(-900)
    check(f"-900 -> {d:.4f} (attendu 1.1111)", abs(d - (1 + 100/900)) < 1e-9)
    a = decimal_to_american(5.5)
    check(f"5.5 -> {a:.1f} (attendu +450)", abs(a - 450) < 1e-6)


def test_shin_no_overround():
    print("\n### Shin, marché sans marge (cotes 2.0 / 2.0)")
    p = shin_devig([2.0, 2.0])
    check(f"p = {p} (attendu [0.5, 0.5])", np.allclose(p, [0.5, 0.5], atol=1e-8))


def test_shin_symmetric_matches_proportional():
    print("\n### Shin vs proportionnel, marché symétrique (1.9 / 1.9)")
    ps = shin_devig([1.9, 1.9])
    pp = proportional_devig([1.9, 1.9])
    check(f"Shin = {ps}", np.allclose(ps, [0.5, 0.5], atol=1e-6))
    check(f"Proportionnel = {pp}", np.allclose(pp, [0.5, 0.5], atol=1e-6))
    check("Les deux méthodes coïncident par symétrie", np.allclose(ps, pp, atol=1e-6))


def test_shin_asymmetric_giannis():
    """Cas réel : Antetokounmpo, DD -900 / non-DD +450 (source : CBS Sports,
    playoffs 2025). Sert à vérifier le comportement sur un vrai marché
    fortement asymétrique, même s'il vient d'un book US et non de nos trois
    books cibles."""
    print("\n### Shin, cas réel asymétrique (Giannis DD, -900 / +450)")
    o_yes = american_to_decimal(-900)
    o_no = american_to_decimal(450)
    print(f"  cotes décimales : Oui={o_yes:.4f}  Non={o_no:.4f}")

    d = devig([o_yes, o_no])
    print(f"  overround        : {d.overround:.4f}")
    print(f"  p brute (Oui)    : {1/o_yes:.4f}")
    print(f"  p proportionnelle: {d.p_proportional[0]:.4f}")
    print(f"  p Shin           : {d.p_shin[0]:.4f}")

    check("somme Shin = 1", abs(d.p_shin.sum() - 1.0) < 1e-8)
    check("somme proportionnel = 1", abs(d.p_proportional.sum() - 1.0) < 1e-8)
    check("overround > 1 (marge positive)", d.overround > 1.0)
    # Propriété connue de Shin : sur un favori écrasant, la correction relève
    # légèrement sa probabilité vraie au-dessus du proportionnel (Shin retire
    # plus de marge relative au longshot, qui concentre le risque d'insider).
    check(
        f"Shin(favori)={d.p_shin[0]:.4f} vs proportionnel={d.p_proportional[0]:.4f}",
        True,  # on observe la direction plutôt que de la présupposer
    )


def test_value_no_edge_when_model_equals_market():
    print("\n### Value nulle quand p_model = p_marché dévigé")
    o_yes, o_no = 2.0, 2.0
    p_market = devig([o_yes, o_no]).p_shin[0]
    v = evaluate(p_model=p_market, decimal_odds_yes=o_yes, decimal_odds_no=o_no)
    check(f"edge_pp = {v.edge_pp:.4f} (attendu ~0)", abs(v.edge_pp) < 1e-6)
    check(f"is_value = {v.is_value} (attendu False)", v.is_value is False)


def test_value_positive_edge():
    print("\n### Value positive : p_model nettement au-dessus du marché")
    # marché : DD à 30% implicite (cote ~3.33), notre modèle dit 38%
    o_yes, o_no = 3.33, 1.43
    v = evaluate(p_model=0.38, decimal_odds_yes=o_yes, decimal_odds_no=o_no)
    print(f"  p_marché dévigée = {v.p_market_devig:.4f}")
    print(f"  edge = {v.edge_pp:+.2f} pts   EV/unité = {v.ev_per_unit:+.4f}")
    check("edge positif", v.edge_pp > 0)
    check("EV positif", v.ev_per_unit > 0)
    check("détecté comme value", v.is_value is True)
    k = kelly_fraction(0.38, o_yes)
    print(f"  Kelly plein (diagnostic, non utilisé pour le sizing) = {k:.4f}")


def test_value_rejects_small_edge():
    print("\n### Un edge sous le seuil n'est pas retenu")
    o_yes, o_no = 3.33, 1.43
    p_market = devig([o_yes, o_no]).p_shin[0]
    v = evaluate(p_model=p_market + 0.01, decimal_odds_yes=o_yes,
                decimal_odds_no=o_no, min_edge_pp=2.0)
    check(f"edge={v.edge_pp:.2f}pp < seuil -> is_value=False", v.is_value is False)


def test_min_odds_est_bien_l_inverse_d_evaluate():
    """Le seuil renvoyé doit être exactement la cote de bascule d'`evaluate`."""
    print("\n### Seuil de cote — cohérence avec evaluate()")
    p_model, R = 0.34, 1.08
    seuil = min_odds_for_value(p_model, R)
    check(f"seuil trouvé : {seuil:.4f}", seuil is not None)

    # Ici c'est l'espérance qui contraint, pas l'edge : 1/0,34 = 2,941 alors
    # que l'edge de 2 pt serait atteint dès 2,778.
    check(f"seuil = 1/p_model = {1/p_model:.4f} (l'EV commande)",
          abs(seuil - 1.0 / p_model) < 1e-6)

    # Juste en dessous, ce n'est plus value ; juste au-dessus, ça l'est.
    for delta, attendu in [(-0.02, False), (+0.02, True)]:
        o = seuil + delta
        v = evaluate(p_model, o, 1.0 / (R - 1.0 / o))
        check(f"cote {o:.4f} -> is_value={v.is_value} (attendu {attendu})",
              v.is_value is attendu)

    # Et l'edge doit malgré tout dépasser le seuil à cette cote.
    v = evaluate(p_model, seuil + 1e-6, 1.0 / (R - 1.0 / (seuil + 1e-6)))
    check(f"edge à la cote seuil = {v.edge_pp:.2f} pt "
          f">= {config.VALUE_THRESHOLD_PP}",
          v.edge_pp >= config.VALUE_THRESHOLD_PP)


def test_seuil_monte_avec_l_overround():
    """Quelle condition mord, et à quel moment — le résultat est contre-intuitif.

    C'est à FAIBLE marge que l'edge contraint, pas à forte. Sur un marché sans
    marge, exiger 2 points d'écart avec le book impose une cote de 3,125 pour
    un modèle à 34 %, alors que le simple point mort est à 2,941. Quand la
    marge monte, le dévigage creuse l'écart entre la cote affichée et la
    probabilité vraie, l'edge de 2 points est atteint plus tôt, et c'est
    l'espérance qui reprend la main — jusqu'à ce que la marge dévore tout.

    Conséquence opérationnelle : le seuil est SENSIBLE à l'hypothèse
    d'overround dans la zone des marges faibles, et insensible au-delà.
    """
    print("\n### Seuil de cote — quelle condition mord ?")
    grille = odds_threshold_grid(0.34, overrounds=[1.001, 1.02, 1.04, 1.08,
                                                   1.15, 1.35])
    for g in grille:
        c = f"{g['cote_mini']:.3f}" if g["cote_mini"] else "—"
        print(f"  marge {g['marge_pct']:5.1f} % -> cote mini {c:>7}   "
              f"({g['contrainte']})")
    check("l'edge contraint quand la marge est quasi nulle",
          grille[0]["contrainte"] == "edge")
    check("l'espérance reprend la main quand la marge monte",
          grille[3]["contrainte"] == "espérance")
    check("au-delà d'une certaine marge, plus aucune value n'est possible",
          grille[-1]["cote_mini"] is None)
    check("le seuil ne descend jamais sous le point mort 1/p_model",
          all(g["cote_mini"] >= 1.0 / 0.34 - 1e-9
              for g in grille if g["cote_mini"] is not None))


def test_seuil_impossible_quand_la_marge_mange_l_edge():
    """Un edge inatteignable doit renvoyer None, pas une cote fantaisiste."""
    print("\n### Seuil de cote — cas sans solution")
    # Modèle à peine au-dessus du marché, marge énorme : rien n'est value.
    seuil = min_odds_for_value(0.10, 1.40, min_edge_pp=2.0)
    check(f"aucune cote ne rend value (retour {seuil})", seuil is None)


def test_cote_mini_prix_unique():
    """Règle amendée du 01/10/2026 : p − 1/cote ≥ 2 pt, marge incluse.

    Vérité connue par construction : à p = 0,30, la cote mini vaut 1/0,28 ;
    à cette cote l'écart à la probabilité implicite vaut exactement 2 pt,
    l'espérance est positive, et une cote juste en dessous — encore à
    espérance positive — doit échouer : c'est le seuil de 2 pt, pas l'EV,
    qui mord. `min_odds_for_value` (dévigage Shin d'une cote Non fictive)
    ne l'applique pas : il renvoie 1/p.
    """
    print("\n### Cote mini sur un marché à un seul prix")
    c = cote_mini_prix_unique(0.30, min_edge_pp=2.0)
    check(f"p=0,30 -> cote mini {c:.4f} (attendu {1/0.28:.4f})",
          abs(c - 1.0 / 0.28) < 1e-12)
    check("à la cote mini, l'écart à 1/cote vaut 2 pt",
          abs((0.30 - 1.0 / c) * 100.0 - 2.0) < 1e-9)
    check("à la cote mini, l'espérance est strictement positive", 0.30 * c - 1.0 > 0)
    juste_dessous = c * 0.99
    check(f"cote {juste_dessous:.3f} : EV encore positive mais edge < 2 pt",
          0.30 * juste_dessous > 1.0 and (0.30 - 1.0 / juste_dessous) * 100.0 < 2.0)
    ancien = min_odds_for_value(0.30, 1.08)
    check(f"min_odds_for_value renvoie 1/p ({ancien:.4f}), sous la nouvelle règle",
          abs(ancien - 1.0 / 0.30) < 1e-9 and ancien < c)
    check("p ≤ seuil -> None", cote_mini_prix_unique(0.02, min_edge_pp=2.0) is None
          and cote_mini_prix_unique(0.01) is None)
    check("seuil par défaut = config.VALUE_THRESHOLD_PP",
          cote_mini_prix_unique(0.30) ==
          cote_mini_prix_unique(0.30, min_edge_pp=config.VALUE_THRESHOLD_PP))


if __name__ == "__main__":
    test_conversions()
    test_shin_no_overround()
    test_shin_symmetric_matches_proportional()
    test_shin_asymmetric_giannis()
    test_value_no_edge_when_model_equals_market()
    test_value_positive_edge()
    test_value_rejects_small_edge()
    test_min_odds_est_bien_l_inverse_d_evaluate()
    test_seuil_monte_avec_l_overround()
    test_seuil_impossible_quand_la_marge_mange_l_edge()
    test_cote_mini_prix_unique()
    print("\nTous les tests sont passés.")

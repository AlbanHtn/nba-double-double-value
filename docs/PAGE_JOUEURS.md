# Page joueurs (`reports/<ligue>/joueurs.html`) — fonctionnement et constitution

État au 18/11/2026, relevé dans le code (pas dans la doc). En cas d'écart,
le code fait foi (hiérarchie de vérité, règles d'ingénierie du projet (document privé)).

## 1. Ce que c'est

Une page HTML **unique, autonome, sans réseau** : tout (données + CSS + JS)
est dans le fichier. On l'ouvre en double-clic ou via le serveur local
(§4). Quatre onglets et un panneau « fiche joueur » commun :

| Onglet | Rôle | Statut |
|---|---|---|
| Tous les joueurs | Stats et DD/TD par joueur et par période (saison ou présaison) | Lecture personnelle, hors modèle |
| À suivre | Repérage d'outsiders (potentiel, minutes récentes, cote seuil), « Ma liste », absences du jour | Lecture personnelle, hors modèle |
| Ce soir (algo) | Liste pré-match de l'algo + cotes des opérateurs, verdict « PARI » du protocole, résultat une fois soldé | Lecture des sorties de l'algo |
| Bilan | Paris que le protocole **aurait** joués (mise fixe 1 u), P&L, ROI | Reconstitué, sans journal de paris |

Règle : **rien dans la page n'entre dans le modèle ni dans une décision de
pari** (Bloc A ne lit jamais la page ; `reference.py` est une couche de
diagnostic). Les onglets « Ce soir » et « Bilan » ne font que relire
`slate_prediction` et les fichiers de cotes. Décisions d'origine :
`DECISIONS.md` 13/10 (page), 17/10 (À suivre, tâche), 18/10 (Ma liste),
19-20/10 (cote seuil V4), 20/10 (Ce soir), 24/10 (Bilan, vue bet365),
26/10 (`--apercu`), 28/10 (Betclic), 03/11 (tâches désactivées).

## 2. Chaîne de production

```
nba_api ──run_reference_fetch.py──► data/<ligue>/reference.duckdb  (RS 2015-16→2025-26 + présaison 'PRE')
nba_api ──run_ingest.py ──────────► data/<ligue>/ddvalue.duckdb    (production : player_game RS saison en cours,
                                                                     player_availability, slate_prediction)
cotes/<ligue>/cotes_JJ-MM-AA_3books.csv  (saisi à la main : match,joueur,winamax,unibet,betclic,bet365)
data/<ligue>/a_suivre.txt                (Ma liste, base)
config.py + leagues/<ligue>.py           (REPERAGE_*, SEGMENT_*, VALUE_THRESHOLD_PP, REPERAGE_SEUIL)
            │
            ▼
scripts/run_reference_html.py  ── calcule tout en Python, sérialise un objet JSON `donnees`
            │
            ▼
scripts/templates/joueurs.html  ── gabarit ; `/*__DONNEES__*/` remplacé par le JSON
            │
            ▼
reports/<ligue>/joueurs.html    ── gitignoré ; tout le rendu (tri, filtres, onglets) se fait en JS dans le navigateur
```

Toutes les lectures de base sont en **lecture seule**. Si la base de
production est verrouillée (tâche en écriture), la page se génère quand même
sans la saison en cours et affiche un bandeau d'avertissement
(`meta.avertissement`).

## 3. Fichiers

| Fichier | Rôle |
|---|---|
| `scripts/run_reference_html.py` | Générateur (≈ 240 lignes). Lit les bases et les fichiers, calcule, injecte le JSON |
| `scripts/templates/joueurs.html` | Gabarit : CSS (thème clair/sombre), structure des 4 onglets, tout le JS de rendu |
| `src/ddvalue/analysis/reference.py` | `drapeaux_dd`, `tableau_joueurs`, `trouver_joueur`, `reperage`, `p_dd_taux`, `p_seuil_brute`, `recalibrer`, `absents_rotation` |
| `src/ddvalue/analysis/bilan.py` | `lire_cotes`, `paris_protocole`, `resume`, `mise_kelly`, `carte_depuis_csv` |
| `src/ddvalue/pricing/value.py` | `cote_mini_prix_unique(P)` = 1/(P − 0,02) |
| `scripts/maj_joueurs.bat` | Manuel : présaison → export CSV → page → ouverture |
| `scripts/task_joueurs.bat` | Tâche `DDValue-Joueurs` (09:15) : idem + `run_analyse_protocole.py`. **Désactivée depuis le 03/11** |
| `scripts/test_reference_synthetic.py`, `scripts/test_bilan_synthetic.py` | Tests des fonctions Python ci-dessus |

## 4. Générer et ouvrir la page

```powershell
$env:DDVALUE_LEAGUE = "nba"; python scripts/run_reference_html.py
```

Sortie console : nombre de blocs, lignes joueur-bloc, matchs détaillés,
taille (quelques Mo). Ouvrir `reports/nba/joueurs.html` directement, ou via
le serveur local (`preview_start` nom `joueurs`, http://127.0.0.1:8765/joueurs.html).

Version complète (rafraîchit aussi la présaison et l'export CSV) :
`scripts\maj_joueurs.bat`. Depuis le 03/11, plus aucune tâche planifiée ne
régénère la page : tout est manuel, à la demande.

## 5. Mécanique technique

1. Python construit un dict `donnees`, le sérialise
   (`json.dumps(..., ensure_ascii=False, separators=(",", ":"))`), échappe
   `</` en `<\/` (pour ne pas fermer la balise `<script>`), et remplace la
   chaîne `/*__DONNEES__*/` du gabarit.
2. Le JSON vit dans `<script id="donnees" type="application/json">`, relu par
   `JSON.parse` au chargement.
3. Le JS est une IIFE sans dépendance. Les lignes sont des **tableaux
   positionnels** (pas des objets) pour réduire la taille : tout ajout de
   colonne doit se faire **à la fin** du tableau, côté Python ET côté JS
   (c'est ce qui a été fait pour Betclic, index 14 de `soir.lignes`).
4. Onglets : `nav.tabs` à `data-vue` ; un clic bascule `aria-selected`, montre
   la `#vue-<x>` (et la barre de contrôles `#ctl-<x>` pour Tous / À suivre)
   et appelle `rendreSuivre()` / `rendreSoir()` / `rendreBilan()` à la
   demande. « Tous les joueurs » est rendu au chargement.
5. Thème : jetons CSS sur `:root`, redéfinis pour `prefers-color-scheme: dark`.

### Schéma du JSON `donnees`

| Clé | Contenu |
|---|---|
| `meta` | `ligue`, `genere`, `fin_bloc{i: date}`, `matchs_bloc{i: n}`, `avertissement`, `reperage{m_hautes, m_pot, fenetres, habitue, saisons, ligue, jour, rapport, en_saison, introuvables, seuil_fenetres, marge_pp}` |
| `blocs` | Liste ordonnée des périodes : `"2025-26"`, `"2026-27 PRE"`, `"2026-27"`… (présaison avant la RS de la même année) |
| `lignes` | Une par joueur × bloc : `[i_bloc, pid, gp, min, pts, reb, ast, stl, blk, dd, td, équipe]` (moyennes par match, DD/TD officiels) |
| `noms` | `{pid: nom}` (dernier nom connu) |
| `matchs` | `{pid: [[date, i_bloc, adv, domicile, min, pts, reb, ast, stl, blk], …]}`, détaillé seulement pour la RS précédente et les blocs de la saison en cours |
| `rep.base` | `{pid: [équipe, n_rs, dd_pct, n_hautes, dd_hautes, p_pot, vu]}` (indépendant de la fenêtre) |
| `rep.fen` | `{"N|pré": {pid: [n_rec, min_rec, n_base, min_base, pts, reb, ast, s2, dd_rec, dernier, p_seuil, cote, hors_zone, transfert, fen_passee]}}` pour N ∈ (1, 2, 3, 5, 10) × présaison (0/1) |
| `liste` | pids de `a_suivre.txt` résolus par `trouver_joueur` |
| `absents` | `{équipe: [noms]}` : rotation déclarée absente le jour J |
| `soir` | Une entrée par soirée : `{date, lignes, ecartes, fichier_cotes, calcule}` ; ligne = `[pid, nom, éq, adv, archétype, seg, min_prév, p_dd_joue, cote_mini, winamax, unibet, bet365, pari, résultat\|null, betclic]`, résultat = `[min, pts, reb, ast, dd]` |
| `bilan` | `null` ou `{total, winamax, sans15, elargi, sigma, n_ajoutes_bet365, pnl_ajoutes_bet365, jours[], paris[]}` |

## 6. Les onglets en détail

### 6.1 Fiche joueur (panneau de droite, commun)

Clic sur une ligne de n'importe quel onglet → `fiche(pid)` : bouton
« Ajouter à ma liste », puces (période sélectionnée, carrière RS), histogramme
SVG du DD % par période (présaison en couleur distincte), tableau saison par
saison, matchs détaillés (fond coloré = DD, gras = TD, définition officielle).
Sous 1100 px de large, le panneau passe sous le tableau.

### 6.2 Tous les joueurs

- **Données** : `reference.duckdb` (RS historiques + présaison) complété par
  les saisons RS de production absentes de la référence (saison en cours).
  Présaison filtrée aux équipes NBA (exclut p. ex. « LON »).
- **Calcul** : `tableau_joueurs` — une ligne par joueur × bloc, DD et TD
  officiels (pts, reb, ast, stl, blk ≥ 10 ; `drapeaux_dd` garde MIN > 0).
- **Contrôles** (tout en JS) : période, recherche (accents ignorés), équipe,
  matchs min. (défaut 10 en RS, 1 en présaison), minutes min., mode « par
  match » / « sur 36 min » (pts/reb/ast/stl/blk seulement), tri par colonne.

### 6.3 À suivre

- **Période** : saison en cours + `REPERAGE_SAISONS_PRECEDENTES` (2) précédentes,
  saison régulière. Joueurs embarqués : tous ceux de la période + Ma liste ;
  le tableau de repérage n'affiche que les `vu` (ont joué cette saison).
- **Calcul** (`reference.reperage`, une passe par fenêtre × présaison) :
  - *Potentiel* : DD % des matchs à ≥ 28 min (`REPERAGE_MINUTES_HAUTES`), et
    P(DD) à 30 min (`REPERAGE_MINUTES_POTENTIEL`) par taux par minute
    (Poisson, catégories indépendantes). Mesuré : biais −2,3 pt.
  - *Opportunité* : minutes des N derniers matchs contre la moyenne des autres
    matchs RS de la période (Δ min).
  - *Contexte récent* (pts, reb, ast, 2e stat, DD sur N matchs) : affiché,
    **jamais triable** (forme courte = bruit en NBA, M1).
  - *Cote seuil* : P(DD | joue) méthode V4 (`p_seuil_brute` : minutes ~
    N(b0 + b1·fenêtre + b2·période, σ), taux mêlés fenêtre/période avec poids
    mesurés, puis table isotonique `REPERAGE_SEUIL[N]`), cote =
    `cote_mini_prix_unique`. Masquée si fenêtre non calibrée, < 10 matchs,
    changement d'équipe dans la fenêtre, P brute ≥ 85 % ; `*` si la fenêtre
    déborde sur la saison passée. Ne tient pas compte des absences du soir.
    Indépendante du bouton présaison (RS seulement).
  - *Absences ce soir* : `absents_rotation` — membres de la rotation (M5)
    dont la dernière version du rapport du jour (heure de New York) porte un
    statut absent. Figé à l'heure de génération.
- **Contrôles** : fenêtre 1/2/3/5/10 (défaut 5), présaison exclue/incluse
  (défaut : exclue en saison), multi-sélection d'équipes (mémorisée), seuil
  « habitués » (défaut 25 % DD), matchs de saison min. (20), minutes récentes
  min., recherche ; tri sur potentiel / opportunité / cote ; 300 lignes max.
- **Ma liste** : base = `data/<ligue>/a_suivre.txt` (un nom ou un pid par
  ligne, `#` = commentaire ; nom introuvable/ambigu signalé). Les ajouts et
  retraits (étoile ☆/★, bouton de la fiche) sont stockés dans le
  `localStorage` du navigateur — une page locale ne peut pas écrire le
  fichier. « Exporter » télécharge un `a_suivre.txt` complet (pids + nom en
  commentaire) à remettre dans `data/<ligue>/` ; « Revenir au fichier » efface
  les modifications locales.

### 6.4 Ce soir (algo)

- **Données** : `slate_prediction` à partir de la veille (bilan de la nuit +
  soirées à venir), à défaut la dernière soirée ; cotes de
  `cotes/<ligue>/cotes_JJ-MM-AA_3books.csv` rapprochées par nom normalisé
  (`normaliser_nom`).
- **Verdict calculé en Python** (`run_reference_html.py`) :
  `seg` = archétype `big` ET 20 ≤ minutes prévues ≤ 34 ;
  `PARI` = `seg` ET (Winamax ou Unibet ou Betclic) ≥ `cote_mini` (lue en
  base). bet365 affiché « hors », jamais dans le verdict. Le JS ajoute les
  libellés « value hors segment » et « value bet365 seulement ».
- **Rendu** : une section par soirée, paris en tête puis tri par P ; cotes
  ≥ cote mini en vert ; colonne Résultat (✅/❌ pts/reb/ast, minutes) dès
  qu'une soirée est soldée ; note par soirée (nombre de paris, bilan, joueurs
  du CSV écartés faute de correspondance dans la liste).

### 6.5 Bilan

- **Données** : toutes les lignes `slate_prediction` soldées (`bilan_at` non
  nul) + fichiers de cotes de chaque date.
- **Calcul** : `bilan.paris_protocole` (mêmes conditions que « Ce soir »,
  cote mini recalculée depuis `p_dd_joue`, meilleur prix des trois
  opérateurs §1, mise 1 u ; non-partant = VOID) puis `bilan.resume` :
  par soirée (paris, DD, attendus, P&L, cumul, Kelly 1/8 hypothétique),
  total, Winamax seul, sans cotes ≥ 15, σ du nombre de DD attendus, et vue
  **hors protocole** avec bet365 (jamais mêlée à la mesure).
- Paper trading de la règle, en unités : aucun pari réel. Décision du protocole à 200 paris.

## 7. Déroulé pour obtenir la page « finale » d'une soirée

1. **Gabarit** (programme + candidats) :
   `python scripts/prep_slate_template.py` → `cotes/nba/Côtes_de_la_nuit_NBA_JJ-MM-AA_gabarit.txt`.
2. *(facultatif)* **Aperçu sans cotes** :
   `python scripts/run_slate_pregame.py "<gabarit>" AAAA-MM-JJ --apercu` →
   P(DD) et cote mini dans `slate_prediction`, `cote_carte` NULL.
3. **Cotes** : CSV `cotes/nba/cotes_JJ-MM-AA_3books.csv`
   (`match,joueur,winamax,unibet,betclic,bet365`, point décimal).
4. **Carte de l'algo** depuis le CSV : `bilan.carte_depuis_csv(chemin)`
   (appel à la main, pas de script dédié ; ne jamais faire de `.replace` sur
   la ligne entière) → `Côtes_de_la_nuit_NBA_JJ-MM-AA.txt`.
5. **Liste pré-match** : `python scripts/run_slate_pregame.py "<carte>" AAAA-MM-JJ`
   (lire le CONTRÔLE DES LIGNES ; contrôle manuel des transferts). Relancer
   après le dernier rapport d'absence : l'upsert (date, joueur) écrase la
   version précédente.
6. **Page** : `python scripts/run_reference_html.py`.
7. **Lendemain** : `run_morning_routine.py` (ingestion + `run_slate_bilan.py`
   des soirées en attente), puis `run_reference_html.py` (colonne Résultat et
   Bilan) et `run_analyse_protocole.py` (`reports/nba/bilan_analyse.txt`).

Aucune des étapes 5-7 n'est automatisée depuis le 03/11.

## 8. Stockage navigateur

| Clé `localStorage` | Contenu |
|---|---|
| `ddvalue.liste.<ligue>` | `{a: [pids ajoutés], r: [pids retirés]}` par rapport à `a_suivre.txt` |
| `ddvalue.equipes.<ligue>` | Équipes cochées dans le filtre d'À suivre |

Propres à un navigateur et à une origine : `file://` et
`http://127.0.0.1:8765` ne partagent pas le même stockage. L'export est la
seule sauvegarde.

## 9. Couverture de tests et points faibles connus

- **Testé** (synthétique) : `tableau_joueurs`, `reperage` (dont cote seuil,
  hors zone, transfert, colonne `vu`), `historique_avant` (mêmes définitions
  que `reperage`), `absents_rotation`, `paris_protocole`, `resume`,
  `mise_kelly`, `carte_depuis_csv`.
- **Non testé** : `run_reference_html.py` lui-même (assemblage, index des
  tableaux positionnels) et tout le JS du gabarit. Un décalage d'index entre
  Python et JS ne serait attrapé par aucune suite.
- **Règle du protocole implémentée deux fois** : verdict « PARI » de « Ce
  soir » (Python du générateur, cote mini lue en base) et
  `bilan.paris_protocole` (cote mini recalculée). Même formule aujourd'hui ;
  toute évolution de la règle doit toucher les deux.
- **Incohérences relevées en écrivant ce document (non corrigées)** :
  - la docstring de `analysis/bilan.py` parle encore de « Winamax / Unibet »
    et de « deux opérateurs », alors que le code inclut Betclic depuis le
    28/10 ;
  - le gabarit écrit en dur `data/nba/a_suivre.txt` et `reports/nba/joueurs.html`
    (texte de « Ma liste » et en-tête d'export) : faux sous `DDVALUE_LEAGUE=wnba` ;
  - `maj_joueurs.bat` ne lance pas `run_analyse_protocole.py` (seul
    `task_joueurs.bat`, désactivé, le faisait).

## 10. Modifier la page — où toucher

| Changement | Fichiers |
|---|---|
| Nouvelle colonne dans un onglet | Calcul dans `reference.py`/`bilan.py` (+ test), ajout **en fin** du tableau dans `run_reference_html.py`, lecture de l'index dans le gabarit |
| Nouveau paramètre (seuil, fenêtre) | `config.py` ou `leagues/<ligue>.py` (règle 7), exposé via `meta.reperage` si le JS l'affiche |
| Nouvel onglet | Bouton `data-vue` dans `nav.tabs`, conteneur `#vue-<x>` (+ `#ctl-<x>`), fonction `rendre<X>()`, branche dans le gestionnaire d'onglets ; données sous une nouvelle clé de `donnees` |
| Nouvel opérateur | `bilan.COLONNES_COTES` / `BOOKS_PROTOCOLE` (§1 du pré-enregistrement : seuls Winamax, Unibet, Betclic comptent), colonne CSV, verdict du générateur, en-têtes du gabarit |

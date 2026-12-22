# AGENTS.md — bhoonidhi-metadata

Ce document décrit le projet `bhoonidhi-metadata`, ses conventions de code, son périmètre et
son plan de développement. Il est destiné à tout agent (humain ou IA) qui contribue au dépôt.
Il est le miroir S-band de `AGENTS.md` du dépôt [`metadata-asf`](https://github.com/umr-lops/metadata-asf)
(les deux partagent le même schéma Parquet et la même architecture multi-missions).

---

## 1. Contexte : deux bases NISAR, un schéma

La mission NISAR a deux bandes, distribuées par deux fournisseurs différents :

| Bande | Fournisseur | API | Dépôt de collecte |
|---|---|---|---|
| **L-band** | ASF (Alaska Satellite Facility) | `asf_search` | `metadata-asf` |
| **S-band** | Bhoonidhi (NRSc, Inde) | STAC `POST /data/search` | **`bhoonidhi-metadata` (ce dépôt)** |

Les deux bases sont posées côte à côte dans le workbench Ifremer
(`/scale/project/lops-siam-sentinel1-workbench/data/ifremer/`) :

- `metadata_asf_nisar/daily_parquet_files/` — L-band (existant, ~400+ fichiers).
- `metadata_bhoonidhi_nisar/daily_parquet_files/` — S-band (ce dépôt).

**Contrat clé : le schéma Parquet de 9 colonnes est strictement identique** entre les deux
dépôts, pour que les deux catalogues NISAR se croisent ligne à ligne (cross-match). Toute
évolution de schéma doit être faite **en même temps dans les deux dépôts**, avec bump de version
majeure et note de migration.

---

## 2. Objectif du projet `bhoonidhi-metadata`

Fournir une bibliothèque Python 3 et une CLI pour interroger l'API Bhoonidhi (STAC) et exporter
les métadonnées des acquisitions **NISAR S-band** dans des **fichiers Parquet journaliers**,
plus des sous-commandes d'analyse en lecture seule (rapport HTML, colocalisation cyclones,
page index dashboard).

### Périmètre fonctionnel

- **Fournisseur** : Bhoonidhi (NRSc), via `POST https://bhoonidhi-api.nrsc.gov.in/data/search`.
- **Mission** : **NISAR** (S-band).
- **Types de produits NISAR ciblés** (scope du ticket) :
  - **L1 — RSLC** (collection STAC `NISAR_SSAR_RSLC`, `band_level` = `S1`)
  - **L2 — GSLC** (collection STAC `NISAR_SSAR_GSLC`, `band_level` = `S2`)
- **Zone géographique** : filtrage WKT configurable (par défaut polygone mondial — voir §13 sur
  le filtrage océan vs terre).
- **Sortie** : un fichier Parquet par jour `{mission}_ocean_YYYYMMDD.parquet`, avec les colonnes :
  - `granule_id` (str) — le STAC item id (nom de fichier produit NISAR)
  - `platform` (str) — ex. `NISAR`
  - `geometry` (str WKT) — footprint (GeoJSON → WKT)
  - `start_time` (datetime UTC) — `properties.datetime` (STAC standard sur ce catalogue)
  - `stop_time` (datetime UTC) — **décodé du token 12 du nom du granule** (pas de propriété STAC)
  - `polarization` (list[str]) — ex. `["VH", "VV"]`
  - `beam_mode` (str) — largeur de bande + mode de polarisation décodés du nom du granule
  - `product_type` (str) — ex. `RSLC`, `GSLC`
  - `processing_level` (str) — `L1`, `L2`

### Hors périmètre (explicitement)

- Téléchargement des produits.
- Traitement scientifique des données SAR (InSAR, calibration, etc.).
- Autres niveaux NISAR (RIFG, RUNW, GUNW, GCOV, GOFF, RRSD…) et autres bandes (L-band →
  `metadata-asf`).
- Les autres missions exposées par Bhoonidhi (GCOM, RISAT, SARAL, …) — l'architecture
  multi-missions les supporte, mais seul NISAR est configuré.

---

## 3. Conception multi-missions

L'API Bhoonidhi expose ~64 collections (toutes missions). L'architecture doit permettre
d'ajouter une mission **sans toucher au cœur du code**.

### Profils de mission

- Chaque mission est décrite par un **profil** (`MissionProfile`, dataclass) :
  - `name` — identifiant CLI (ex. `NISAR`)
  - `collections` — ids de collections STAC collectés (ex. `["NISAR_SSAR_RSLC", "NISAR_SSAR_GSLC"]`)
  - `supported_products` — liste de `(processing_level, product_type)`
  - `default_ocean_wkt` — WKT par défaut (si pertinent)
  - `platform` — valeur normalisée de la colonne `platform`
  - `band` — étiquette de bande (ex. `S`)
  - `decode_beam_mode` — callable optionnel dérivant `beam_mode` du `granule_id`
- Les profils vivent dans `src/bhoonidhi_metadata/profiles/` (un module par mission).
- Ajouter une mission = ajouter un module + un test + une entrée dans le registre.

### Registre de missions

```python
MISSIONS: dict[str, MissionProfile] = {
    "NISAR": nisar_profile,
}
```

### Décodage du nom de granule NISAR

Le nom de granule suit le pattern CATALYST (18 tokens séparés par `_`) :

```
NISAR_S1_PR_RSLC_038_156_A_147_1000_DVNA_A_20261222T012712_20261222T012725_P00500_N_P_I_001
 0    1  2   3   4    5  6   7    8      9     10  11               12               ...
```

- **Token 1** : `band_level` — `S1` (S-band RSLC), `S2` (S-band GSLC), `L1`/`L2` (L-band).
- **Tokens 4..7** : cycle, track, node (`A`/`D`), frame → composent le `datatake_id`.
- **Token 8** : `MODE` — code de largeur de bande (les 2 premiers chiffres = bande MHz ; ex.
  `1000` → 10 MHz, `2500` → 25 MHz, `3700` → 37 MHz).
- **Token 9** : `POLE` — mnémonique de polarisation (4 caractères : la première paire = le mode
  de la bande du produit, la seconde = l'autre bande, `NA` si N/A).
- **Tokens 11 & 12** : `start_time` et `stop_time` au format `YYYYMMDDTHHMMSS` (UTC).

> **Différence avec `metadata-asf`** : sur L-band, la première moitié du mnémonique POLE
> correspond à la bande L ; **sur S-band, la première moitié est la bande du produit lui-même**
> (vérifié en direct : `DVNA` avec `Polarization=DV`). Le décodeur doit donc lire la **première
> paire** du POLE pour S-band.

### Codes de polarisation

Le catalogue porte un code de mode (propriété STAC `Polarization`) **et** le mnémonique POLE du
nom. Les deux familles partagent les étiquettes :

| Code (STAC / POLE) | Étiquette | Lettres |
|---|---|---|
| `HH` / `SH` | single-pol HH | `[HH]` |
| `VV` / `SV` | single-pol VV | `[VV]` |
| `DH` | dual-pol HH/HV | `[HH, HV]` |
| `DV` | dual-pol VV/VH | `[VH, VV]` |
| `CP` / `CR` | compact-pol RH/RV | `[RH, RV]` |
| `QP` | quad-pol | `[HH, HV, VH, VV]` |

`CP`/`CR` (compact / hybrid circular) est **propre à la bande S**.

---

## 4. Interface CLI

Le package expose la commande `bhoonidhi-metadata` avec **quatre sous-commandes** :

### `harvest`

| Option | Type | Requis | Description |
|---|---|---|---|
| `--mission` | `str` | non | Mission cible (défaut : `NISAR`) |
| `--outputdir` | `Path` | oui | Répertoire de sortie des Parquet |
| `--log-verbosity` | `str` | non | `DEBUG` \| `INFO` \| `WARNING` \| `ERROR` (défaut : `INFO`) |
| `--start` | `str` | oui* | Premier jour de la fenêtre, `YYYY-MM-DD` |
| `--stop` | `str` | non | Dernier jour (inclus, défaut : `--start`) |
| `--overwrite` | flag | non | Ré-harvester et fusionner les jours existants |
| `--conf` | `Path` | non | Fichier de configuration YAML |

\* `--start` omissible seulement si `date_range` est défini dans `--conf`.

Priorité : `CLI > fichier --conf > valeurs par défaut du profil de mission`.

### `report` / `cyclones` / `dashboard`

Sous-commandes **en lecture seule** (aucun appel à l'API Bhoonidhi, sauf `cyclones` qui joint
l'API CyclObs). Voir le `README.md` pour les options exactes.

### Codes de sortie (convention `metadata-asf`)

- `0` — succès (y compris une journée sans produit, ou un ensemble de colocalisations vide).
- `1` — erreur d'exécution (API injoignable, échec écriture…).
- `2` — usage invalide (date mal formée, mission inconnue, entrée manquante, config invalide).

---

## 5. Stack technique

- **Python** ≥ 3.10
- **Runtime** :
  - `requests` — client HTTP vers l'API Bhoonidhi STAC et l'API CyclObs
  - `pandas` — manipulation tabulaire
  - `pyarrow` — écriture Parquet
  - `pydantic` (v2) — validation config & credentials
  - `pyyaml` — lecture des fichiers `--conf` et `credentials`
  - `shapely` — conversion GeoJSON → WKT, géométrie (land/ocean, distances)
  - `tenacity` — retry exponentiel sur les appels API
  - `tqdm` — barres de progression
  - `matplotlib` — figures des rapports HTML (rendues côté serveur, PNG intégrés en base64)
- **Dev** : `ruff`, `black`, `mypy`, `pytest`, `pytest-cov`, `pre-commit`
- **Logging** : module `logging` standard, sortie sur `stdout`.

> **Pas de dépendance de téléchargement.** Ce dépôt est en lecture seule : aucune I/O de
> produits lourds, aucun secret hors du fichier credentials dédié.

---

## 6. Authentification Bhoonidhi

- **Grant** : OAuth 2.0 password — `POST /auth/token` avec
  `{"userId": ..., "password": ..., "grant_type": "password"}`.
- **Tokens** : access token court (`expires_in` ≈ 1200 s) + refresh token long.
- **Rate limit** : 20 requêtes/heure par IP sur `/auth/token` → le token est **toujours mis en
  cache fichier** (JSON atomique, tmp + rename), jamais re-demandé par appel.
- **Refresh** : quand le token en cache approche de son expiration, le grant `refresh_token` est
  tenté d'abord ; en cas d'échec, retour au grant password.
- **401 sur un appel data** : invalidation du token + une seule ré-authentification ; un second
  401 est fatal (credentials erronés ou IP non whitelistée).
- **Le token doit être caché en fichier** (`TokenManager`), jamais dans le code, la config
  principale, les logs ou l'image container.

---

## 7. Contrat d'interface (schéma Parquet)

### API Python publique garantie

```python
from pathlib import Path
import datetime as dt

from bhoonidhi_metadata import search, extract, export
from bhoonidhi_metadata.config import config_from_yaml

config = config_from_yaml(Path("config.yaml"))
client = search.build_client(config)

# 1. Recherche — renvoie des items STAC bruts (dict)
items: list[dict] = search.search(
    client=client,
    mission="NISAR",
    start=dt.date(2026, 7, 14),
    end=dt.date(2026, 7, 31),
)

# 2. Extraction — renvoie un DataFrame normalisé
df = extract.to_dataframe(items, mission="NISAR")

# 3. Export — écrit les Parquet journaliers
written: list[Path] = export.write_daily_parquet(df, output_dir=Path("./out"), mission="NISAR")
```

### Schéma Parquet garanti

- Les 9 colonnes de §2, types stables (identiques à `metadata-asf`).
- Nom de fichier : `{mission}_ocean_YYYYMMDD.parquet`.
- `engine="pyarrow"`, `compression="snappy"`, `index=False`, UTC partout.
- Toute évolution de schéma = bump de version majeure + note de migration **+ rétro-propagation
  dans `metadata-asf`**.

### Ce que le consommateur ne doit PAS attendre de `bhoonidhi_metadata`

- Résolution de credentials, téléchargement, reprise, checksum.
- Appels concurrents ou asynchrones (la pagination est séquentielle, fenêtrage par demi-fenêtre).

---

## 8. Structure du dépôt

```text
bhoonidhi-metadata/
├── AGENTS.md
├── README.md
├── Makefile
├── pyproject.toml
├── .pre-commit-config.yaml
├── config.example.yaml
├── credentials.example.yaml
├── apptainer.def
├── src/
│   └── bhoonidhi_metadata/
│       ├── __init__.py          # version + réexport de l'API publique
│       ├── cli.py               # argparse + orchestration main() (4 sous-commandes)
│       ├── config.py            # modèle Pydantic Config
│       ├── credentials.py       # modèle Pydantic Credentials (fichier dédié)
│       ├── auth.py              # TokenManager (password/refresh, cache fichier)
│       ├── client.py            # BhoonidhiClient STAC (throttle, retry, 401, split window)
│       ├── search.py            # build_client + search (profil + client + fenêtrage)
│       ├── extract.py           # items STAC[] -> DataFrame normalisé
│       ├── export.py            # DataFrame -> Parquet journalier (union-merge)
│       ├── report.py            # rapport HTML auto-portant sur un catalogue
│       ├── cyclones.py          # colocalisation NISAR × cyclones (CyclObs)
│       ├── dashboard.py         # page index sur les catalogues Ifremer
│       ├── utils.py             # utc_datetime, setup_logging
│       ├── profiles/
│       │   ├── __init__.py      # registre MISSIONS + get_profile
│       │   ├── base.py          # MissionProfile (dataclass)
│       │   └── nisar.py         # profil NISAR S-band + décodeur de nom de granule
│       └── assets/
│           ├── nisar_logo.png   # logo NISAR (embed base64 dans les rapports)
│           └── land_110m.geojson  # Natural Earth 1:110m land (test terre/ocean)
└── tests/
    ├── conftest.py
    └── test_*.py
```

---

## 9. Conventions de code

- **Style** : `black` (line-length 100) + `ruff` (select `E,F,I,UP,B,SIM`).
- **Typage** : annotations obligatoires sur toutes les fonctions publiques ; `mypy --strict` doit
  passer sur `src/` et `tests/`.
- **Imports** : triés par `ruff` (isort intégré).
- **Logging** : `logger = logging.getLogger(__name__)` par module. Aucun `print()` sauf dans
  `cli.py` pour le résumé final.
- **Erreurs** : exceptions explicites, jamais de `except:` nu.
- **Docstrings** : format Google, en anglais.
- **Pas de code mort** : imports et variables inutilisés supprimés.
- **tqdm** : `tqdm(..., disable=not sys.stdout.isatty())` pour ne pas polluer les logs CI.
- **Aucun secret dans le code, la config principale, les logs ou l'image container.**

---

## 10. Déploiement (HPC Datarmor / Airflow)

- **SIF** : `apptainer build bhoonidhi-metadata_<date>.sif apptainer.def` →
  `/scale/project/lops-siam-airflow/envs_exploit/apptainer/` (+ `.sha256`).
- **Config** : `/scale/project/lops-siam-airflow/configs_exploit/bhoonidhi-metadata/`
  (fichier credentials lisible par l'utilisateur SLURM, comme `metadata-asf_*.yaml`).
- **DAG** : `gitlab.ifremer.fr/lops-sys/airflow-aas-dags-siam` →
  `dags/nisar/nisar_bhoonidhi_metadata_collect.py` (pattern `nisar_asf_metadata_collect.py` :
  `SlurmSingularityOperator`, fenêtrage D-20..D avec `--overwrite`, run_as_user=210936,
  supplemental_groups=[10158], partition `cpu`).
- **Parquet cible** :
  `/scale/project/lops-siam-sentinel1-workbench/data/ifremer/metadata_bhoonidhi_nisar/daily_parquet_files`.
- **Rapports** : sous `/legacy/project/cersat/public/cache/public/http/tmp/`.

---

## 11. Checklist avant commit

- [ ] `ruff check .` passe
- [ ] `black --check .` passe
- [ ] `mypy --strict src tests` passe
- [ ] `pytest` passe (couverture cible ≥ 80 %)
- [ ] Aucun `print()` résiduel (hors `cli.py`)
- [ ] Aucun secret, aucune clé API dans le code
- [ ] Docstrings à jour sur les fonctions publiques modifiées
- [ ] Le schéma Parquet n'a pas changé sans bump de version (+ rétro-propagation `metadata-asf`)
- [ ] `AGENTS.md` mis à jour si le périmètre change

---

## 12. Points d'attention (spécifique Bhoonidhi / S-band)

- **API host** : `bhoonidhi-api.nrsc.gov.in` (rapide, reachable depuis l'HPC). L'hôte web
  `bhoonidhi.nrsc.gov.in` a un handshake TLS lent (~60 s). Toujours viser l'hôte **API**.
- **"No results" = HTTP 404** : le catalogue répond
  `{"ErrorCode":"404","Description":"NO RESULTS FOUND"}` (HTTP 404) quand une fenêtre ne matche
  aucun item. À traiter comme un **résultat vide**, pas comme une erreur.
- **Pagination** : le lien `rel="next"` du STAC est **cassé** (URL de base nue, sans token).
  Ne jamais le suivre. Implémenter la pagination en **scindant la fenêtre temporelle en deux**
  quand `returned == limit` (500), récursivement sur les bornes de jour.
- **Rate limit search** : 3 req/s par IP → throttle client (~0.4 s entre requêtes), backoff 60 s
  sur HTTP 429.
- **Disponibilité des données S-band** : premiers produits RSLC le **2026-07-14** ; ~44 RSLC +
  ~44 GSLC items/jour globalement (tient dans une page de 500 par jour/collection).
- **RSLC et GSLC arrivent en paires** (même track/frame/datetime, token1 `S1` vs `S2`).
- **Fuseaux horaires** : toujours UTC.
- **WKT océanique** : le polygone mondial `-180..180 / -90..90` inclut les terres. Le profil
  NISAR utilise ce polygone par défaut ; un vrai filtrage océanique (négatif des land polygons)
  est une raffinement à prévoir.
- **Cyclones** : API `https://cyclobs.ifremer.fr/app/api/track` (CSV ; params `sid,
  source=atcf|sfmr, freq(min, min 15), name, min_date, max_date, year, include_cols`).
  `dtk_dt_min` est en **heures** (signé, négatif = granule avant le point track).

---

## 13. Schéma du flux d'exécution (`harvest`)

```text
┌────────────────────┐
│ Parse CLI + conf   │
└─────────┬──────────┘
          ▼
┌──────────────────────────┐
│ Résolution profil mission│
└─────────┬────────────────┘
          ▼
┌────────────────────┐
│ Config logging     │
└─────────┬──────────┘
          ▼
┌────────────────────┐
│ build_client (auth)│── TokenManager (cache fichier)
└─────────┬──────────┘
          ▼
┌────────────────────┐
│ Boucle sur dates   │──(tqdm)──▶┌──────────────────┐
└─────────┬──────────┘           │ search STAC      │
          │                      │ (split window)   │
          │                      └────────┬─────────┘
          │                               ▼
          │                      ┌──────────────────┐
          │                      │ extract → DF     │
          │                      └────────┬─────────┘
          ▼                               ▼
┌────────────────────┐           ┌──────────────────┐
│ Group by date      │◀──────────│ DataFrame du jour│
└─────────┬──────────┘           └──────────────────┘
          ▼
┌────────────────────┐
│ Write Parquet/jour │──▶ {mission}_ocean_YYYYMMDD.parquet (union-merge si --overwrite)
└─────────┬──────────┘
          ▼
┌────────────────────┐
│ Log résumé final   │
└────────────────────┘
```

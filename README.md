# SocialMetrics AI — API d'Analyse de Sentiments

API Flask permettant d'évaluer le sentiment de tweets grâce à un modèle de
régression logistique (scikit-learn), avec stockage des données annotées
dans MySQL et ré-entraînement hebdomadaire automatisé.

> Projet réalisé pour le TP Final — client fictif : Daunale Treupe.

## Sommaire

- [Architecture](#architecture)
- [Installation](#installation)
- [Configuration de la base de données](#configuration-de-la-base-de-données)
- [Entraînement du modèle](#entraînement-du-modèle)
- [Lancer l'API](#lancer-lapi)
- [Utilisation de l'API](#utilisation-de-lapi)
- [Gestion des erreurs](#gestion-des-erreurs)
- [Ré-entraînement automatique](#ré-entraînement-automatique)
- [Évaluation du modèle](#évaluation-du-modèle)
- [Structure du projet](#structure-du-projet)

## Architecture

```
Client HTTP  →  Flask API (/analyze)  →  Modèle LogisticRegression (TF-IDF)
                                              ↑
                                     scripts/train_model.py
                                              ↑
                                    Table MySQL `tweets`
                                              ↑
                              scripts/retrain.py (cronjob hebdomadaire)
```

Le modèle est entraîné à prédire une étiquette parmi `positive`, `negative`,
`neutral` (dérivée des colonnes `positive`/`negative` de la table `tweets`).
Le score renvoyé par l'API est calculé comme `P(positive) - P(negative)`,
ce qui donne un score continu entre -1 et 1 tout en permettant de générer
séparément une matrice de confusion "positive" et une matrice "negative".

## Installation

Prérequis : Python 3.10+, MySQL 8+, `pip`.

```bash
git clone <url-du-repo>
cd sentiment-api

python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# Édite .env avec tes identifiants MySQL
```

## Configuration de la base de données

1. Crée la base et la table `tweets` :

   ```bash
   mysql -u root -p < scripts/setup_db.sql
   ```

   Structure de la table :

   | Colonne  | Type      | Description                          |
   |----------|-----------|---------------------------------------|
   | id       | INT       | Identifiant unique (auto-incrémenté)  |
   | text     | TEXT      | Contenu du tweet                      |
   | positive | TINYINT(1)| 1 si le tweet est jugé positif        |
   | negative | TINYINT(1)| 1 si le tweet est jugé négatif        |

   Un tweet où `positive=0` et `negative=0` est considéré comme neutre.

2. (Optionnel) Génère un jeu de données synthétique de démonstration et
   charge-le dans la base :

   ```bash
   python scripts/generate_dataset.py   # crée data/tweets_dataset.csv
   python scripts/seed_db.py            # insère le CSV dans MySQL
   ```

   Si tu as déjà tes propres tweets annotés, ignore ces deux scripts et
   insère directement tes données dans la table `tweets` (colonnes `text`,
   `positive`, `negative`).

> **Mode dégradé :** si MySQL n'est pas accessible, `train_model.py` et
> `evaluate.py` retombent automatiquement sur `data/tweets_dataset.csv`
> pour permettre de tester le projet sans base de données montée.

## Entraînement du modèle

```bash
python scripts/train_model.py
```

Ce script charge les tweets annotés depuis MySQL, entraîne la
`LogisticRegression` sur un `TfidfVectorizer` (unigrammes + bigrammes), et
sauvegarde le modèle dans `models/sentiment_model.joblib` ainsi que le
vectorizer dans `models/vectorizer.joblib`.

## Lancer l'API

```bash
python -m app.api
# ou : flask --app app.api run --port 5000
```

L'API démarre sur `http://localhost:5000` (port configurable via `.env`).

## Utilisation de l'API

### `POST /analyze`

**Requête** (`Content-Type: application/json`) :

```json
{
  "tweets": [
    "J'adore ce produit, incroyable !",
    "Je déteste ce service, catastrophique"
  ]
}
```

Le format `["tweet1", "tweet2"]` (tableau brut) est également accepté.

**Réponse** (`200 OK`) :

```json
{
  "J'adore ce produit, incroyable !": 0.82,
  "Je déteste ce service, catastrophique": -0.76
}
```

Chaque score est compris entre **-1** (très négatif) et **1** (très positif).

**Exemple avec `curl` :**

```bash
curl -X POST http://localhost:5000/analyze \
  -H "Content-Type: application/json" \
  -d '{"tweets": ["Super produit !", "Vraiment déçu du service"]}'
```

### `GET /health`

Vérifie que l'API, le modèle et la connexion MySQL fonctionnent :

```json
{ "status": "ok", "model_loaded": true, "database_connected": true }
```

## Gestion des erreurs

| Cas                                         | Code | Message                                                        |
|----------------------------------------------|------|------------------------------------------------------------------|
| Corps de requête absent ou non-JSON          | 400  | "Le corps de la requête doit être au format JSON."               |
| Clé `tweets` manquante / format invalide     | 400  | "Format invalide. Attendu : ..."                                 |
| Liste vide                                   | 400  | "La liste de tweets est vide."                                   |
| Élément non-string dans la liste             | 400  | "Chaque élément de la liste doit être une chaîne de caractères." |
| Tweet vide ou uniquement des espaces         | 400  | "Un ou plusieurs tweets sont vides..."                            |
| Modèle non entraîné / indisponible           | 503  | "Le modèle n'est pas encore entraîné..."                          |
| Erreur interne pendant la prédiction         | 500  | "Erreur lors du calcul du score de sentiment."                   |
| Endpoint ou méthode HTTP incorrecte          | 404/405 | Message générique                                              |

## Ré-entraînement automatique

Le modèle doit être ré-entraîné **chaque semaine** avec les données les
plus récentes de la table `tweets`. Deux options sont fournies :

### Option A — Cronjob système (recommandé en production)

```bash
crontab -e
```

Ajoute la ligne suivante pour lancer le ré-entraînement tous les lundis à
3h du matin :

```
0 3 * * 1 /chemin/vers/venv/bin/python /chemin/vers/sentiment-api/scripts/retrain.py >> /chemin/vers/sentiment-api/logs/retrain_cron.log 2>&1
```

### Option B — Planificateur Python (`schedule`)

Utile si l'environnement d'hébergement ne permet pas de configurer de
crontab :

```bash
nohup python scripts/scheduler.py &
```

Dans les deux cas, `scripts/retrain.py` :
1. récupère l'ensemble des tweets annotés en base,
2. ré-entraîne la `LogisticRegression`,
3. écrase le modèle existant (`models/sentiment_model.joblib`),
4. journalise l'opération dans `logs/retrain.log`.

L'API n'a pas besoin d'être redémarrée manuellement : il suffit de
recharger le modèle (ex. via un redémarrage léger du service, ou en
adaptant `app/api.py` pour recharger le modèle périodiquement).

## Évaluation du modèle

```bash
python scripts/evaluate.py
```

Ce script :
- sépare les données en 75% entraînement / 25% validation,
- calcule une matrice de confusion pour les prédictions **positives**
  (positive vs autre) et une pour les prédictions **négatives** (negative
  vs autre), sauvegardées dans `reports/confusion_matrix_positive.png` et
  `reports/confusion_matrix_negative.png`,
- calcule précision, rappel et F1-score par classe (`reports/metrics.json`
  et `reports/classification_report.txt`).

Le rapport d'évaluation complet (matrices, analyse, recommandations) se
trouve dans **`reports/rapport_evaluation.pdf`**.

## Structure du projet

```
sentiment-api/
├── app/
│   ├── api.py            # Application Flask (endpoint /analyze, /health)
│   ├── config.py         # Configuration (variables d'environnement)
│   ├── db.py             # Connexion et requêtes MySQL
│   └── model.py          # Modèle LogisticRegression + TF-IDF
├── scripts/
│   ├── setup_db.sql          # Création de la base et de la table `tweets`
│   ├── generate_dataset.py   # Génère un dataset synthétique de démo
│   ├── seed_db.py             # Charge le CSV dans MySQL
│   ├── train_model.py         # Entraînement initial du modèle
│   ├── retrain.py             # Script de ré-entraînement (cronjob)
│   ├── scheduler.py           # Alternative au cron via `schedule`
│   └── evaluate.py            # Évaluation + matrices de confusion
├── data/
│   └── tweets_dataset.csv    # Dataset de démonstration (fallback)
├── models/                    # Modèle entraîné (généré, non versionné)
├── reports/                    # Matrices de confusion, métriques, PDF
├── requirements.txt
├── .env.example
└── README.md
```

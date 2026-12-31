# PharmaStock : prévision de la consommation de médicaments et optimisation des stocks

Projet réalisé dans le cadre du hackathon PharmaStock, à partir des données de consommation de la pharmacie de l'Hôpital Général Universitaire de Cocody.

**Équipe** : GBAH KAPEU FABIEN (chef d'équipe), TOURE MAMADOU, YEO TENEGNIGUI

## Objectif

À partir de l'historique de consommation journalière du 1er janvier 2022 au 31 mai 2024, il s'agit de :

1. prévoir la consommation de juin 2024 pour les 59 couples médicament × service (1 770 lignes à prévoir, évaluées avec le RMSE) ;
2. utiliser ces prévisions pour proposer une gestion des stocks et des recommandations à la pharmacie.

## Organisation du dépôt

```
Pharmastock/
├── README.md
├── requirements.txt                    versions des librairies utilisées
├── pharmastock_train.csv               historique de consommation (janvier 2022 à mai 2024)
├── pharmastock_test.csv                lignes à prévoir (juin 2024)
├── pharmastock_data_dictionary.csv     description des colonnes
├── notebooks/
│   └── nbk_01.ipynb                    notebook principal : exploration, modélisation, évaluation, stocks
└── outputs/
    ├── reference/
    │   └── submission_score_1.148789.csv   meilleure soumission, utilisée pour vérifier la reproductibilité
    └── nbk_01/                         fichiers produits par le notebook
        ├── submission.csv
        ├── previsions_juin_2024_detail.csv
        ├── plan_stock_juin_2024.csv
        └── risques_par_medicament.csv
```

Chaque notebook écrit ses résultats dans son propre dossier `outputs/<nom_du_notebook>/`, ce qui permet de comparer plusieurs versions sans écraser les fichiers.

## Installation

Le projet a été développé avec Python 3.14.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Exécution

Depuis la racine du projet :

```bash
jupyter notebook notebooks/nbk_01.ipynb
```

puis `Kernel > Restart & Run All`. Le notebook peut aussi être exécuté en ligne de commande :

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/nbk_01.ipynb
```

L'exécution complète prend environ deux minutes. Le notebook ne contient aucune étape aléatoire : il régénère exactement le fichier de soumission de référence, ce qu'il vérifie lui-même à la section 7.2.

## Démarche

Le notebook suit les étapes suivantes.

1. **Audit et préparation des données** (section 2). Le fichier contient plusieurs anomalies de saisie : trois formats de date (dont un format ambigu qui n'a pas le même sens dans le train et dans le test), des codes médicament et service mal écrits, 156 doublons, des quantités négatives (erreurs de signe) et des quantités 8 fois trop grandes (erreurs d'unité). Chaque correction est justifiée par une vérification sur les données.
2. **Analyse exploratoire** (section 3). La consommation suit une saisonnalité en trois paliers (haute de novembre à février, basse de juin à août), baisse d'environ 25 % le week-end et augmente d'environ 11 % par an. Ces profils sont les mêmes pour tous les médicaments et tous les services. Une fois cette structure retirée, il ne reste qu'un bruit indépendant d'un jour à l'autre.
3. **Protocole d'évaluation** (section 4). Validation glissante sur 10 mois : à chaque date de coupure, le modèle est entraîné sur le passé et prévoit les 30 jours suivants. Il est comparé à deux méthodes de référence (moyenne des 28 derniers jours, même mois de l'année précédente).
4. **Modélisation** (section 5). Modèle de la forme *niveau × saison × week-end × tendance + c*, estimé par maximum de vraisemblance de Poisson sur l'ensemble des séries. La constante c ≈ −0,5 correspond à la troncature des quantités à l'entier inférieur, et les 59 séries sont regroupées en 10 niveaux distincts. Le modèle final compte 15 paramètres.
5. **Résultats de validation** (section 6). Analyse de l'apport de chaque composante, du biais, de l'erreur selon l'horizon et de la calibration.
6. **Prévision de juin 2024** (section 7). Entraînement sur tout l'historique et création du fichier de soumission.
7. **Optimisation des stocks** (section 8). Politique de commande à révision périodique, dont le stock de sécurité est calculé à partir de l'incertitude de la prévision, puis simulation jour par jour sur juin 2023 – mai 2024.
8. **Risques et recommandations** (section 9). Analyse par médicament et recommandations pour la pharmacie.

## Principaux résultats

Validation glissante (RMSE moyen sur 10 périodes de 30 jours) :

| Méthode | RMSE |
|---|---|
| Moyenne des 28 derniers jours | 1,806 |
| Même mois l'année précédente × croissance | 1,456 |
| Modèle retenu | 1,419 |

Le modèle reste sans biais d'un mois à l'autre, son erreur ne dépend pas de l'horizon et il fait pratiquement aussi bien qu'un modèle entraîné sur les mois à prévoir : l'erreur restante correspond au bruit imprévisible des données.

Score public de la soumission : **1,148789**.

Simulation de la gestion des stocks sur 12 mois (22 médicaments) :

| Politique | Taux de service | Jours-médicament en rupture | Stock moyen |
|---|---|---|---|
| Basée sur la prévision | 99,99 % | 8 | 4,0 jours |
| Moyenne mobile 28 jours | 99,03 % | 125 | 4,6 jours |
| Niveau fixe annuel | 95,80 % | 456 | 4,7 jours |

Pour juin 2024, la consommation prévue est inférieure d'environ 17 % à celle de mai : la principale recommandation est de réduire les niveaux de commande dès le début du mois.

## Fichiers produits

| Fichier | Contenu |
|---|---|
| `submission.csv` | prévisions au format de la plateforme (`id`, `prediction`) |
| `previsions_juin_2024_detail.csv` | prévisions avec date, médicament et service |
| `plan_stock_juin_2024.csv` | niveau cible, stock de sécurité et point de commande par médicament |
| `risques_par_medicament.csv` | indicateurs de risque de rupture et de surstock par médicament |

## Limites

Les données ne contiennent ni niveaux de stock, ni délais de livraison, ni prix, ni dates de péremption. Les paramètres de la politique de stock (délai de 7 jours, commande hebdomadaire, taux de service par classe ABC) sont donc des hypothèses à valider avec la pharmacie. Les limites et les pistes d'amélioration sont détaillées à la section 10 du notebook.

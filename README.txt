Projet de Classification Machine Learning — Prédiction du Défaut de Paiement & Support de Cours

Bienvenue dans ce dépôt GitHub ! Ce projet a été réalisé dans le cadre du cours de Machine Learning (module Big Data & IA2). Ce dépôt regroupe à la fois les ressources théoriques du cours (cours et activités pratiques) et l'application pratique que j'ai développée pour prédire le défaut de paiement de clients de cartes de crédit.

============================================================
📂 Structure du Dépôt
============================================================

Le dépôt est organisé de la manière suivante :

* Cours Théoriques (PDF) :
  - ML_Chapitre1_Fondements_ML.pdf : Chapitre 1 — Fondements et concepts clés du Machine Learning.
  - ML_Chapitre2_data_prep_model_train_eval.pdf : Chapitre 2 — Préparation des données, entraînement et métriques d'évaluation.
  - ML_Chapitre3_Pipelines_et_Tuning_des_Hyperparametres.pdf : Chapitre 3 — Utilisation des pipelines Scikit-Learn et optimisation des hyperparamètres (GridSearchCV).

* Activités Pratiques (Notebooks de cours) :
  - activit-2-1-division-donnees-ml-1.ipynb : Exercices pratiques sur la division des données (train/test split stratifié).
  - activit-2-2-preparation-entrainement-evaluation.ipynb : Travaux pratiques sur le pré-traitement, l'entraînement et l'évaluation des modèles de base.
  - activit-ml-preparation-donnees1.ipynb : Activité guidée sur le nettoyage et l'ingénierie des features (Feature Engineering).
  - activiter-3-1 (1).ipynb : Exercice pratique sur la mise en place de pipelines de traitement de bout en bout et la recherche sur grille.

* Application Principale / Projet de Classification (Notebook & Visualisations) :
  - ml proj.ipynb : Le notebook principal contenant l'ensemble de mon projet de Machine Learning appliqué à la prédiction de défaut de paiement.
  - charts/ : Répertoire contenant les graphiques et figures de performance générés à partir du projet (de chart_01.png à chart_13.png).

============================================================
📊 Présentation du Projet : Prédiction du Défaut de Paiement
============================================================

1. Objectif du Projet
L'objectif principal est de concevoir et d'optimiser un modèle de classification binaire capable de prédire si un client détiendra un défaut de paiement (default) le mois suivant.

2. Le Dataset
Le projet s'appuie sur le dataset de référence "Default of Credit Card Clients" (provenant de la plateforme UCI / Kaggle).
* Observations : 30 000 clients.
* Features (24 variables explicatives) :
  - LIMIT_BAL : Montant du crédit accordé.
  - Variables démographiques : Sexe (SEX), Niveau d'études (EDUCATION), Statut matrimonial (MARRIAGE), Âge (AGE).
  - Historique des paiements mensuels d'avril à septembre 2005 (PAY_0 à PAY_6).
  - Montant des factures mensuelles (BILL_AMT1 à BILL_AMT6).
  - Montant des règlements précédents (PAY_AMT1 à PAY_AMT6).
* Target (Variable cible) : default (1 = Défaut de paiement le mois suivant, 0 = Pas de défaut).

============================================================
🛠️ Méthodologie & Processus de Développement
============================================================

Le projet a été développé en suivant une démarche scientifique structurée en 6 grandes étapes :

Étape 1 : Exploration des Données (EDA)
Une analyse rigoureuse a été effectuée à l'aide de visualisations sauvegardées dans le dossier charts/ :
* Déséquilibre des classes : La variable cible est déséquilibrée avec 77,9% de clients sains (0) et 22,1% de clients en défaut (1). Ce point a nécessité une attention particulière lors de l'évaluation des modèles (focus sur l'AUC et le F1-Score plutôt que sur la simple Accuracy).
* Corrélations clés : Les variables de l'historique de paiement le plus récent (en particulier PAY_0 pour le mois de septembre) affichent la corrélation la plus élevée avec le risque de défaut.

Étape 2 : Pré-traitement & Division des Données
* Aucun valeur manquante n'a été détectée dans le dataset.
* Séparation en ensembles d'entraînement (80%) et de test (20%) via une méthode de split stratifié pour conserver la proportion de la variable cible.
* Application d'un pré-traitement robuste intégrant la normalisation des variables numériques (StandardScaler).

Étape 3 : Définition des Pipelines
Pour éviter toute fuite de données (Data Leakage) et garantir la robustesse des modèles, des pipelines d'entraînement structurés ont été mis en place avec Scikit-Learn. Quatre algorithmes de classification ont été comparés :
1. Régression Logistique (Modèle linéaire de référence)
2. Random Forest (Modèle d'ensemble de type bagging)
3. K-Nearest Neighbors (KNN) (Modèle basé sur la distance)
4. Gradient Boosting (Modèle d'ensemble de type boosting)

Étape 4 : Optimisation des Hyperparamètres (GridSearchCV)
Pour chaque pipeline, une recherche par grille (GridSearchCV) couplée à une validation croisée stratifiée à 5 plis (Stratified 5-Fold Cross-Validation) a été menée afin de trouver les meilleurs hyperparamètres (comme la profondeur de l'arbre, le taux d'apprentissage ou le nombre d'estimateurs).

Étape 5 : Évaluation et Comparaison des Modèles
Les modèles optimisés ont été évalués sur l'ensemble de test indépendant selon plusieurs métriques complémentaires.

============================================================
📈 Résultats et Comparaison des Modèles
============================================================

Voici le tableau comparatif des performances obtenues par les différents modèles sur l'ensemble de test :

- Logistic Regression:
  * Accuracy  : 80.83%
  * Precision : 69.73%
  * Recall    : 23.61%
  * F1-Score  : 35.27%
  * ROC AUC   : 0.7150

- Random Forest:
  * Accuracy  : 81.66%
  * Precision : 66.38%
  * Recall    : 34.61%
  * F1-Score  : 45.49%
  * ROC AUC   : 0.7748

- K-Nearest Neighbors (KNN):
  * Accuracy  : 80.56%
  * Precision : 61.15%
  * Recall    : 33.20%
  * F1-Score  : 43.03%
  * ROC AUC   : 0.7278

- Gradient Boosting (Optimal):
  * Accuracy  : 81.67%
  * Precision : 65.98%
  * Recall    : 35.36%
  * F1-Score  : 46.04%
  * ROC AUC   : 0.7786

============================================================
🏆 Choix du Modèle Optimal
============================================================

Le modèle retenu pour le déploiement est le Gradient Boosting Classifier.

Justification du choix :
1. Meilleure capacité discriminante : Il obtient le ROC AUC le plus élevé (0.7786), ce qui démontre sa supériorité pour classer correctement les clients à risque par rapport aux clients sains.
2. Compromis Précision/Rappel optimisé : Le F1-Score (0.4604) est le plus élevé, garantissant le meilleur équilibre possible entre la détection des vrais défauts et la limitation des fausses alertes.
3. Hyperparamètres optimaux :
   * learning_rate : 0.05
   * max_depth : 5
   * n_estimators : 100

Variables les plus importantes (Feature Importance) :
L'importance des features extraite du modèle de Gradient Boosting confirme que l'historique récent de remboursement du client (notamment PAY_0 et PAY_2) est le signal prédictif le plus fort, bien devant le montant du crédit accordé (LIMIT_BAL) ou l'âge du client.

============================================================
🚀 Comment Exécuter ce Projet ?
============================================================

### Prérequis
Assurez-vous d'avoir Python 3.8+ installé, ainsi que les packages suivants :
$ pip install numpy pandas matplotlib seaborn scikit-learn notebook

### Lancement
1. Téléchargez le fichier UCI_Credit_Card.csv (disponible sur Kaggle ou UCI) et placez-le dans le même dossier que le notebook.
2. Lancez l'interface Jupyter :
   $ jupyter notebook
3. Ouvrez et exécutez le notebook principal "ml proj.ipynb".

---
Ce dépôt démontre l'acquisition des compétences clés en Machine Learning : de la théorie à la modélisation avancée et à l'évaluation rigoureuse.

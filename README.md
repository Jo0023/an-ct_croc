# an-ct_croc – Projet MLOps & Vector Search sur Kubernetes

## Aperçu

Ce dépôt regroupe une série de travaux pratiques (labs) réalisés dans le cadre d'une formation avancée en Cloud, Data et MLOps. L'objectif final est de déployer une **application de recherche vectorielle** (FastAPI) couplée à un **pipeline d'entraînement de modèle ML** (MLflow, scikit-learn), le tout orchestré sur **Kubernetes** avec une gestion GitOps via **Argo CD**.

Le projet couvre l'ensemble du cycle de vie d'une application data :

- **Infrastructure** : Déploiement de services (Redis, Qdrant, Harbor, MLflow, JupyterHub) sur un cluster Kubernetes avec Ingress et TLS.
- **Développement** : API REST FastAPI pour l'indexation et la recherche de vecteurs.
- **MLOps** : Suivi d'expériences, de métriques et d'artefacts avec MLflow ; détection de **data drift** avec Evidently.
- **GitOps** : Déploiement automatisé et continu via Argo CD.

## Architecture du projet

Le dépôt est organisé en quatre labs progressifs, complétés par des manifestes Kubernetes finaux.

```text
an-ct_croc/
├── lab1/                # Configuration initiale du cluster (VMs, réseau)
├── lab2/                # Déploiement des services (Redis, Qdrant, Harbor) via Helm
├── lab3/                # Mise en place du serveur MLflow et de ses scripts
├── lab4/                # Application FastAPI, scripts d'entraînement ML et manifestes Argo CD
└── manifests/           # Manifestes Kubernetes finaux pour l'application vectorielle
```

### 🔬 Détail des labs

| Lab | Contenu principal | Technologies clés |
| :--- | :--- | :--- |
| **Lab 1** | Préparation de l'environnement (VMs `local`, `vm-1`, `vm-2`). | Infrastructure, Réseau |
| **Lab 2** | Déploiement des briques de base : Redis (cache), Qdrant (base vectorielle), Harbor (registre d'images) avec Ingress TLS. | Helm, Redis, Qdrant, Harbor, TLS |
| **Lab 3** | Installation et configuration du serveur de suivi d'expériences MLflow (accès `mlflow.labs.itmo.loc:5000`). | MLflow, Kubernetes |
| **Lab 4** | Développement de l'API `vector-app` et des scripts d'entraînement (Iris dataset), artefacts MLflow, drift Evidently, JupyterHub et déploiement continu avec Argo CD (`vector-app-tp4`). | FastAPI, scikit-learn, MLflow, Evidently, Argo CD, JupyterHub |

## Technologies utilisées

- **Orchestration** : Kubernetes, Helm, Argo CD
- **Backend** : FastAPI, Uvicorn
- **Bases de données** : Redis (cache), Qdrant (recherche vectorielle)
- **MLOps** : MLflow, scikit-learn, Evidently (data drift), Python (pickle)
- **Environnement interactif** : JupyterHub (Helm chart 4.3.1, JupyterHub 5.4.1)
- **Conteneurisation & registre** : Docker, Harbor (registre privé)
- **Sécurité & exposition** : Ingress, secrets TLS (`kubernetes.io/tls`)
- **Langages** : Python, YAML

## Prérequis

- Un cluster Kubernetes fonctionnel (Minikube, k3s, ou cluster cloud).
- `kubectl` configuré pour interagir avec le cluster.
- `helm` (pour les labs 2 et 3).
- Un serveur MLflow accessible (`http://mlflow.labs.itmo.loc:5000`).
- Python 3.9+ pour exécuter les scripts localement.

## Installation et déploiement

### 1. Cloner le dépôt

```bash
git clone https://github.com/Jo0023/an-ct_croc.git
cd an-ct_croc
```

### 2. Déployer les services (Lab 2)

Les fichiers `values.yaml` pour Redis, Qdrant et Harbor se trouvent dans `lab2/`. Utilisez-les avec Helm pour déployer les services sur votre cluster.

```bash
# Exemple de vérification des releases Helm
helm list -n default
# harbor    harbor-1.18.0    2.14.0
# qdrant    qdrant-1.15.5    v1.15.5
# redis     redis-3.2.2     8.2.2
```

![Cluster Helm, pods et ingress](docs/images/cluster-helm-ingress.png)

### 3. Configurer MLflow (Lab 3)

Le dossier `lab3/mlflow-setup` contient les manifestes nécessaires pour déployer le serveur MLflow. Assurez-vous que le serveur est accessible à l'adresse configurée dans les scripts (`http://mlflow.labs.itmo.loc:5000`).

### 4. Déployer l'application vectorielle et le pipeline ML (Lab 4)

L'application `vector-app` est définie dans `lab4/` et `manifests/`. Le déploiement est géré par Argo CD via le fichier `lab4/argocd-application.yaml`.

```bash
kubectl apply -f lab4/argocd-application.yaml
```

Argo CD synchronise automatiquement les manifestes du dossier `manifests/` (branche `main`) de l'application `vector-app-tp4`.

### 5. Environnement JupyterHub (optionnel)

Un environnement JupyterHub a également été déployé via Helm pour l'expérimentation interactive :

- Namespace : `jupyterhub`
- Helm chart : `jupyterhub-4.3.1` (JupyterHub 5.4.1)
- Accès : `https://jupyter.k8s.labs.itmo.loc:30443`

![Installation Helm de JupyterHub](docs/images/jupyterhub-helm.png)

## Utilisation de l'API

Une fois déployée, l'API FastAPI expose les endpoints suivants (accessibles via l'Ingress `vector-app.k8s.labs.itmo.loc` ou le NodePort `30089`) :

| Méthode | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Informations sur l'application et la liste des endpoints. |
| `GET` | `/health` | Vérification de l'état de santé (Redis, Qdrant). |
| `POST` | `/items/` | Ajouter un vecteur (avec métadonnées) dans Qdrant. |
| `GET` | `/search/` | Rechercher les vecteurs les plus similaires. |
| `GET` | `/cache/{key}` | Récupérer une valeur mise en cache dans Redis. |

**Exemple de requête de recherche :**

```bash
curl "http://vector-app.k8s.labs.itmo.loc/search/?vector=0.1,0.2,...,0.128&limit=5"
```

## Pipeline ML & MLOps (MLflow, Evidently)

Les scripts dans `lab4/` permettent d'entraîner un modèle `RandomForestClassifier` sur le dataset Iris, de logger paramètres, métriques et artefacts dans MLflow, et de simuler une détection de data drift.

- `ml_training_script.py` : Script d'entraînement de base.
- `final_training_with_metrics.py` : Version avec logging détaillé des métriques et sauvegarde locale du modèle.
- `mlflow_experiment.py` : Comparaison de plusieurs runs MLflow.
- `train_iris_with_artifacts.py` : Journalisation d'artefacts structurés (`training_config.json`, `dataset_info.json`, `feature_importance.json`).
- `test_evidently.py` : Analyse de **data drift** avec Evidently (`Statistical KS Test`).

**Exemples de runs MLflow :**

| Expérience | Run | Métriques clés |
| :--- | :--- | :--- |
| `Iris-Classification` | `RandomForest-Baseline` | `accuracy = 0.89`, `test_samples = 45`, `train_samples = 105` |
| `Iris-Classification-With-Artifacts` | `RandomForest-With-Artifacts` | `accuracy = precision = recall = f1_score = 0.933`, `n_estimators = 100`, `max_depth = 5` |
| `Iris-Data-Drift-Analysis` | `Data-Drift-Evidently` | `data_drift_detected = 1`, `data_drift_score ≈ 1.0`, méthode KS |

### Suivi des runs et artefacts

![MLflow RandomForest Baseline](docs/images/mlflow-baseline.png)

![MLflow Data Drift Evidently](docs/images/mlflow-data-drift.png)

![MLflow Artefacts](docs/images/mlflow-artifacts.png)

**Lancer un entraînement :**

```bash
python lab4/final_training_with_metrics.py
```

![Sortie terminal entraînement MLflow](docs/images/mlflow-training-output.png)

## GitOps avec Argo CD

L'application Argo CD `vector-app-tp4` surveille le dépôt `https://github.com/Jo0023/an-ct_croc.git`, dossier `manifests`, branche `main`, avec synchronisation automatique (`prune: true`, `selfHeal: true`).

![Applications Argo CD](docs/images/argocd-applications.png)

![Topologie Argo CD](docs/images/argocd-topology.png)

## Structure détaillée du dépôt

- **`lab1/`** : Configurations pour les VMs (`local`, `vm-1`, `vm-2`).
- **`lab2/`** : Fichiers `values.yaml` pour le déploiement Helm de Harbor, Qdrant et Redis.
- **`lab3/`** : Manifestes et scripts pour l'installation de MLflow.
- **`lab4/`** :
  - `app.py` : Code source de l'API FastAPI.
  - `appmain.py` : Point d'entrée alternatif.
  - `ml_training_script.py`, `final_training_with_metrics.py`, `mlflow_experiment.py`, `train_iris_with_artifacts.py`, `test_evidently.py` : Scripts d'entraînement, artefacts et drift.
  - `inference-deployment.yml` : Manifeste de déploiement de l'API.
  - `argocd-application.yaml` : Définition de l'application Argo CD.
- **`manifests/`** : Manifestes Kubernetes finaux (`deployment.yaml`, `service.yaml`) pour l'application vectorielle, utilisés par Argo CD.
- **`docs/images/`** : Captures d'écran du projet (MLflow, Argo CD, Kubernetes).

## Contribution

Les contributions sont les bienvenues. N'hésitez pas à ouvrir une issue ou à soumettre une pull request pour améliorer la documentation, corriger des bugs ou ajouter de nouvelles fonctionnalités.

## Licence

Ce projet est à but pédagogique et académique. Aucune licence commerciale n'est associée à ce dépôt.

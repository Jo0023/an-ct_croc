# 🚀 an-ct_croc – Projet MLOps & Vector Search sur Kubernetes

## 📖 Aperçu

Ce dépôt regroupe une série de travaux pratiques (labs) réalisés dans le cadre d'une formation avancée en Cloud, Data et MLOps. L'objectif final est de déployer une **application de recherche vectorielle** (FastAPI) couplée à un **pipeline d'entraînement de modèle ML** (MLflow, scikit-learn), le tout orchestré sur **Kubernetes** avec une gestion GitOps via **Argo CD**.

Le projet couvre l'ensemble du cycle de vie d'une application data :

- **Infrastructure** : Déploiement de services (Redis, Qdrant, MLflow) sur un cluster Kubernetes.
- **Développement** : API REST FastAPI pour l'indexation et la recherche de vecteurs.
- **MLOps** : Suivi d'expériences et de métriques avec MLflow.
- **GitOps** : Déploiement automatisé et continu via Argo CD.

## 🏗️ Architecture du projet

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
| **Lab 2** | Déploiement des briques de base : Redis (cache), Qdrant (base vectorielle), Harbor (registre d'images). | Helm, Redis, Qdrant, Harbor |
| **Lab 3** | Installation et configuration du serveur de suivi d'expériences MLflow. | MLflow, Kubernetes |
| **Lab 4** | Développement de l'API `vector-app` et des scripts d'entraînement (Iris dataset). Déploiement continu avec Argo CD. | FastAPI, scikit-learn, MLflow, Argo CD |

## 🛠️ Technologies utilisées

- **Orchestration** : Kubernetes, Helm, Argo CD
- **Backend** : FastAPI, Uvicorn
- **Bases de données** : Redis (cache), Qdrant (recherche vectorielle)
- **MLOps** : MLflow, scikit-learn, Python (pickle)
- **Conteneurisation** : Docker, Harbor (registre privé)
- **Langages** : Python, YAML

## ⚙️ Prérequis

- Un cluster Kubernetes fonctionnel (Minikube, k3s, ou cluster cloud).
- `kubectl` configuré pour interagir avec le cluster.
- `helm` (pour le lab 2).
- Un serveur MLflow accessible (voir `lab3/mlflow-setup`).
- Python 3.9+ pour exécuter les scripts localement.

## 🚀 Installation et déploiement

### 1. Cloner le dépôt

```bash
git clone https://github.com/Jo0023/an-ct_croc.git
cd an-ct_croc
```

### 2. Déployer les services (Lab 2)

Les fichiers `values.yaml` pour Redis, Qdrant et Harbor se trouvent dans `lab2/`. Utilisez-les avec Helm pour déployer les services sur votre cluster.

### 3. Configurer MLflow (Lab 3)

Le dossier `lab3/mlflow-setup` contient les manifestes nécessaires pour déployer le serveur MLflow. Assurez-vous que le serveur est accessible à l'adresse configurée dans les scripts (`http://mlflow.labs.itmo.loc:5000` dans les scripts d'exemple).

### 4. Déployer l'application vectorielle et le pipeline ML (Lab 4)

L'application `vector-app` est définie dans `lab4/` et `manifests/`. Le déploiement est géré par Argo CD via le fichier `lab4/argocd-application.yaml`.

```bash
kubectl apply -f lab4/argocd-application.yaml
```

Argo CD synchronisera automatiquement les manifestes du dossier `manifests/` et déploiera l'application.

## 📡 Utilisation de l'API

Une fois déployée, l'API FastAPI expose les endpoints suivants (accessibles via le NodePort `30089` ou le service `vector-app-argocd`) :

| Méthode | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Informations sur l'application et la liste des endpoints. |
| `GET` | `/health` | Vérification de l'état de santé (Redis, Qdrant). |
| `POST` | `/items/` | Ajouter un vecteur (avec métadonnées) dans Qdrant. |
| `GET` | `/search/` | Rechercher les vecteurs les plus similaires. |
| `GET` | `/cache/{key}` | Récupérer une valeur mise en cache dans Redis. |

**Exemple de requête de recherche :**

```bash
curl "http://<NODE_IP>:30089/search/?vector=0.1,0.2,...,0.128&limit=5"
```

## 🧪 Pipeline ML (MLflow)

Les scripts dans `lab4/` permettent d'entraîner un modèle `RandomForestClassifier` sur le dataset Iris et de logger les paramètres, métriques et le modèle dans MLflow.

- `ml_training_script.py` : Script d'entraînement de base.
- `final_training_with_metrics.py` : Version améliorée avec logging détaillé des métriques et sauvegarde locale du modèle.
- `mlflow_experiment.py` : Recrée une expérience MLflow avec plusieurs runs pour comparaison.

**Lancer un entraînement :**

```bash
python lab4/final_training_with_metrics.py
```

## 📂 Structure détaillée du dépôt

- **`lab1/`** : Contient les configurations pour les VMs (`local`, `vm-1`, `vm-2`).
- **`lab2/`** : Fichiers `values.yaml` pour le déploiement Helm de Harbor, Qdrant et Redis.
- **`lab3/`** : Manifestes et scripts pour l'installation de MLflow.
- **`lab4/`** :
  - `app.py` : Code source de l'API FastAPI.
  - `appmain.py` : Point d'entrée alternatif.
  - `ml_training_script.py`, `final_training_with_metrics.py`, `mlflow_experiment.py` : Scripts d'entraînement ML.
  - `inference-deployment.yml` : Manifeste de déploiement de l'API.
  - `argocd-application.yaml` : Définition de l'application Argo CD.
- **`manifests/`** : Manifestes Kubernetes finaux (`deployment.yaml`, `service.yaml`) pour l'application vectorielle, utilisés par Argo CD.

## 🤝 Contribution

Les contributions sont les bienvenues. N'hésitez pas à ouvrir une issue ou à soumettre une pull request pour améliorer la documentation, corriger des bugs ou ajouter de nouvelles fonctionnalités.

## 📄 Licence

Ce projet est à but pédagogique et académique. Aucune licence commerciale n'est associée à ce dépôt.

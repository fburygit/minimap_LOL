# Minimap Icon Detection

Projet de détection et reconnaissance d'icônes de champions sur minimap.

## Arborescence

```text
.
├── data/
│   ├── raw/            # Images, labels et icônes source
│   └── generated/      # Datasets générés par champion
├── models/             # Poids entraînés (.pth)
├── scripts/            # Scripts de génération, entraînement et inférence
├── src/minimap_ml/     # Code Python réutilisable
└── tests/              # Scripts de vérification visuelle
```

## Installation

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Commandes utiles

Générer un dataset champion :

```bash
python scripts/generate_dataset.py ahri
```

Entraîner le détecteur de heatmap :

```bash
python scripts/train_heatmap.py
```

Entraîner un classifieur champion :

```bash
python scripts/train_icon_model.py ahri
```

Lancer le pipeline d'inférence :

```bash
python scripts/pipeline.py
```

Les chemins vers `data/` et `models/` sont centralisés dans `src/minimap_ml/paths.py`.

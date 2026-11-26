# T-HERO

This repository provides the code for our paper **T-HERO: Text-Driven Hierarchical Evidence Reasoning and Organization for Whole Slide Image Classification**.

## Framework

![T-HERO architecture](assets/architecture.png)

T-HERO first aggregates patch features into a visual impression and retrieves a morphological text prior. The retrieved prior guides semantic feature selection, graph neighborhood refinement, and hyperedge construction. Adaptive fusion combines the graph and hypergraph representations for slide-level classification.

## Results Visualization

![t-SNE visualization on Camelyon+](assets/tsne.png)

The figure compares slide-level feature representations of AB-MIL, CLAM-MB, WiKG, and T-HERO on the Camelyon+ four-class classification task.

## Environment Requirements

- Python 3.11
- PyTorch 2.x
- PyTorch Geometric 2.x
- Transformers 4.x

Install PyTorch for your CUDA environment, then install the remaining dependencies.

```bash
pip install -r requirements.txt
```

## Data Preparation

The training pipeline takes precomputed patch features for each WSI. Features can be stored as a tensor in a `.pt` file, a `.pt` dictionary with a `features` or `feats` key, or an HDF5 file with a `features` dataset. Each slide has a feature matrix of shape `(N, D)`.

Prepare the PLIP text encoder locally and set its directory through `Model.clip_model_name`. Class descriptions are supplied through `Model.text_prompts`.

## Training

Use a local configuration and split CSV compatible with the MIL_BASELINE interface. Set `General.MODEL_NAME` to `THERO_MIL`.

```bash
python train_mil.py --yaml_path /path/to/local_settings.yaml
```

The process uses one slide per batch and supports a single split or a directory of cross-validation split CSVs. Configurations, split files, feature files, and pretrained weights are supplied locally.

## Acknowledgements

The training framework is adapted from [MIL_BASELINE](https://github.com/lingxitong/MIL_BASELINE). Its MIT license notice is included in this repository.

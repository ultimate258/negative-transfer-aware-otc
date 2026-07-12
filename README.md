# Negative-Transfer-Aware OTC

This repository contains a reproducible extension of **Optimal Transport Enhanced Cross-City Site Recommendation (OTC)** for reducing negative transfer in OpenSiteRec.

The method keeps the original city-specific recommendation backbones and Gromov-Wasserstein (GW) projection, while introducing confidence-adaptive score fusion at three levels:

- **Source-city confidence** from transport-plan concentration and source-target top-k agreement.
- **Brand-row confidence** from local ranking uncertainty and transferred-ranking overlap.
- **Brand sparsity weighting** that gives stronger transfer to long-tail target brands.

The repository also contains diagnostic implementations of validation-based transfer calibration and Feature/Graph-aware GW costs.

## Main Results

The following results use an MF backbone, `gamma=0.1`, row-wise z-score normalization, hybrid source/row confidence, and inverse-square-root normalized brand sparsity.

| Target city | Base Recall@20 | NT-OTC Recall@20 | Improvement | Base nDCG@20 | NT-OTC nDCG@20 | Improvement |
|---|---:|---:|---:|---:|---:|---:|
| Chicago | 0.1965 | 0.2024 | +2.99% | 0.1306 | 0.1315 | +0.68% |
| NYC | 0.1482 | 0.1500 | +1.24% | 0.0875 | 0.0881 | +0.67% |
| Singapore | 0.4433 | 0.4460 | +0.59% | 0.2460 | 0.2474 | +0.54% |
| Tokyo | 0.1266 | 0.1269 | +0.25% | 0.0821 | 0.0823 | +0.27% |

## Repository Layout

```text
OpenSiteRec/
  baseline/
    otc.py              # GW projection and confidence-adaptive fusion
    otc_main.py         # training, evaluation, calibration, and experiments
    gw_costs.py         # Feature/Graph-aware GW costs and structural gates
    data_utils.py       # OpenSiteRec loading and reproducible splitting
    model.py            # MF and LightGCN backbones
    eval_utils.py       # ranking metrics
  Chicago/              # raw data and reproducible split files
  NYC/
  Singapore/
  Tokyo/
```

## Installation

Python 3.9 or later is recommended.

```bash
pip install -r requirements.txt
```

For CUDA training, install the PyTorch build matching your CUDA version before installing the remaining requirements.

## Included Data

The four OpenSiteRec city datasets and the split files used by the reproduction are included under `OpenSiteRec/`:

```text
OpenSiteRec/
  Chicago/
  NYC/
  Singapore/
  Tokyo/
  baseline/
```

Each city directory contains the original CSV, pickle, and GeoJSON resources, together with `split/train.pkl`, `split/test.pkl`, and the precomputed sparse adjacency matrix where available. Feature/Graph-aware experiments use the included brand and region relation files.

The data originate from [HestiaSky/OpenSiteRec](https://github.com/HestiaSky/OpenSiteRec) and remain subject to the Open Database License in `OpenSiteRec/LICENSE`.

## Reproduction

Run commands from `OpenSiteRec/baseline`.

Train the MF backbones and build the reusable model cache:

```bash
python otc_main.py \
  --backbone MF \
  --cuda 0 \
  --gamma 0.1 \
  --gw_cost embedding \
  --structure_gate none \
  --fusion_norm row_zscore \
  --source_confidence hybrid \
  --transport_topk_ratio 0.2 \
  --row_confidence hybrid \
  --brand_sparsity inverse_sqrt_norm \
  --brand_sparsity_cap 2.0 \
  --valid_ratio 0.125 \
  --auto_select_sources none \
  --model_cache_dir model_cache/mf_valid0125
```

Reuse the cache for subsequent experiments:

```bash
python otc_main.py \
  --backbone MF \
  --cuda 0 \
  --gamma 0.1 \
  --gw_cost embedding \
  --structure_gate none \
  --fusion_norm row_zscore \
  --source_confidence hybrid \
  --transport_topk_ratio 0.2 \
  --row_confidence hybrid \
  --brand_sparsity inverse_sqrt_norm \
  --brand_sparsity_cap 2.0 \
  --valid_ratio 0.125 \
  --auto_select_sources none \
  --skip_train True \
  --model_cache_dir model_cache/mf_valid0125
```

Use `--gw_cost feature`, `--gw_cost graph`, or the structure-gate arguments in `otc_main.py` to run the structural diagnostics.

## Citation

This project builds on OTC and OpenSiteRec. Please cite the original works when using the code or data:

```bibtex
@inproceedings{li2024otc,
  title={Optimal Transport Enhanced Cross-City Site Recommendation},
  author={Li, Xinhang and Zhao, Xiangyu and Wang, Zihao and Duan, Yang and Zhang, Yong and Xing, Chunxiao},
  booktitle={Proceedings of SIGIR},
  year={2024}
}

@article{li2023opensiterec,
  title={OpenSiteRec: An Open Dataset for Site Recommendation},
  author={Li, Xinhang and Zhao, Xiangyu and Wang, Yejing and Liu, Yu and Li, Yong and Long, Cheng and Zhang, Yong and Xing, Chunxiao},
  journal={CoRR},
  volume={abs/2307.00856},
  year={2023}
}
```

## Attribution and Data License

The baseline structure and city datasets originate from [HestiaSky/OpenSiteRec](https://github.com/HestiaSky/OpenSiteRec). The original database license is retained at `OpenSiteRec/LICENSE`. Trained model caches are not included in this repository.

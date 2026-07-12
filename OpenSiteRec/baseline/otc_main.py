import numpy as np
import torch
import argparse
import time
import os
import csv
from data_utils import OpenSiteRec, split
from eval_utils import PrecisionRecall_atK, NDCG_atK, get_label
from model import VanillaMF, LightGCN
from otc import (
    compute_gw_transport_plan,
    project_embeddings,
    compute_inference_rec,
    aggregate_recommendations,
    sparsify_transport_plan,
    topk_overlap_confidence,
    transport_plan_confidence,
    build_row_transfer_weights,
    summarize_row_weights,
)
from gw_costs import (
    build_city_gw_cost_matrices,
    build_city_structure_gate_data,
    compute_structure_transfer_gate,
)

CITIES = ['Chicago', 'NYC', 'Singapore', 'Tokyo']
BACKBONES = {'MF': VanillaMF, 'LightGCN': LightGCN}


def parse_args():
    config_args = {
        'lr': 0.001,
        'dropout': 0.3,
        'cuda': 0,
        'epochs': 300,
        'weight_decay': 1e-4,
        'seed': 42,
        'backbone': 'MF',
        'dim': 100,
        'threshold': 5,
        'topk': [20],
        'patience': 5,
        'eval_freq': 10,
        'batch_size': 512,
        'gamma': 1.0,
        'ot_max_iter': 500,
        'gw_cost': 'embedding',
        'gw_emb_weight': 1.0,
        'gw_feature_weight': 1.0,
        'gw_graph_weight': 1.0,
        'gw_geo_weight': 0.5,
        'structure_gate': 'none',
        'structure_topk': 0,
        'structure_feature_weight': 1.0,
        'structure_graph_weight': 1.0,
        'structure_geo_weight': 0.5,
        'structure_gate_blend': 0.5,
        'structure_gate_power': 1.0,
        'structure_gate_floor': 0.0,
        'fusion_norm': 'none',
        'source_confidence': 'none',
        'confidence_power': 1.0,
        'min_source_confidence': 0.0,
        'transport_topk_ratio': 1.0,
        'agreement_topk': 20,
        'row_confidence': 'none',
        'row_confidence_power': 1.0,
        'min_row_confidence': 0.0,
        'brand_sparsity': 'none',
        'brand_sparsity_power': 1.0,
        'brand_sparsity_floor': 0.0,
        'brand_sparsity_cap': 1.0,
        'source_top_n': 0,
        'diagnose_sources': 0,
        'diagnostics_out': '',
        'target_sources': '',
        'valid_ratio': 0.0,
        'auto_select_sources': 'none',
        'valid_select_metric': 'both',
        'valid_min_improv': 0.0,
        'valid_auto_margin': 0.5,
        'valid_weight_scale': 1.0,
        'valid_source_grid': '0,0.05,0.1,0.2,0.4,0.7,1.0',
        'valid_grid_penalty': 0.05,
        'valid_grid_tie_tol': 0.02,
        'valid_weak_multiplier_cap': 0.2,
        'skip_train': False,
        'model_cache_dir': '',
    }
    parser = argparse.ArgumentParser()
    for param, val in config_args.items():
        parser.add_argument(f"--{param}", default=val, type=type(val))
    args = parser.parse_args()
    return args


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_single_city(city, backbone_name, args):
    """Train a backbone model on a single city and return model + dataset."""
    print(f"\n{'='*50}")
    print(f"Training {backbone_name} on {city}")
    print(f"{'='*50}")

    city_args = argparse.Namespace(**vars(args))
    city_args.city = city

    split(city, args.threshold)
    dataset = OpenSiteRec(city_args)

    city_args.user_num = dataset.n_user
    city_args.item_num = dataset.m_item
    city_args.cate_num = dataset.k_cate
    city_args.Graph = dataset.Graph

    model = BACKBONES[backbone_name](city_args)
    device = city_args.device
    model = model.to(device)
    optimizer = torch.optim.Adam(params=model.parameters(), lr=args.lr)

    eval_split = 'valid' if dataset.validDataSize > 0 else 'test'
    print(
        f"Train/valid/test sizes for {city}: "
        f"{dataset.trainDataSize}/{dataset.validDataSize}/{dataset.testDataSize}; "
        f"model selection on {eval_split}"
    )

    best_rec, best_ndcg = 0., 0.
    best_epoch = 0
    best_state = {k: v.clone() for k, v in model.state_dict().items()}

    for epoch in range(args.epochs):
        model.train()
        model.mode = 'train'
        dataset.uniform_sampling()
        batch_num = dataset.trainDataSize // args.batch_size + 1
        avg_loss = []

        for i in range(batch_num):
            end = min((i + 1) * args.batch_size, dataset.trainDataSize)
            indices = torch.arange(i * args.batch_size, end)
            batch = dataset.S[indices]
            users = torch.LongTensor(batch[:, 0]).to(device)
            pos_items = torch.LongTensor(batch[:, 1]).to(device)
            neg_items = torch.LongTensor(batch[:, 2]).to(device)

            loss, reg_loss = model.bpr_loss(users, pos_items, neg_items)
            loss = loss + args.weight_decay * reg_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            avg_loss.append(loss.item())

        if (epoch + 1) % args.eval_freq == 0:
            rec, ndcg = evaluate(model, dataset, args, split=eval_split)
            if rec > best_rec:
                best_rec = rec
                best_ndcg = ndcg
                best_epoch = epoch
                # Save best model state
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            print(f'Epoch {epoch} ({eval_split}): Recall@{args.topk[-1]}={rec:.4f}, nDCG@{args.topk[-1]}={ndcg:.4f}, Loss={np.mean(avg_loss):.4f}')

    # Load best model
    model.load_state_dict(best_state)
    print(f'Best for {city} on {eval_split}: Recall@{args.topk[-1]}={best_rec:.4f}, nDCG@{args.topk[-1]}={best_ndcg:.4f} (epoch {best_epoch})')

    return model, dataset, best_rec, best_ndcg


def model_cache_path(args, city):
    valid_tag = str(args.valid_ratio).replace('.', 'p')
    filename = (
        f"{args.backbone}_{city}_seed{args.seed}_thr{args.threshold}_"
        f"valid{valid_tag}.pt"
    )
    return os.path.join(args.model_cache_dir, filename)


def save_city_model(args, city, model, best_rec, best_ndcg):
    if not args.model_cache_dir:
        return
    os.makedirs(args.model_cache_dir, exist_ok=True)
    path = model_cache_path(args, city)
    torch.save(
        {
            'state_dict': model.state_dict(),
            'best_rec': best_rec,
            'best_ndcg': best_ndcg,
            'city': city,
            'backbone': args.backbone,
            'seed': args.seed,
            'threshold': args.threshold,
            'valid_ratio': args.valid_ratio,
        },
        path,
    )
    print(f"Saved trained {args.backbone} model for {city} to {path}")


def load_city_model(args, city, dataset):
    if not args.model_cache_dir:
        raise ValueError("--skip_train requires --model_cache_dir with saved model weights")

    path = model_cache_path(args, city)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing cached model for {city}: {path}")

    city_args = argparse.Namespace(**vars(args))
    city_args.city = city
    city_args.user_num = dataset.n_user
    city_args.item_num = dataset.m_item
    city_args.cate_num = dataset.k_cate
    city_args.Graph = dataset.Graph

    model = BACKBONES[args.backbone](city_args).to(args.device)
    try:
        checkpoint = torch.load(path, map_location=args.device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=args.device)
    state_dict = checkpoint['state_dict'] if isinstance(checkpoint, dict) and 'state_dict' in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    print(f"Loaded cached {args.backbone} model for {city} from {path}")
    best_rec = checkpoint.get('best_rec', 0.0) if isinstance(checkpoint, dict) else 0.0
    best_ndcg = checkpoint.get('best_ndcg', 0.0) if isinstance(checkpoint, dict) else 0.0
    return model, best_rec, best_ndcg


def get_eval_dict(dataset, split='test'):
    if split == 'valid':
        return dataset.validDict
    if split == 'test':
        return dataset.testDict
    raise ValueError(f"Unknown evaluation split: {split}")


def evaluate(model, dataset, args, split='test'):
    """Evaluate model on valid or test set, return Recall@K and nDCG@K."""
    model.eval()
    if hasattr(model, 'mode'):
        model.mode = 'test'

    testDict = get_eval_dict(dataset, split)
    rec, ndcg = 0., 0.
    users = list(testDict.keys())
    batch_size = args.batch_size
    if len(users) == 0:
        return 0., 0.

    with torch.no_grad():
        batch_num = len(users) // batch_size + 1
        for i in range(batch_num):
            batch_users = users[i * batch_size: (i + 1) * batch_size] \
                if (i + 1) * batch_size <= len(users) else users[i * batch_size:]
            if len(batch_users) == 0:
                continue
            batch_items = [testDict[u] for u in batch_users]
            instances = torch.LongTensor(batch_users).to(args.device)

            ratings = model(instances)
            _, ratings_K = torch.topk(ratings, k=args.topk[-1])
            ratings_K = ratings_K.cpu().numpy()

            r = get_label(batch_items, ratings_K)
            for k in args.topk:
                _, batch_rec = PrecisionRecall_atK(batch_items, r, k)
                batch_ndcg = NDCG_atK(batch_items, r, k)
                rec += batch_rec * len(batch_users)
                ndcg += batch_ndcg * len(batch_users)

    rec /= len(users)
    ndcg /= len(users)
    return rec, ndcg


def evaluate_with_scores(rec_scores, dataset, args, split='test'):
    """Evaluate using pre-computed recommendation scores (numpy array)."""
    testDict = get_eval_dict(dataset, split)
    rec_total, ndcg_total = 0., 0.
    users = list(testDict.keys())
    items_list = [testDict[u] for u in users]
    if len(users) == 0:
        return 0., 0.

    for i, u in enumerate(users):
        user_scores = rec_scores[u]
        topk_indices = np.argsort(user_scores)[::-1][:args.topk[-1]]
        ground_truth = items_list[i]

        hits = np.array([1.0 if idx in ground_truth else 0.0 for idx in topk_indices])

        # Recall
        if len(ground_truth) > 0:
            rec_total += hits.sum() / len(ground_truth)

        # nDCG
        dcg = sum(hit / np.log2(idx + 2) for idx, hit in enumerate(hits))
        idcg_len = min(args.topk[-1], len(ground_truth))
        idcg = sum(1.0 / np.log2(idx + 2) for idx in range(idcg_len))
        if idcg > 0:
            ndcg_total += dcg / idcg

    n_users = len(users)
    return rec_total / n_users, ndcg_total / n_users


def compute_source_weight(args, transport_conf, agreement_conf):
    """Compute a conservative source-city weight to reduce negative transfer."""
    mode = args.source_confidence
    if mode == 'none':
        weight = 1.0
    elif mode == 'transport':
        weight = transport_conf
    elif mode == 'agreement':
        weight = agreement_conf
    elif mode == 'hybrid':
        weight = np.sqrt(max(transport_conf, 0.0) * max(agreement_conf, 0.0))
    else:
        raise ValueError(
            f"Unknown source_confidence={mode}. "
            "Use one of: none, transport, agreement, hybrid."
        )

    weight = max(weight, 0.0) ** args.confidence_power
    if weight < args.min_source_confidence:
        return 0.0
    return weight


def source_weight_score(weight):
    """Convert scalar or row-wise transfer weights into a source-level score."""
    weight = np.asarray(weight)
    if weight.ndim == 0:
        return float(weight)
    return float(weight.mean())


def parse_target_sources(spec):
    """Parse target-specific source-city allowlists.

    Format examples:
      Chicago:Singapore;NYC:Chicago
      Chicago=Singapore,Tokyo;Singapore=none
    Empty, "none", or "-" means no source cities for that target.
    """
    if not spec:
        return {}

    result = {}
    for chunk in spec.split(';'):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ':' in chunk:
            target, sources = chunk.split(':', 1)
        elif '=' in chunk:
            target, sources = chunk.split('=', 1)
        else:
            raise ValueError(
                f"Invalid target_sources chunk: {chunk}. "
                "Use Target:Source1,Source2;OtherTarget:none"
            )

        target = target.strip()
        if target not in CITIES:
            raise ValueError(f"Unknown target city in target_sources: {target}")

        sources = sources.strip()
        if sources.lower() in ('', 'none', 'null', '-'):
            result[target] = []
            continue

        parsed_sources = [source.strip() for source in sources.split(',') if source.strip()]
        unknown = [source for source in parsed_sources if source not in CITIES]
        if unknown:
            raise ValueError(f"Unknown source city/cities in target_sources: {unknown}")
        result[target] = [source for source in parsed_sources if source != target]

    return result


def validation_improvements(valid_rec, valid_ndcg, base_valid_rec, base_valid_ndcg):
    rec_improv = (valid_rec - base_valid_rec) / base_valid_rec * 100 if base_valid_rec > 0 else 0.0
    ndcg_improv = (valid_ndcg - base_valid_ndcg) / base_valid_ndcg * 100 if base_valid_ndcg > 0 else 0.0
    return rec_improv, ndcg_improv


def validation_metric_score(args, rec_improv, ndcg_improv):
    metric = args.valid_select_metric

    if metric == 'rec':
        return rec_improv
    elif metric == 'ndcg':
        return ndcg_improv
    elif metric == 'both':
        return min(rec_improv, ndcg_improv)
    else:
        raise ValueError("valid_select_metric must be one of: rec, ndcg, both")


def validation_passes_metric(args, rec_improv, ndcg_improv, min_improv):
    metric = args.valid_select_metric
    if metric == 'rec':
        return rec_improv > min_improv
    if metric == 'ndcg':
        return ndcg_improv > min_improv
    if metric == 'both':
        return rec_improv > min_improv and ndcg_improv > min_improv
    raise ValueError("valid_select_metric must be one of: rec, ndcg, both")


def should_keep_source_from_valid(args, valid_rec, valid_ndcg, base_valid_rec, base_valid_ndcg):
    min_improv = effective_valid_min_improv(args)
    rec_improv, ndcg_improv = validation_improvements(
        valid_rec,
        valid_ndcg,
        base_valid_rec,
        base_valid_ndcg,
    )
    score = validation_metric_score(args, rec_improv, ndcg_improv)
    keep = validation_passes_metric(args, rec_improv, ndcg_improv, min_improv)
    return keep, score, rec_improv, ndcg_improv


def effective_valid_min_improv(args):
    """Conservative validation margin to avoid selecting noisy weak positives."""
    return max(float(args.valid_min_improv), float(args.valid_auto_margin))


def validation_source_multiplier(args, keep, valid_score):
    """Convert validation improvement into a source-level transfer multiplier."""
    mode = args.auto_select_sources
    if mode in ('positive', 'hard', 'both'):
        return 1.0 if keep else 0.0
    if mode in ('soft', 'weighted'):
        scale = float(args.valid_weight_scale)
        if scale <= 0:
            raise ValueError("--valid_weight_scale must be positive for soft source selection")
        gain = max(valid_score - effective_valid_min_improv(args), 0.0)
        multiplier = float(np.clip(gain / scale, 0.0, 1.0))
        return min(multiplier, validation_strength_cap(args, valid_score))

    raise ValueError(
        "auto_select_sources must be one of: "
        "none, positive, hard, both, soft, weighted, "
        "global, global_soft, global_weighted"
    )


def validation_strength_cap(args, valid_score):
    """Cap soft transfer strength for noisy weak-positive validation gains."""
    weak_cap = float(args.valid_weak_multiplier_cap)
    if weak_cap < 0 or weak_cap > 1:
        raise ValueError("--valid_weak_multiplier_cap must be in [0, 1]")

    score = float(valid_score)
    if score <= float(args.valid_min_improv):
        return 0.0

    margin = effective_valid_min_improv(args)
    scale = float(args.valid_weight_scale)
    if scale <= 0:
        raise ValueError("--valid_weight_scale must be positive for soft source selection")

    if margin <= 0:
        return float(np.clip(score / scale, 0.0, 1.0))
    if score < margin:
        return float(np.clip(weak_cap * score / margin, 0.0, weak_cap))

    ramp = np.clip((score - margin) / scale, 0.0, 1.0)
    return float(weak_cap + (1.0 - weak_cap) * ramp)


def parse_valid_source_grid(spec):
    """Parse candidate source-level transfer multipliers for validation search."""
    if spec in (None, ''):
        return []
    values = []
    for chunk in str(spec).split(','):
        chunk = chunk.strip()
        if not chunk:
            continue
        value = float(chunk)
        if value < 0 or value > 1:
            raise ValueError("--valid_source_grid values must be in [0, 1]")
        values.append(value)
    values.append(0.0)
    return sorted(set(values))


def should_use_valid_grid(args):
    return args.auto_select_sources in ('soft', 'weighted') and len(parse_valid_source_grid(args.valid_source_grid)) > 1


def is_global_valid_selection(args):
    return args.auto_select_sources in ('global', 'global_soft', 'global_weighted')


def select_validation_multiplier_grid(
    args,
    target_rec,
    inf_rec,
    transfer_weight,
    target_dataset,
    base_valid_rec,
    base_valid_ndcg,
):
    """Choose a source multiplier by validation search instead of hard thresholding.

    The zero candidate is always included, so a source is dropped when every
    positive multiplier underperforms the target-only validation score.
    """
    candidates = parse_valid_source_grid(args.valid_source_grid)
    if not candidates:
        return 0.0, False, 0.0, 0.0, 0.0, ''

    min_improv = float(args.valid_min_improv)
    penalty = float(args.valid_grid_penalty)
    tie_tol = float(args.valid_grid_tie_tol)
    best_multiplier = 0.0
    best_score = 0.0
    best_rec_imp = 0.0
    best_ndcg_imp = 0.0
    best_adjusted = 0.0
    records = []

    for multiplier in candidates:
        if multiplier <= 0:
            valid_rec, valid_ndcg = base_valid_rec, base_valid_ndcg
        else:
            valid_scores = aggregate_recommendations(
                target_rec,
                [inf_rec],
                gamma=args.gamma,
                weights=[np.asarray(transfer_weight) * multiplier],
                normalize=args.fusion_norm,
            )
            valid_rec, valid_ndcg = evaluate_with_scores(
                valid_scores,
                target_dataset,
                args,
                split='valid',
            )

        rec_imp, ndcg_imp = validation_improvements(
            valid_rec,
            valid_ndcg,
            base_valid_rec,
            base_valid_ndcg,
        )
        score = validation_metric_score(args, rec_imp, ndcg_imp)
        eligible = multiplier <= 0 or validation_passes_metric(args, rec_imp, ndcg_imp, min_improv)
        adjusted = score - penalty * multiplier if eligible else -np.inf
        records.append((multiplier, score, rec_imp, ndcg_imp, eligible))

        better = adjusted > best_adjusted + tie_tol
        tied_lower_weight = (
            abs(adjusted - best_adjusted) <= tie_tol
            and multiplier < best_multiplier
            and score >= best_score - tie_tol
        )
        if better or tied_lower_weight:
            best_multiplier = multiplier
            best_score = score
            best_rec_imp = rec_imp
            best_ndcg_imp = ndcg_imp
            best_adjusted = adjusted

    cap = validation_strength_cap(args, best_score)
    cap_log = ''
    if best_multiplier > cap:
        best_multiplier = cap
        cap_log = f",cap={cap:.2f}"
        if best_multiplier <= 0:
            best_score = 0.0
            best_rec_imp = 0.0
            best_ndcg_imp = 0.0
        else:
            valid_scores = aggregate_recommendations(
                target_rec,
                [inf_rec],
                gamma=args.gamma,
                weights=[np.asarray(transfer_weight) * best_multiplier],
                normalize=args.fusion_norm,
            )
            valid_rec, valid_ndcg = evaluate_with_scores(
                valid_scores,
                target_dataset,
                args,
                split='valid',
            )
            best_rec_imp, best_ndcg_imp = validation_improvements(
                valid_rec,
                valid_ndcg,
                base_valid_rec,
                base_valid_ndcg,
            )
            best_score = validation_metric_score(args, best_rec_imp, best_ndcg_imp)
            if not validation_passes_metric(
                args,
                best_rec_imp,
                best_ndcg_imp,
                float(args.valid_min_improv),
            ):
                best_multiplier = 0.0
                best_score = 0.0
                best_rec_imp = 0.0
                best_ndcg_imp = 0.0

    grid_log = ','.join(
        f"x{multiplier:.2f}:{score:+.2f}"
        for multiplier, score, _, _, eligible in records
        if eligible
    ) + cap_log
    keep = best_multiplier > 0
    return best_multiplier, keep, best_score, best_rec_imp, best_ndcg_imp, grid_log


def select_global_validation_multiplier_grid(
    args,
    target_rec,
    inference_recs,
    source_weights,
    target_dataset,
    base_valid_rec,
    base_valid_ndcg,
):
    """Choose one validation-calibrated multiplier for the whole source ensemble."""
    candidates = parse_valid_source_grid(args.valid_source_grid)
    if not candidates:
        return 0.0, False, 0.0, 0.0, 0.0, ''

    min_improv = float(args.valid_min_improv)
    penalty = float(args.valid_grid_penalty)
    tie_tol = float(args.valid_grid_tie_tol)
    best_multiplier = 0.0
    best_score = 0.0
    best_rec_imp = 0.0
    best_ndcg_imp = 0.0
    best_adjusted = 0.0
    records = []

    for multiplier in candidates:
        if multiplier <= 0:
            valid_rec, valid_ndcg = base_valid_rec, base_valid_ndcg
        else:
            valid_scores = aggregate_recommendations(
                target_rec,
                inference_recs,
                gamma=args.gamma,
                weights=[np.asarray(weight) * multiplier for weight in source_weights],
                normalize=args.fusion_norm,
            )
            valid_rec, valid_ndcg = evaluate_with_scores(
                valid_scores,
                target_dataset,
                args,
                split='valid',
            )

        rec_imp, ndcg_imp = validation_improvements(
            valid_rec,
            valid_ndcg,
            base_valid_rec,
            base_valid_ndcg,
        )
        score = validation_metric_score(args, rec_imp, ndcg_imp)
        eligible = multiplier <= 0 or validation_passes_metric(args, rec_imp, ndcg_imp, min_improv)
        adjusted = score - penalty * multiplier if eligible else -np.inf
        records.append((multiplier, score, rec_imp, ndcg_imp, eligible))

        better = adjusted > best_adjusted + tie_tol
        tied_lower_weight = (
            abs(adjusted - best_adjusted) <= tie_tol
            and multiplier < best_multiplier
            and score >= best_score - tie_tol
        )
        if better or tied_lower_weight:
            best_multiplier = multiplier
            best_score = score
            best_rec_imp = rec_imp
            best_ndcg_imp = ndcg_imp
            best_adjusted = adjusted

    grid_log = ','.join(
        f"x{multiplier:.2f}:{score:+.2f}"
        for multiplier, score, _, _, eligible in records
        if eligible
    )
    keep = best_multiplier > 0
    return best_multiplier, keep, best_score, best_rec_imp, best_ndcg_imp, grid_log


def otc_pipeline(args):
    """Run the full OTC pipeline across all cities."""
    set_seed(args.seed)
    args.device = 'cuda:' + str(args.cuda) if int(args.cuda) >= 0 else 'cpu'
    target_source_allowlist = parse_target_sources(args.target_sources)

    # Phase 1: Train backbone on each city
    city_models = {}
    city_datasets = {}
    city_results = {}

    if not args.skip_train:
        for city in CITIES:
            model, dataset, best_rec, best_ndcg = train_single_city(city, args.backbone, args)
            save_city_model(args, city, model, best_rec, best_ndcg)
            city_models[city] = model
            city_datasets[city] = dataset
            city_results[city] = (best_rec, best_ndcg)
    else:
        # Load pre-trained models
        print("Skipping training, loading pre-trained models...")
        for city in CITIES:
            city_args = argparse.Namespace(**vars(args))
            city_args.city = city
            split(city, args.threshold)
            dataset = OpenSiteRec(city_args)
            city_args.user_num = dataset.n_user
            city_args.item_num = dataset.m_item
            city_args.cate_num = dataset.k_cate
            city_args.Graph = dataset.Graph

            model, best_rec, best_ndcg = load_city_model(args, city, dataset)
            city_models[city] = model
            city_datasets[city] = dataset
            city_results[city] = (best_rec, best_ndcg)

    # Phase 2: Extract embeddings
    print(f"\n{'='*50}")
    print("Extracting embeddings from trained models")
    print(f"{'='*50}")

    city_brand_embs = {}
    city_region_embs = {}
    city_brand_costs = {}
    city_region_costs = {}
    city_structure_gate_data = {}

    for city in CITIES:
        model = city_models[city]
        model.eval()
        if hasattr(model, 'mode'):
            model.mode = 'test'

        brand_emb, region_emb = model.get_embeddings()
        city_brand_embs[city] = brand_emb.cpu().numpy()
        city_region_embs[city] = region_emb.cpu().numpy()
        print(f"{city}: brand_emb {brand_emb.shape}, region_emb {region_emb.shape}")

    if args.gw_cost not in ('embedding', 'none'):
        print(f"\n{'='*50}")
        print(f"Building {args.gw_cost} GW cost matrices")
        print(f"{'='*50}")
        for city in CITIES:
            brand_cost, region_cost = build_city_gw_cost_matrices(
                city,
                args.threshold,
                city_brand_embs[city],
                city_region_embs[city],
                args,
            )
            city_brand_costs[city] = brand_cost
            city_region_costs[city] = region_cost
            print(
                f"{city}: brand_cost={brand_cost.shape if brand_cost is not None else None}, "
                f"region_cost={region_cost.shape if region_cost is not None else None}"
            )

    if args.structure_gate != 'none':
        print(f"\n{'='*50}")
        print(f"Building {args.structure_gate} structure gate data")
        print(f"{'='*50}")
        for city in CITIES:
            gate_data = build_city_structure_gate_data(
                city,
                args.threshold,
                city_brand_embs[city].shape[0],
                city_region_embs[city].shape[0],
                args,
            )
            city_structure_gate_data[city] = gate_data
            region_shape = None if gate_data.get('region_similarity') is None else gate_data['region_similarity'].shape
            affinity_shape = None if gate_data.get('brand_region_affinity') is None else gate_data['brand_region_affinity'].shape
            print(f"{city}: region_sim={region_shape}, brand_region_affinity={affinity_shape}")

    # Phase 3 & 4: OTC cross-city transfer and evaluation
    print(f"\n{'='*50}")
    print("OTC Cross-City Transfer & Evaluation")
    print(f"{'='*50}")

    results = {}
    diagnostics = []

    for target_city in CITIES:
        print(f"\n--- Target City: {target_city} ---")
        target_dataset = city_datasets[target_city]
        if args.brand_sparsity != 'none':
            positive_counts = target_dataset.brand_train_counts[target_dataset.brand_train_counts > 0]
            print(
                f"Brand train-count stats for {target_city}: "
                f"min={positive_counts.min():.0f}, "
                f"median={np.median(positive_counts):.1f}, "
                f"max={positive_counts.max():.0f}"
            )

        # Direct recommendation scores from target city model
        target_model = city_models[target_city]
        target_model.eval()
        if hasattr(target_model, 'mode'):
            target_model.mode = 'test'

        with torch.no_grad():
            brand_emb_t, region_emb_t = target_model.get_embeddings()
            brand_emb_t = brand_emb_t.to(args.device)
            region_emb_t = region_emb_t.to(args.device)
            target_rec = (brand_emb_t @ region_emb_t.T).cpu().numpy()

        # Baseline (direct) result
        base_rec, base_ndcg = evaluate_with_scores(target_rec, target_dataset, args)
        print(f"Baseline {args.backbone}: Recall@{args.topk[-1]}={base_rec:.4f}, nDCG@{args.topk[-1]}={base_ndcg:.4f}")
        use_valid_selection = args.auto_select_sources != 'none'
        use_global_valid = use_valid_selection and is_global_valid_selection(args)
        use_per_source_valid = use_valid_selection and not use_global_valid
        use_valid_grid = use_per_source_valid and should_use_valid_grid(args)
        if use_valid_selection:
            if target_dataset.validDataSize <= 0:
                raise ValueError("--auto_select_sources requires --valid_ratio > 0")
            base_valid_rec, base_valid_ndcg = evaluate_with_scores(target_rec, target_dataset, args, split='valid')
            valid_margin = effective_valid_min_improv(args)
            grid_msg = ''
            if use_valid_grid:
                grid_msg = (
                    f", grid={args.valid_source_grid}, "
                    f"grid_penalty={float(args.valid_grid_penalty):.2f}"
                )
            print(
                f"Validation baseline {args.backbone}: "
                f"Recall@{args.topk[-1]}={base_valid_rec:.4f}, "
                f"nDCG@{args.topk[-1]}={base_valid_ndcg:.4f}; "
                f"source-select margin={valid_margin:.2f}%"
                f"{grid_msg}"
            )
            if use_global_valid:
                print(f"  Using global validation calibration over source ensemble: grid={args.valid_source_grid}")
        else:
            base_valid_rec, base_valid_ndcg = None, None

        # Cross-city inference from each source city
        if target_city in target_source_allowlist:
            source_cities = target_source_allowlist[target_city]
        else:
            source_cities = [c for c in CITIES if c != target_city]
        print(f"Using source cities for {target_city}: {source_cities if source_cities else 'none'}")
        target_gate_data = city_structure_gate_data.get(target_city)
        inference_recs = []
        source_weights = []
        valid_source_multipliers = []
        valid_selection_logs = []

        for source_city in source_cities:
            t_start = time.time()

            # Compute GW transport plans for brands and regions
            T_brand = compute_gw_transport_plan(
                city_brand_embs[source_city],
                city_brand_embs[target_city],
                max_iter=args.ot_max_iter,
                source_cost=city_brand_costs.get(source_city),
                target_cost=city_brand_costs.get(target_city),
            )
            T_region = compute_gw_transport_plan(
                city_region_embs[source_city],
                city_region_embs[target_city],
                max_iter=args.ot_max_iter,
                source_cost=city_region_costs.get(source_city),
                target_cost=city_region_costs.get(target_city),
            )

            if args.transport_topk_ratio < 1.0:
                T_brand = sparsify_transport_plan(T_brand, args.transport_topk_ratio)
                T_region = sparsify_transport_plan(T_region, args.transport_topk_ratio)

            brand_conf = transport_plan_confidence(T_brand)
            region_conf = transport_plan_confidence(T_region)
            transport_conf = np.sqrt(brand_conf * region_conf)

            # Project source embeddings to target city space
            proj_brand = project_embeddings(city_brand_embs[source_city], T_brand)
            proj_region = project_embeddings(city_region_embs[source_city], T_region)

            # Compute inference recommendation
            inf_rec = compute_inference_rec(proj_brand, proj_region)
            inference_recs.append(inf_rec)
            agreement_conf = topk_overlap_confidence(target_rec, inf_rec, k=args.agreement_topk)
            source_weight = compute_source_weight(args, transport_conf, agreement_conf)
            transfer_weight = build_row_transfer_weights(
                target_rec,
                inf_rec,
                source_weight=source_weight,
                mode=args.row_confidence,
                k=args.agreement_topk,
                min_weight=args.min_row_confidence,
                power=args.row_confidence_power,
                brand_counts=target_dataset.brand_train_counts,
                sparsity_mode=args.brand_sparsity,
                sparsity_power=args.brand_sparsity_power,
                sparsity_floor=args.brand_sparsity_floor,
                sparsity_cap=args.brand_sparsity_cap,
            )
            structure_gate = compute_structure_transfer_gate(
                target_rec,
                inf_rec,
                target_gate_data,
                args,
            )
            structure_log = ''
            if structure_gate is not None:
                transfer_weight = np.asarray(transfer_weight) * structure_gate
                structure_log = (
                    f", structure_gate_mean={structure_gate.mean():.4f}, "
                    f"structure_gate_min={structure_gate.min():.4f}, "
                    f"structure_gate_max={structure_gate.max():.4f}"
                )
            source_weights.append(transfer_weight)
            row_log = ''
            row_stats = None
            if args.row_confidence != 'none' or args.brand_sparsity != 'none' or structure_gate is not None:
                row_stats = summarize_row_weights(transfer_weight)
                row_log = (
                    f", row_weight_mean={row_stats['mean']:.4f}, "
                    f"row_weight_min={row_stats['min']:.4f}, "
                    f"row_weight_max={row_stats['max']:.4f}, "
                    f"row_weight_zero={row_stats['zero_ratio']:.2%}"
                    f"{structure_log}"
                )

            print(
                f"  Source {source_city} -> {target_city}: "
                f"inf_rec min={inf_rec.min():.4f}, max={inf_rec.max():.4f}, "
                f"mean={inf_rec.mean():.4f}, std={inf_rec.std():.4f}, "
                f"transport_conf={transport_conf:.4f}, "
                f"agreement_conf={agreement_conf:.4f}, "
                f"source_weight={source_weight:.4f}, "
                f"time={time.time() - t_start:.1f}s"
                f"{row_log}"
            )

            if int(args.diagnose_sources) > 0:
                single_source_rec = aggregate_recommendations(
                    target_rec,
                    [inf_rec],
                    gamma=args.gamma,
                    weights=[transfer_weight],
                    normalize=args.fusion_norm,
                )
                single_rec, single_ndcg = evaluate_with_scores(single_source_rec, target_dataset, args)
                single_improv_rec = (single_rec - base_rec) / base_rec * 100 if base_rec > 0 else 0
                single_improv_ndcg = (single_ndcg - base_ndcg) / base_ndcg * 100 if base_ndcg > 0 else 0
                row_summary = row_stats or summarize_row_weights(np.asarray([transfer_weight]))
                diagnostics.append({
                    'target': target_city,
                    'source': source_city,
                    'base_rec': base_rec,
                    'single_rec': single_rec,
                    'single_improv_rec': single_improv_rec,
                    'base_ndcg': base_ndcg,
                    'single_ndcg': single_ndcg,
                    'single_improv_ndcg': single_improv_ndcg,
                    'transport_conf': transport_conf,
                    'agreement_conf': agreement_conf,
                    'source_weight': source_weight,
                    'row_weight_mean': row_summary['mean'],
                    'row_weight_zero': row_summary['zero_ratio'],
                })
                print(
                    f"    Diagnostic single-source {source_city}: "
                    f"Recall@{args.topk[-1]}={single_rec:.4f} ({single_improv_rec:+.2f}%), "
                    f"nDCG@{args.topk[-1]}={single_ndcg:.4f} ({single_improv_ndcg:+.2f}%)"
                )

            if use_per_source_valid:
                valid_grid_log = ''
                if use_valid_grid:
                    (
                        valid_multiplier,
                        keep_source,
                        valid_score,
                        valid_rec_imp,
                        valid_ndcg_imp,
                        valid_grid_log,
                    ) = select_validation_multiplier_grid(
                        args,
                        target_rec,
                        inf_rec,
                        transfer_weight,
                        target_dataset,
                        base_valid_rec,
                        base_valid_ndcg,
                    )
                else:
                    single_valid_scores = aggregate_recommendations(
                        target_rec,
                        [inf_rec],
                        gamma=args.gamma,
                        weights=[transfer_weight],
                        normalize=args.fusion_norm,
                    )
                    valid_rec, valid_ndcg = evaluate_with_scores(
                        single_valid_scores,
                        target_dataset,
                        args,
                        split='valid',
                    )
                    keep_source, valid_score, valid_rec_imp, valid_ndcg_imp = should_keep_source_from_valid(
                        args,
                        valid_rec,
                        valid_ndcg,
                        base_valid_rec,
                        base_valid_ndcg,
                    )
                    valid_multiplier = validation_source_multiplier(args, keep_source, valid_score)

                valid_source_multipliers.append(valid_multiplier)
                valid_selection_logs.append(
                    (source_city, keep_source, valid_score, valid_rec_imp, valid_ndcg_imp, valid_multiplier)
                )
                grid_log = f", valid_grid={valid_grid_log}" if valid_grid_log else ''
                print(
                    f"    Validation source-select {source_city}: "
                    f"keep={keep_source}, multiplier={valid_multiplier:.2f}, "
                    f"score={valid_score:+.2f}, margin={effective_valid_min_improv(args):.2f}%, "
                    f"RecImp={valid_rec_imp:+.2f}%, nDCGImp={valid_ndcg_imp:+.2f}%"
                    f"{grid_log}"
                )

        # Aggregate
        if use_per_source_valid:
            source_weights = [
                weight * multiplier
                for weight, multiplier in zip(source_weights, valid_source_multipliers)
            ]
            kept_sources = [city for city, _, _, _, _, multiplier in valid_selection_logs if multiplier > 0]
            selection_log = ', '.join(
                f'{city}:{"keep" if multiplier > 0 else "drop"}({score:+.2f},x{multiplier:.2f})'
                for city, _, score, _, _, multiplier in valid_selection_logs
            )
            print(
                f"  Validation-guided source selection: "
                f"kept={kept_sources if kept_sources else 'none'}; {selection_log}"
            )

        if int(args.source_top_n) > 0 and int(args.source_top_n) < len(source_weights):
            source_scores = np.array([source_weight_score(weight) for weight in source_weights])
            keep = set(np.argsort(source_scores)[-int(args.source_top_n):].tolist())
            kept_sources = [source_cities[idx] for idx in sorted(keep)]
            source_weights = [
                weight if idx in keep else 0.0
                for idx, weight in enumerate(source_weights)
            ]
            score_log = ', '.join(
                f'{city}:{score:.4f}'
                for city, score in zip(source_cities, source_scores)
            )
            print(
                f"  Source top-{int(args.source_top_n)} selection: "
                f"kept={kept_sources}; scores={score_log}"
            )

        if use_global_valid:
            (
                global_multiplier,
                keep_global,
                global_score,
                global_rec_imp,
                global_ndcg_imp,
                global_grid_log,
            ) = select_global_validation_multiplier_grid(
                args,
                target_rec,
                inference_recs,
                source_weights,
                target_dataset,
                base_valid_rec,
                base_valid_ndcg,
            )
            source_weights = [weight * global_multiplier for weight in source_weights]
            print(
                f"  Global validation calibration: "
                f"keep={keep_global}, multiplier={global_multiplier:.2f}, "
                f"score={global_score:+.2f}, RecImp={global_rec_imp:+.2f}%, "
                f"nDCGImp={global_ndcg_imp:+.2f}%, valid_grid={global_grid_log}"
            )

        final_rec = aggregate_recommendations(
            target_rec,
            inference_recs,
            gamma=args.gamma,
            weights=source_weights,
            normalize=args.fusion_norm,
        )
        print(f"  final_rec min={final_rec.min():.4f}, max={final_rec.max():.4f}, mean={final_rec.mean():.4f}, std={final_rec.std():.4f}")
        print(f"  target_rec min={target_rec.min():.4f}, max={target_rec.max():.4f}, mean={target_rec.mean():.4f}, std={target_rec.std():.4f}")
        otc_rec, otc_ndcg = evaluate_with_scores(final_rec, target_dataset, args)

        improv_rec = (otc_rec - base_rec) / base_rec * 100 if base_rec > 0 else 0
        improv_ndcg = (otc_ndcg - base_ndcg) / base_ndcg * 100 if base_ndcg > 0 else 0

        print(f"OTC-{args.backbone}: Recall@{args.topk[-1]}={otc_rec:.4f}, nDCG@{args.topk[-1]}={otc_ndcg:.4f}")
        print(f"Improvement: Recall +{improv_rec:.2f}%, nDCG +{improv_ndcg:.2f}%")

        results[target_city] = {
            'base_rec': base_rec, 'base_ndcg': base_ndcg,
            'otc_rec': otc_rec, 'otc_ndcg': otc_ndcg,
            'improv_rec': improv_rec, 'improv_ndcg': improv_ndcg,
        }

    # Summary
    print(f"\n{'='*60}")
    print(f"Summary: OTC-{args.backbone} (gamma={args.gamma})")
    print(f"{'='*60}")
    print(f"{'City':<12} {'Base Rec@20':>12} {'OTC Rec@20':>12} {'Improv%':>10} "
          f"{'Base nDCG@20':>13} {'OTC nDCG@20':>13} {'Improv%':>10}")
    print('-' * 82)
    for city in CITIES:
        r = results[city]
        print(f"{city:<12} {r['base_rec']:>12.4f} {r['otc_rec']:>12.4f} {r['improv_rec']:>9.2f}% "
              f"{r['base_ndcg']:>13.4f} {r['otc_ndcg']:>13.4f} {r['improv_ndcg']:>9.2f}%")

    if diagnostics:
        print(f"\n{'='*90}")
        print("Single-Source Diagnostics")
        print(f"{'='*90}")
        print(
            f"{'Target':<12} {'Source':<12} {'Rec@20':>8} {'RecImp%':>9} "
            f"{'nDCG@20':>9} {'nDCGImp%':>10} {'SrcW':>8} {'RowMean':>8} {'RowZero':>8}"
        )
        print('-' * 90)
        for row in diagnostics:
            print(
                f"{row['target']:<12} {row['source']:<12} "
                f"{row['single_rec']:>8.4f} {row['single_improv_rec']:>8.2f}% "
                f"{row['single_ndcg']:>9.4f} {row['single_improv_ndcg']:>9.2f}% "
                f"{row['source_weight']:>8.4f} {row['row_weight_mean']:>8.4f} "
                f"{row['row_weight_zero']:>7.2%}"
            )

        if args.diagnostics_out:
            with open(args.diagnostics_out, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(diagnostics[0].keys()))
                writer.writeheader()
                writer.writerows(diagnostics)
            print(f"\nSaved diagnostics to {args.diagnostics_out}")

    return results


if __name__ == '__main__':
    args = parse_args()
    otc_pipeline(args)

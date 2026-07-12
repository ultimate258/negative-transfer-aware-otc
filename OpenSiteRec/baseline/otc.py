import numpy as np
import ot

EPS = 1e-12


def compute_cost_matrix(emb):
    """Compute pairwise squared L2 distance cost matrix for embeddings."""
    return ot.dist(emb, emb, metric='sqeuclidean')


def normalize_cost_matrix(cost):
    """Normalize a non-negative cost matrix to [0, 1]."""
    cost = np.asarray(cost, dtype=np.float64)
    if cost.size == 0:
        return cost
    cost = cost - np.nanmin(cost)
    max_cost = np.nanmax(cost)
    if max_cost <= EPS:
        return np.zeros_like(cost, dtype=np.float64)
    return cost / max_cost


def compute_gw_transport_plan(source_emb, target_emb, max_iter=500, source_cost=None, target_cost=None):
    """Compute the GW transport plan between source and target embeddings."""
    C_s = compute_cost_matrix(source_emb) if source_cost is None else np.asarray(source_cost, dtype=np.float64)
    C_t = compute_cost_matrix(target_emb) if target_cost is None else np.asarray(target_cost, dtype=np.float64)

    C_s = normalize_cost_matrix(C_s)
    C_t = normalize_cost_matrix(C_t)

    p = np.ones(len(source_emb)) / len(source_emb)
    q = np.ones(len(target_emb)) / len(target_emb)

    return ot.gromov_wasserstein(C_s, C_t, p, q, 'square_loss', max_iter=max_iter)


def sparsify_transport_plan(transport_plan, keep_ratio=1.0, min_keep=1):
    """Keep only the strongest source matches for each target node.

    Dense, high-entropy transport plans often produce averaged embeddings that
    behave like noise. Column-wise sparsification preserves each target column's
    original mass while removing weak source contributions.
    """
    if keep_ratio >= 1.0:
        return transport_plan

    T = transport_plan.copy()
    n_source = T.shape[0]
    keep = max(min_keep, int(np.ceil(n_source * keep_ratio)))
    keep = min(keep, n_source)

    top_indices = np.argpartition(T, -keep, axis=0)[-keep:, :]
    mask = np.zeros_like(T, dtype=bool)
    cols = np.arange(T.shape[1])
    mask[top_indices, cols] = True

    sparse_T = np.where(mask, T, 0.0)
    original_col_mass = T.sum(axis=0, keepdims=True)
    sparse_col_mass = sparse_T.sum(axis=0, keepdims=True)
    sparse_T = np.divide(
        sparse_T * original_col_mass,
        sparse_col_mass,
        out=np.zeros_like(sparse_T),
        where=sparse_col_mass > EPS,
    )

    empty_cols = (sparse_col_mass <= EPS).ravel()
    if np.any(empty_cols):
        sparse_T[:, empty_cols] = T[:, empty_cols]

    return sparse_T


def transport_plan_confidence(transport_plan):
    """Estimate alignment confidence from transport-plan concentration.

    The score is in [0, 1]. Values near 0 mean that most target columns receive
    diffuse, almost uniform mass from source nodes, which is a useful warning
    sign for negative transfer.
    """
    T = np.maximum(transport_plan, 0.0)
    col_mass = T.sum(axis=0, keepdims=True)
    probs = np.divide(T, col_mass, out=np.zeros_like(T), where=col_mass > EPS)
    entropy = -np.sum(probs * np.log(probs + EPS), axis=0)
    max_entropy = np.log(max(T.shape[0], 2))
    confidence = 1.0 - entropy / max_entropy
    weights = col_mass.ravel()

    if weights.sum() <= EPS:
        return 0.0

    return float(np.clip(np.average(confidence, weights=weights), 0.0, 1.0))


def normalize_score_matrix(scores, method='none'):
    """Normalize recommendation scores before fusion."""
    if method in (None, 'none'):
        return scores
    if method == 'global_zscore':
        return (scores - scores.mean()) / (scores.std() + EPS)
    if method == 'row_zscore':
        mean = scores.mean(axis=1, keepdims=True)
        std = scores.std(axis=1, keepdims=True)
        return (scores - mean) / (std + EPS)
    if method == 'row_minmax':
        row_min = scores.min(axis=1, keepdims=True)
        row_max = scores.max(axis=1, keepdims=True)
        return (scores - row_min) / (row_max - row_min + EPS)

    raise ValueError(f'Unknown score normalization method: {method}')


def topk_overlap_confidence(target_rec, inference_rec, k=20):
    """Measure how much a transferred ranking agrees with the local model."""
    row_confidence = row_topk_overlap_confidence(target_rec, inference_rec, k)
    return float(np.mean(row_confidence))


def row_topk_overlap_confidence(target_rec, inference_rec, k=20):
    """Return per-brand top-k agreement between local and transferred rankings."""
    k = min(k, target_rec.shape[1], inference_rec.shape[1])
    target_topk = np.argpartition(-target_rec, k - 1, axis=1)[:, :k]
    infer_topk = np.argpartition(-inference_rec, k - 1, axis=1)[:, :k]

    overlaps = np.empty(target_rec.shape[0], dtype=np.float64)
    for idx, (target_items, infer_items) in enumerate(zip(target_topk, infer_topk)):
        overlaps[idx] = len(set(target_items).intersection(infer_items)) / k
    return overlaps


def target_margin_uncertainty(target_rec, k=20):
    """Estimate per-brand uncertainty from the local model's top-k cutoff gap.

    A small gap between the k-th and (k+1)-th item means the local top-k boundary
    is unstable, so transfer is allowed to have more influence for that brand.
    """
    if target_rec.shape[1] <= 1:
        return np.ones(target_rec.shape[0], dtype=np.float64)

    scores = normalize_score_matrix(target_rec, 'row_zscore')
    k = min(k, scores.shape[1] - 1)
    top = np.partition(scores, -(k + 1), axis=1)[:, -(k + 1):]
    top = np.sort(top, axis=1)[:, ::-1]
    margin = np.maximum(top[:, k - 1] - top[:, k], 0.0)
    scale = np.median(margin[margin > EPS]) if np.any(margin > EPS) else 1.0
    uncertainty = np.exp(-margin / (scale + EPS))
    return np.clip(uncertainty, 0.0, 1.0)


def summarize_row_weights(row_weights):
    """Summarize row-wise weights for logging."""
    row_weights = np.asarray(row_weights)
    return {
        'mean': float(row_weights.mean()),
        'min': float(row_weights.min()),
        'max': float(row_weights.max()),
        'zero_ratio': float(np.mean(row_weights <= EPS)),
    }


def apply_row_weight_floor(row_weights, min_weight=0.0):
    """Zero out weak row-level transfer weights."""
    row_weights = np.asarray(row_weights, dtype=np.float64)
    if min_weight <= 0:
        return row_weights
    return np.where(row_weights >= min_weight, row_weights, 0.0)


def brand_sparsity_weights(train_counts, mode='none', power=1.0, floor=0.0, cap=1.0):
    """Compute per-brand transfer weights from target-city sample sparsity.

    Low-count brands receive larger transfer weights because their local
    supervision is weaker. High-count brands are treated as more reliable in the
    target city and therefore receive less transfer.
    """
    if mode in (None, 'none') or train_counts is None:
        return None

    counts = np.asarray(train_counts, dtype=np.float64)
    counts = np.maximum(counts, 0.0)
    positive_counts = counts[counts > 0]
    if positive_counts.size == 0:
        return np.ones_like(counts, dtype=np.float64)

    normalize = False
    base_mode = mode
    if mode.endswith('_norm'):
        normalize = True
        base_mode = mode[:-5]

    if base_mode == 'inverse':
        scale = np.median(positive_counts)
        weights = scale / (counts + scale + EPS)
    elif base_mode == 'inverse_sqrt':
        scale = np.median(positive_counts)
        weights = np.sqrt(scale / (counts + scale + EPS))
    elif base_mode == 'log_inverse':
        max_count = positive_counts.max()
        weights = 1.0 - np.log1p(counts) / (np.log1p(max_count) + EPS)
    else:
        raise ValueError(
            f"Unknown brand_sparsity={mode}. "
            "Use one of: none, inverse, inverse_sqrt, log_inverse, "
            "inverse_norm, inverse_sqrt_norm, log_inverse_norm."
        )

    if normalize:
        positive_weights = weights[counts > 0]
        weights = weights / (positive_weights.mean() + EPS)

    weights = np.clip(weights, 0.0, cap)
    weights = np.maximum(weights, floor)
    return weights ** power


def build_row_transfer_weights(
    target_rec,
    inference_rec,
    source_weight=1.0,
    mode='none',
    k=20,
    min_weight=0.0,
    power=1.0,
    brand_counts=None,
    sparsity_mode='none',
    sparsity_power=1.0,
    sparsity_floor=0.0,
    sparsity_cap=1.0,
):
    """Build per-brand transfer weights for a source-target city pair."""
    sparsity = brand_sparsity_weights(
        brand_counts,
        mode=sparsity_mode,
        power=sparsity_power,
        floor=sparsity_floor,
        cap=sparsity_cap,
    )
    if mode == 'none' and sparsity is None:
        return source_weight

    if mode == 'none':
        row_weights = np.ones(target_rec.shape[0], dtype=np.float64)
    else:
        agreement = row_topk_overlap_confidence(target_rec, inference_rec, k)
        uncertainty = target_margin_uncertainty(target_rec, k)

        if mode == 'agreement':
            row_weights = agreement
        elif mode == 'uncertainty':
            row_weights = uncertainty
        elif mode == 'hybrid':
            row_weights = np.sqrt(np.maximum(agreement, 0.0) * np.maximum(uncertainty, 0.0))
        else:
            raise ValueError(
                f"Unknown row_confidence={mode}. "
                "Use one of: none, agreement, uncertainty, hybrid."
            )

    if sparsity is not None:
        row_weights = row_weights * sparsity

    row_weights = source_weight * np.maximum(row_weights, 0.0) ** power
    return apply_row_weight_floor(row_weights, min_weight)


def project_embeddings(source_emb, transport_plan):
    """Project source embeddings to target space via the transport plan."""
    n_target = transport_plan.shape[1]
    return (transport_plan.T @ source_emb) * n_target


def compute_inference_rec(projected_brand_emb, projected_region_emb):
    """Compute transferred recommendation scores from projected embeddings."""
    return projected_brand_emb @ projected_region_emb.T


def aggregate_recommendations(target_rec, inference_recs, gamma=1.0, weights=None, normalize='none'):
    """Aggregate direct recommendation scores with transferred scores."""
    if weights is None:
        weights = [1.0] * len(inference_recs)

    result = normalize_score_matrix(target_rec, normalize).copy()
    for inf_rec, weight in zip(inference_recs, weights):
        inf_scores = normalize_score_matrix(inf_rec, normalize)
        weight = np.asarray(weight)
        if weight.ndim == 0:
            result += gamma * float(weight) * inf_scores
        else:
            result += gamma * weight.reshape(-1, 1) * inf_scores

    return result

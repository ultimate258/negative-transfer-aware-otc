import ast
import os

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from otc import compute_cost_matrix, normalize_cost_matrix


EPS = 1e-12
DATA_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
CATE_WEIGHTS = {
    'cate_1': 0.5,
    'cate_2': 1.0,
    'cate_3': 1.5,
}


def _city_path(city, suffix):
    return os.path.join(DATA_ROOT, city, f'{city}_{suffix}')


def _normalize_key(value):
    if pd.isna(value):
        return ''
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _parse_relation_list(value):
    if isinstance(value, list):
        return value
    if isinstance(value, tuple) or isinstance(value, set):
        return list(value)
    if pd.isna(value):
        return []
    if isinstance(value, str):
        value = value.strip()
        if not value or value == '[]':
            return []
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, list):
                return parsed
            return [parsed]
        except (ValueError, SyntaxError):
            return []
    return []


def _load_filtered_kg(city, threshold):
    df = pd.read_pickle(_city_path(city, 'KG_plus.pkl'))
    brand_counts = df['Brand'].value_counts()
    kept_brands = brand_counts[brand_counts >= threshold].index
    return df[df['Brand'].isin(kept_brands)].reset_index(drop=True)


def _brand_mapping(filtered_kg):
    brand_to_id = {}
    for brand in filtered_kg['Brand']:
        if brand not in brand_to_id:
            brand_to_id[brand] = len(brand_to_id)
    return brand_to_id


def _region_mapping(filtered_kg):
    mapping = {}
    for _, row in filtered_kg[['Region', 'Region_ID']].drop_duplicates().iterrows():
        mapping[_normalize_key(row['Region'])] = int(row['Region_ID'])
    return mapping


def _category_profile_features(filtered_kg, id_col, n_nodes):
    tokens = {}
    rows = []
    cols = []
    vals = []

    for _, row in filtered_kg.iterrows():
        node_id = int(row[id_col])
        if node_id < 0 or node_id >= n_nodes:
            continue
        for cate_col, weight in CATE_WEIGHTS.items():
            token_value = row.get(cate_col)
            if pd.isna(token_value):
                continue
            token = f'{cate_col}:{token_value}'
            token_id = tokens.setdefault(token, len(tokens))
            rows.append(node_id)
            cols.append(token_id)
            vals.append(weight)

    if not tokens:
        return np.zeros((n_nodes, 0), dtype=np.float64)

    features = np.zeros((n_nodes, len(tokens)), dtype=np.float64)
    np.add.at(features, (rows, cols), vals)
    return features


def _cosine_similarity(features):
    if features.shape[1] == 0:
        return np.eye(features.shape[0], dtype=np.float64)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    normalized = np.divide(features, norms, out=np.zeros_like(features), where=norms > EPS)
    similarity = np.clip(normalized @ normalized.T, 0.0, 1.0)
    np.fill_diagonal(similarity, 1.0)
    return similarity


def _category_profile_cost(filtered_kg, id_col, n_nodes):
    features = _category_profile_features(filtered_kg, id_col, n_nodes)
    if features.shape[1] == 0:
        return np.zeros((n_nodes, n_nodes), dtype=np.float64)

    similarity = _cosine_similarity(features)
    cost = 1.0 - np.clip(similarity, 0.0, 1.0)
    np.fill_diagonal(cost, 0.0)
    return normalize_cost_matrix(cost)


def _relation_adjacency(n_nodes, relation_df, key_col, relation_cols, key_to_id):
    adjacency = np.zeros((n_nodes, n_nodes), dtype=bool)

    for _, row in relation_df.iterrows():
        src = key_to_id.get(_normalize_key(row[key_col]))
        if src is None or src < 0 or src >= n_nodes:
            continue
        for relation_col in relation_cols:
            for dst_key in _parse_relation_list(row.get(relation_col)):
                dst = key_to_id.get(_normalize_key(dst_key))
                if dst is None or dst < 0 or dst >= n_nodes or dst == src:
                    continue
                adjacency[src, dst] = True
                adjacency[dst, src] = True

    return adjacency


def _relation_graph_cost(n_nodes, relation_df, key_col, relation_cols, key_to_id):
    adjacency = _relation_adjacency(n_nodes, relation_df, key_col, relation_cols, key_to_id)
    if not np.any(adjacency):
        return np.zeros((n_nodes, n_nodes), dtype=np.float64)

    distances = shortest_path(
        csr_matrix(adjacency.astype(np.float64)),
        directed=False,
        unweighted=True,
    )
    finite = np.isfinite(distances)
    finite_positive = distances[finite & (distances > 0)]
    if finite_positive.size == 0:
        return np.zeros((n_nodes, n_nodes), dtype=np.float64)

    disconnected = finite_positive.max() + 1.0
    distances = np.where(finite, distances, disconnected)
    np.fill_diagonal(distances, 0.0)
    return normalize_cost_matrix(distances)


def _region_geo_cost(filtered_kg, n_regions):
    coords = np.full((n_regions, 2), np.nan, dtype=np.float64)
    grouped = filtered_kg.groupby('Region_ID')[['Latitude', 'Longitude']].mean()
    for region_id, row in grouped.iterrows():
        region_id = int(region_id)
        if 0 <= region_id < n_regions:
            coords[region_id] = [row['Latitude'], row['Longitude']]

    valid = np.isfinite(coords).all(axis=1)
    if valid.sum() <= 1:
        return np.zeros((n_regions, n_regions), dtype=np.float64)

    radians = np.radians(coords)
    lat = radians[:, 0]
    lon = radians[:, 1]
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2.0) ** 2
    distances = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    invalid_pairs = ~(valid[:, None] & valid[None, :])
    finite_distances = distances[~invalid_pairs]
    fill_value = finite_distances.max() if finite_distances.size else 0.0
    distances[invalid_pairs] = fill_value
    np.fill_diagonal(distances, 0.0)
    return normalize_cost_matrix(distances)


def _combine_costs(components):
    total_weight = sum(weight for weight, _ in components if weight > 0)
    if total_weight <= EPS:
        return None

    combined = None
    for weight, cost in components:
        if weight <= 0 or cost is None:
            continue
        contribution = weight * normalize_cost_matrix(cost)
        combined = contribution if combined is None else combined + contribution

    if combined is None:
        return None

    combined = combined / total_weight
    np.fill_diagonal(combined, 0.0)
    return normalize_cost_matrix(combined)


def _combine_similarities(components):
    total_weight = sum(weight for weight, _ in components if weight > 0)
    if total_weight <= EPS:
        return None

    combined = None
    for weight, similarity in components:
        if weight <= 0 or similarity is None:
            continue
        contribution = weight * np.clip(similarity, 0.0, 1.0)
        combined = contribution if combined is None else combined + contribution

    if combined is None:
        return None

    combined = np.clip(combined / total_weight, 0.0, 1.0)
    np.fill_diagonal(combined, 1.0)
    return combined


def _uses_feature_cost(mode):
    return mode in ('feature', 'hybrid')


def _uses_graph_cost(mode):
    return mode in ('graph', 'hybrid')


def build_city_gw_cost_matrices(city, threshold, brand_emb, region_emb, args):
    """Build optional feature/graph-aware intra-city costs for GW."""
    mode = args.gw_cost
    if mode in (None, 'embedding', 'none'):
        return None, None
    if mode not in ('feature', 'graph', 'hybrid'):
        raise ValueError("gw_cost must be one of: embedding, feature, graph, hybrid")

    filtered_kg = _load_filtered_kg(city, threshold)
    brand_to_id = _brand_mapping(filtered_kg)
    region_to_id = _region_mapping(filtered_kg)

    n_brands = brand_emb.shape[0]
    n_regions = region_emb.shape[0]
    brand_components = [(float(args.gw_emb_weight), compute_cost_matrix(brand_emb))]
    region_components = [(float(args.gw_emb_weight), compute_cost_matrix(region_emb))]

    if _uses_feature_cost(mode):
        brand_id_kg = filtered_kg.copy()
        brand_id_kg['Brand_Node_ID'] = brand_id_kg['Brand'].map(brand_to_id)
        brand_components.append((
            float(args.gw_feature_weight),
            _category_profile_cost(brand_id_kg, 'Brand_Node_ID', n_brands),
        ))
        region_components.append((
            float(args.gw_feature_weight),
            _category_profile_cost(filtered_kg, 'Region_ID', n_regions),
        ))
        region_components.append((
            float(args.gw_geo_weight),
            _region_geo_cost(filtered_kg, n_regions),
        ))

    if _uses_graph_cost(mode):
        brand_relations = pd.read_pickle(_city_path(city, 'brands.pkl'))
        region_relations = pd.read_pickle(_city_path(city, 'regions.pkl'))
        brand_components.append((
            float(args.gw_graph_weight),
            _relation_graph_cost(
                n_brands,
                brand_relations,
                key_col='Brand',
                relation_cols=('Competitive', 'Related'),
                key_to_id={_normalize_key(k): v for k, v in brand_to_id.items()},
            ),
        ))
        region_components.append((
            float(args.gw_graph_weight),
            _relation_graph_cost(
                n_regions,
                region_relations,
                key_col='Region',
                relation_cols=('Nearby', 'Similar'),
                key_to_id=region_to_id,
            ),
        ))

    return _combine_costs(brand_components), _combine_costs(region_components)


def build_city_structure_gate_data(city, threshold, n_brands, n_regions, args):
    """Build target-side structural priors used as transfer gates."""
    mode = args.structure_gate
    if mode in (None, 'none'):
        return None
    if mode not in ('region', 'category', 'peer', 'hybrid'):
        raise ValueError("structure_gate must be one of: none, region, category, peer, hybrid")

    filtered_kg = _load_filtered_kg(city, threshold)
    brand_to_id = _brand_mapping(filtered_kg)
    region_to_id = _region_mapping(filtered_kg)

    brand_id_kg = filtered_kg.copy()
    brand_id_kg['Brand_Node_ID'] = brand_id_kg['Brand'].map(brand_to_id)
    brand_features = _category_profile_features(brand_id_kg, 'Brand_Node_ID', n_brands)
    region_features = _category_profile_features(filtered_kg, 'Region_ID', n_regions)
    brand_norms = np.linalg.norm(brand_features, axis=1, keepdims=True)
    region_norms = np.linalg.norm(region_features, axis=1, keepdims=True)
    brand_features = np.divide(brand_features, brand_norms, out=np.zeros_like(brand_features), where=brand_norms > EPS)
    region_features = np.divide(region_features, region_norms, out=np.zeros_like(region_features), where=region_norms > EPS)

    brand_region_affinity = brand_features @ region_features.T if brand_features.shape[1] else None
    if brand_region_affinity is not None:
        brand_region_affinity = np.clip(brand_region_affinity, 0.0, 1.0)

    relation_components = []
    if mode in ('region', 'peer', 'hybrid'):
        region_relations = pd.read_pickle(_city_path(city, 'regions.pkl'))
        region_graph_cost = _relation_graph_cost(
            n_regions,
            region_relations,
            key_col='Region',
            relation_cols=('Nearby', 'Similar'),
            key_to_id=region_to_id,
        )
        relation_components.append((float(args.structure_graph_weight), 1.0 - region_graph_cost))

    if mode in ('category', 'region', 'peer', 'hybrid'):
        relation_components.append((float(args.structure_feature_weight), _cosine_similarity(region_features)))
        relation_components.append((float(args.structure_geo_weight), 1.0 - _region_geo_cost(filtered_kg, n_regions)))

    region_similarity = _combine_similarities(relation_components)

    brand_neighbors = None
    if mode in ('peer', 'hybrid'):
        brand_relations = pd.read_pickle(_city_path(city, 'brands.pkl'))
        brand_adj = _relation_adjacency(
            n_brands,
            brand_relations,
            key_col='Brand',
            relation_cols=('Competitive', 'Related'),
            key_to_id={_normalize_key(k): v for k, v in brand_to_id.items()},
        )
        brand_neighbors = [np.flatnonzero(brand_adj[idx]) for idx in range(n_brands)]

    return {
        'brand_region_affinity': brand_region_affinity,
        'region_similarity': region_similarity,
        'brand_neighbors': brand_neighbors,
    }


def _topk_indices(scores, k):
    k = min(k, scores.shape[1])
    if k <= 0:
        return np.empty((scores.shape[0], 0), dtype=np.int64)
    return np.argpartition(-scores, k - 1, axis=1)[:, :k]


def _region_structural_agreement(target_rec, inference_rec, region_similarity, k):
    if region_similarity is None:
        return None

    target_topk = _topk_indices(target_rec, k)
    infer_topk = _topk_indices(inference_rec, k)
    agreement = np.ones(target_rec.shape[0], dtype=np.float64)

    for row, (target_items, infer_items) in enumerate(zip(target_topk, infer_topk)):
        if len(target_items) == 0 or len(infer_items) == 0:
            continue
        pair_sim = region_similarity[np.ix_(infer_items, target_items)]
        agreement[row] = float(pair_sim.max(axis=1).mean())

    return np.clip(agreement, 0.0, 1.0)


def _category_affinity_gate(inference_rec, brand_region_affinity, k):
    if brand_region_affinity is None:
        return None

    infer_topk = _topk_indices(inference_rec, k)
    gate = np.ones(inference_rec.shape[0], dtype=np.float64)
    for row, items in enumerate(infer_topk):
        if len(items) == 0:
            continue
        gate[row] = float(brand_region_affinity[row, items].mean())
    return np.clip(gate, 0.0, 1.0)


def _peer_agreement_gate(inference_rec, target_rec, region_similarity, brand_neighbors, k):
    if region_similarity is None or brand_neighbors is None:
        return None

    infer_topk = _topk_indices(inference_rec, k)
    gate = np.ones(inference_rec.shape[0], dtype=np.float64)

    for row, items in enumerate(infer_topk):
        neighbors = brand_neighbors[row]
        if len(neighbors) == 0 or len(items) == 0:
            continue
        peer_scores = target_rec[neighbors].mean(axis=0)
        peer_topk = np.argpartition(-peer_scores, min(k, peer_scores.shape[0]) - 1)[:min(k, peer_scores.shape[0])]
        pair_sim = region_similarity[np.ix_(items, peer_topk)]
        gate[row] = float(pair_sim.max(axis=1).mean())

    return np.clip(gate, 0.0, 1.0)


def compute_structure_transfer_gate(target_rec, inference_rec, gate_data, args):
    """Compute per-brand structure agreement multipliers in [0, 1]."""
    mode = args.structure_gate
    if mode in (None, 'none') or gate_data is None:
        return None

    k = int(args.structure_topk)
    if k <= 0:
        k = int(args.agreement_topk)

    components = []
    if mode in ('region', 'hybrid'):
        components.append(_region_structural_agreement(
            target_rec,
            inference_rec,
            gate_data.get('region_similarity'),
            k,
        ))
    if mode in ('category', 'hybrid'):
        components.append(_category_affinity_gate(
            inference_rec,
            gate_data.get('brand_region_affinity'),
            k,
        ))
    if mode in ('peer', 'hybrid'):
        components.append(_peer_agreement_gate(
            inference_rec,
            target_rec,
            gate_data.get('region_similarity'),
            gate_data.get('brand_neighbors'),
            k,
        ))

    components = [component for component in components if component is not None]
    if not components:
        return None

    stacked = np.vstack([np.clip(component, EPS, 1.0) for component in components])
    gate = np.exp(np.mean(np.log(stacked), axis=0))
    gate = np.maximum(gate, float(args.structure_gate_floor))
    gate = np.clip(gate, 0.0, 1.0) ** float(args.structure_gate_power)

    blend = float(args.structure_gate_blend)
    if blend < 0 or blend > 1:
        raise ValueError("--structure_gate_blend must be in [0, 1]")
    return (1.0 - blend) + blend * gate

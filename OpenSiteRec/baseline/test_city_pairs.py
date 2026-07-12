#!/usr/bin/env python3
"""
Test different city combinations to see which pairs work best with OTC
"""

import torch
import numpy as np
import argparse
from data_utils import OpenSiteRec, split
from model import VanillaMF, LightGCN
from otc import compute_gw_transport_plan, project_embeddings, compute_inference_rec, aggregate_recommendations
from eval_utils import PrecisionRecall_atK, NDCG_atK, get_label

def test_city_pair(source_city, target_city, backbone='MF', gamma=0.1):
    """Test OTC effect between two specific cities."""

    print(f"\n=== Testing: {source_city} -> {target_city} ===")

    # Prepare data
    args = type('Args', (), {
        'lr': 0.001,
        'dropout': 0.3,
        'cuda': 0,
        'epochs': 50,
        'weight_decay': 1e-4,
        'seed': 42,
        'backbone': backbone,
        'dim': 100,
        'threshold': 5,
        'topk': [20],
        'batch_size': 128,
    })()

    # Train on both cities
    models = {}
    datasets = {}
    brand_embs = {}
    region_embs = {}

    for city in [source_city, target_city]:
        split(city, args.threshold)
        dataset = OpenSiteRec(args)
        args.user_num = dataset.n_user
        args.item_num = dataset.m_item
        args.cate_num = dataset.k_cate
        args.Graph = dataset.Graph

        device = torch.device('cuda' if args.cuda >= 0 else 'cpu')
        model = eval(backbone)(args).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        # Quick training
        for epoch in range(30):
            model.train()
            model.mode = 'train'
            dataset.uniform_sampling()
            batch_num = dataset.trainDataSize // args.batch_size + 1

            for i in range(min(batch_num, 5)):
                end = min((i+1)*args.batch_size, dataset.trainDataSize)
                indices = torch.arange(i*args.batch_size, end)
                batch = dataset.S[indices]
                users = batch[:, 0].to(device)
                pos_items = batch[:, 1].to(device)
                neg_items = batch[:, 2].to(device)

                if backbone == 'LightGCN':
                    loss, reg_loss = model.bpr_loss(users, pos_items, neg_items)
                else:
                    loss, reg_loss = model.bpr_loss(users, pos_items, neg_items)

                loss = loss + args.weight_decay * reg_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        # Extract embeddings
        model.eval()
        model.mode = 'test'
        brand_emb, region_emb = model.get_embeddings()
        brand_emb = brand_emb.cpu().numpy()
        region_emb = region_emb.cpu().numpy()

        models[city] = model
        datasets[city] = dataset
        brand_embs[city] = brand_emb
        region_embs[city] = region_emb

        print(f"Trained {city}: brands={brand_emb.shape[0]}, regions={region_emb.shape[0]}")

    # Evaluate single city baseline
    target_model = models[target_city]
    target_dataset = datasets[target_city]

    device = torch.device('cuda' if args.cuda >= 0 else 'cpu')

    with torch.no_grad():
        brand_emb_t, region_emb_t = target_model.get_embeddings()
        brand_emb_t = brand_emb_t.to(device)
        region_emb_t = region_emb_t.to(device)
        target_rec = (brand_emb_t @ region_emb_t.T).cpu().numpy()

    base_rec, base_ndcg = evaluate_with_scores(target_rec, target_dataset, args)
    print(f"Baseline {target_city}: Rec@20={base_rec:.4f}, nDCG@20={base_ndcg:.4f}")

    # Test cross-city transfer
    # Transport from source to target
    T_brand = compute_gw_transport_plan(brand_embs[source_city], brand_embs[target_city])
    T_region = compute_gw_transport_plan(region_embs[source_city], region_embs[target_city])

    # Project embeddings
    proj_brand = project_embeddings(brand_embs[source_city], T_brand)
    proj_region = project_embeddings(region_embs[source_city], T_region)

    # Compute inference recommendation
    inf_rec = compute_inference_rec(proj_brand, proj_region)

    # Aggregate
    final_rec = aggregate_recommendations(target_rec, [inf_rec], gamma=gamma)

    otc_rec, otc_ndcg = evaluate_with_scores(final_rec, target_dataset, args)

    rec_improve = (otc_rec - base_rec) / base_rec * 100
    ndcg_improve = (otc_ndcg - base_ndcg) / base_ndcg * 100

    print(f"OTC Result: Rec@20={otc_rec:.4f}, nDCG@20={otc_ndcg:.4f}")
    print(f"Improvement: Rec +{rec_improve:.2f}%, nDCG +{ndcg_improve:.2f}%")

    return {
        'source': source_city,
        'target': target_city,
        'base_rec': base_rec,
        'otc_rec': otc_rec,
        'rec_improve': rec_improve,
        'base_ndcg': base_ndcg,
        'otc_ndcg': otc_ndcg,
        'ndcg_improve': ndcg_improve
    }

def evaluate_with_scores(rec_scores, dataset, args):
    """Evaluate using pre-computed recommendation scores."""
    testDict = dataset.testDict
    rec_total, ndcg_total = 0., 0.
    users = list(testDict.keys())
    items_list = [testDict[u] for u in users]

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

    return rec_total / len(users), ndcg_total / len(users)

def test_all_pairs():
    """Test all possible city pairs with MF and OTC."""

    cities = ['Chicago', 'NYC', 'Singapore', 'Tokyo']
    results = []

    print("Testing all city pairs with OTC-MF (gamma=0.1)")
    print("=" * 70)

    for i, source in enumerate(cities):
        for target in cities[i+1:]:  # Avoid self and duplicates
            result = test_city_pair(source, target, 'MF', 0.1)
            results.append(result)

    # Summary
    print("\n" + "=" * 70)
    print("Summary of all city pairs:")
    print(f"{'Source':<10} {'Target':<10} {'Rec@20':<10} {'Improve%':<10}")
    print("-" * 40)

    for result in results:
        print(f"{result['source']:<10} {result['target']:<10} "
              f"{result['otc_rec']:<10.4f} {result['rec_improve']:<+8.2f}")

    return results

if __name__ == '__main__':
    test_all_pairs()
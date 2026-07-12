#!/usr/bin/env python3
"""
Quick test script for LightGCN with different gamma values
"""

import torch
import numpy as np
from data_utils import OpenSiteRec, split
from model import LightGCN
from otc import compute_gw_transport_plan, project_embeddings, compute_inference_rec, aggregate_recommendations
from eval_utils import PrecisionRecall_atK, NDCG_atK, get_label

def quick_test_lightgcn(city='Chicago', gamma_list=[0.01, 0.001, 0.0001]):
    """Test LightGCN with different gamma values on a single target city."""

    print(f"Testing LightGCN on {city}")
    print("=" * 50)

    # Prepare data
    args = type('Args', (), {
        'lr': 0.001,
        'dropout': 0.3,
        'cuda': 0,
        'epochs': 30,
        'weight_decay': 1e-4,
        'seed': 42,
        'backbone': 'LightGCN',
        'dim': 100,
        'threshold': 5,
        'topk': [20],
        'batch_size': 128,
    })()

    split(city, args.threshold)
    dataset = OpenSiteRec(args)
    args.user_num = dataset.n_user
    args.item_num = dataset.m_item
    args.cate_num = dataset.k_cate
    args.Graph = dataset.Graph

    device = torch.device('cuda' if args.cuda >= 0 else 'cpu')

    # Quick train
    model = LightGCN(args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_rec, best_ndcg = 0, 0

    for epoch in range(10):  # Quick training for testing
        model.train()
        model.mode = 'train'
        dataset.uniform_sampling()
        batch_num = dataset.trainDataSize // args.batch_size + 1

        for i in range(min(batch_num, 10)):  # Limit iterations
            end = min((i+1)*args.batch_size, dataset.trainDataSize)
            indices = torch.arange(i*args.batch_size, end)
            batch = dataset.S[indices]
            users = batch[:, 0].to(device)
            pos_items = batch[:, 1].to(device)
            neg_items = batch[:, 2].to(device)

            loss, reg_loss = model.bpr_loss(users, pos_items, neg_items)
            loss = loss + args.weight_decay * reg_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Quick evaluation
        if (epoch+1) % 5 == 0:
            model.eval()
            model.mode = 'test'
            testDict = dataset.testDict

            users = list(testDict.keys())
            items_list = [testDict[u] for u in users]
            batch_users = users
            batch_items = items_list

            with torch.no_grad():
                ratings = model(torch.LongTensor(batch_users).to(device))
                _, ratings_K = torch.topk(ratings, k=20)
                ratings_K = ratings_K.cpu().numpy()

            r = get_label(batch_items, ratings_K)
            _, rec = PrecisionRecall_atK(batch_items, r, 20)
            _, ndcg = NDCG_atK(batch_items, r, 20)

            if rec > best_rec:
                best_rec = rec
                best_ndcg = ndcg
            print(f'Epoch {epoch}: Rec@20={rec:.4f}, nDCG@20={ndcg:.4f}')

    # Extract embeddings and test OTC
    model.eval()
    model.mode = 'test'
    brand_emb, region_emb = model.get_embeddings()
    brand_emb = brand_emb.cpu().numpy()
    region_emb = region_emb.cpu().numpy()

    print(f"\nOTC Results for {city}:")
    print(f"{'gamma':<10} {'Rec@20':<10} {'nDCG@20':<10} {'Improve%':<10}")
    print("-" * 40)

    # Test single city (no cross-city transfer)
    target_rec = brand_emb @ region_emb.T
    base_rec, base_ndcg = evaluate_with_scores(target_rec, dataset, args)

    print(f"Baseline   {base_rec:.4f}   {base_ndcg:.4f}")

    for gamma in gamma_list:
        # Mock cross-city: use same city as source
        T_brand = compute_gw_transport_plan(brand_emb, brand_emb)
        T_region = compute_gw_transport_plan(region_emb, region_emb)

        proj_brand = project_embeddings(brand_emb, T_brand)
        proj_region = project_embeddings(region_emb, T_region)

        inf_rec = compute_inference_rec(proj_brand, proj_region)
        final_rec = aggregate_recommendations(target_rec, [inf_rec], gamma)

        otc_rec, otc_ndcg = evaluate_with_scores(final_rec, dataset, args)

        rec_improve = (otc_rec - base_rec) / base_rec * 100
        ndcg_improve = (otc_ndcg - base_ndcg) / base_ndcg * 100

        print(f"{gamma:<10} {otc_rec:<10.4f} {otc_ndcg:<10.4f} {rec_improve:<+8.2f}")

def evaluate_with_scores(rec_scores, dataset, args):
    """Evaluate using pre-computed recommendation scores (numpy array)."""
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

    n_users = len(users)
    return rec_total / n_users, ndcg_total / n_users

if __name__ == '__main__':
    quick_test_lightgcn('Chicago', [0.01, 0.001, 0.0001])
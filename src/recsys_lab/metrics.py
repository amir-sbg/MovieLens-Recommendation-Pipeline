from __future__ import annotations

from itertools import combinations
from math import log2
from typing import Iterable

import numpy as np


def rmse(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    true = np.asarray(list(y_true), dtype=float)
    pred = np.asarray(list(y_pred), dtype=float)
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if true.size == 0:
        raise ValueError("cannot compute RMSE on an empty input")
    return float(np.sqrt(np.mean((true - pred) ** 2)))


def mae(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    true = np.asarray(list(y_true), dtype=float)
    pred = np.asarray(list(y_pred), dtype=float)
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if true.size == 0:
        raise ValueError("cannot compute MAE on an empty input")
    return float(np.mean(np.abs(true - pred)))


def rating_metrics(y_true: Iterable[float], y_pred: Iterable[float]) -> dict[str, float]:
    true = np.asarray(list(y_true), dtype=float)
    pred = np.asarray(list(y_pred), dtype=float)
    if not np.isfinite(true).all() or not np.isfinite(pred).all():
        raise ValueError("ratings must contain only finite values")
    return {
        "rmse": rmse(true, pred),
        "mae": mae(true, pred),
        "mean_bias": float(np.mean(pred - true)),
    }


def rating_error_profile(
    y_true: Iterable[float],
    y_pred: Iterable[float],
) -> dict[str, float]:
    """Summarize typical and worst-case rating errors for model debugging."""

    true = np.asarray(list(y_true), dtype=float)
    pred = np.asarray(list(y_pred), dtype=float)
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if true.size == 0:
        raise ValueError("cannot profile an empty input")
    if not np.isfinite(true).all() or not np.isfinite(pred).all():
        raise ValueError("ratings must contain only finite values")
    absolute_error = np.abs(pred - true)
    return {
        "mae": float(absolute_error.mean()),
        "p90_absolute_error": float(np.quantile(absolute_error, 0.90)),
        "maximum_absolute_error": float(absolute_error.max()),
        "underprediction_rate": float(np.mean(pred < true)),
        "overprediction_rate": float(np.mean(pred > true)),
    }


def rating_calibration(
    y_true: Iterable[float],
    y_pred: Iterable[float],
    bins: int = 5,
    rating_range: tuple[float, float] = (1.0, 5.0),
) -> dict[str, float | list[dict[str, float | int]]]:
    true = np.asarray(list(y_true), dtype=float)
    pred = np.asarray(list(y_pred), dtype=float)
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if true.size == 0:
        raise ValueError("cannot calibrate an empty input")
    if not np.isfinite(true).all() or not np.isfinite(pred).all():
        raise ValueError("ratings must contain only finite values")
    if bins < 1:
        raise ValueError("bins must be positive")
    low, high = rating_range
    if low >= high:
        raise ValueError("rating_range must be increasing")

    edges = np.linspace(low, high, bins + 1)
    rows = []
    weighted_gap = 0.0
    for index in range(bins):
        selected = (pred >= edges[index]) & (
            (pred < edges[index + 1]) if index < bins - 1 else (pred <= edges[index + 1])
        )
        count = int(selected.sum())
        if count:
            mean_prediction = float(pred[selected].mean())
            mean_rating = float(true[selected].mean())
            gap = mean_prediction - mean_rating
            weighted_gap += count / true.size * abs(gap)
        else:
            mean_prediction = mean_rating = gap = 0.0
        rows.append(
            {
                "bin": index,
                "count": count,
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "mean_prediction": mean_prediction,
                "mean_rating": mean_rating,
                "bias": gap,
            }
        )
    return {"calibration_mae": float(weighted_gap), "bins": rows}


def rating_calibration_fit(
    y_true: Iterable[float],
    y_pred: Iterable[float],
) -> dict[str, float]:
    """Fit observed ratings on predictions to expose calibration slope and bias."""

    true = np.asarray(list(y_true), dtype=float)
    pred = np.asarray(list(y_pred), dtype=float)
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if true.size < 2:
        raise ValueError("calibration fit requires at least two observations")
    if not np.isfinite(true).all() or not np.isfinite(pred).all():
        raise ValueError("ratings must contain only finite values")
    centered = pred - pred.mean()
    variance = float(np.dot(centered, centered))
    if variance <= 1e-12:
        raise ValueError("predictions must contain at least two distinct values")
    slope = float(np.dot(centered, true - true.mean()) / variance)
    intercept = float(true.mean() - slope * pred.mean())
    fitted = intercept + slope * pred
    residual = true - fitted
    total = float(np.dot(true - true.mean(), true - true.mean()))
    r_squared = 1.0 - float(np.dot(residual, residual)) / total if total > 1e-12 else 0.0
    return {
        "slope": slope,
        "intercept": intercept,
        "r_squared": r_squared,
    }


def _top_k(items: list[int], k: int) -> list[int]:
    if k < 1:
        raise ValueError("k must be positive")
    unique = []
    seen = set()
    for item in items:
        if item in seen:
            continue
        unique.append(item)
        seen.add(item)
        if len(unique) == k:
            break
    return unique


def precision_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    top = _top_k(recommended, k)
    if not top:
        return 0.0
    hits = sum(1 for item in top if item in relevant)
    return hits / len(top)


def recall_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    top = _top_k(recommended, k)
    hits = sum(1 for item in top if item in relevant)
    return hits / len(relevant)


def average_precision_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    top = _top_k(recommended, k)
    running_hits = 0
    precision_sum = 0.0
    for rank, item in enumerate(top, start=1):
        if item in relevant:
            running_hits += 1
            precision_sum += running_hits / rank
    return precision_sum / min(len(relevant), k)


def reciprocal_rank_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    for rank, item in enumerate(_top_k(recommended, k), start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    top = _top_k(recommended, k)
    dcg = 0.0
    for rank, item in enumerate(top, start=1):
        if item in relevant:
            dcg += 1.0 / log2(rank + 1)
    ideal_hits = min(len(relevant), k)
    ideal_dcg = sum(1.0 / log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / ideal_dcg if ideal_dcg else 0.0


def ranking_metrics(
    recommendations_by_user: dict[int, list[int]],
    relevant_by_user: dict[int, set[int]],
    k: int = 10,
) -> dict[str, float]:
    users = [user for user, relevant in relevant_by_user.items() if relevant]
    if not users:
        return {
            "users": 0,
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "map_at_k": 0.0,
            "mrr_at_k": 0.0,
            "ndcg_at_k": 0.0,
            "hit_rate": 0.0,
        }

    precisions = []
    recalls = []
    average_precisions = []
    reciprocal_ranks = []
    ndcgs = []
    hits = []
    for user in users:
        recommended = recommendations_by_user.get(user, [])
        relevant = relevant_by_user[user]
        precisions.append(precision_at_k(recommended, relevant, k))
        recalls.append(recall_at_k(recommended, relevant, k))
        average_precisions.append(average_precision_at_k(recommended, relevant, k))
        reciprocal_ranks.append(reciprocal_rank_at_k(recommended, relevant, k))
        ndcgs.append(ndcg_at_k(recommended, relevant, k))
        hits.append(float(any(item in relevant for item in _top_k(recommended, k))))

    return {
        "users": float(len(users)),
        "precision_at_k": float(np.mean(precisions)),
        "recall_at_k": float(np.mean(recalls)),
        "map_at_k": float(np.mean(average_precisions)),
        "mrr_at_k": float(np.mean(reciprocal_ranks)),
        "ndcg_at_k": float(np.mean(ndcgs)),
        "hit_rate": float(np.mean(hits)),
    }


def user_utility_distribution(
    recommendations_by_user: dict[int, list[int]],
    relevant_by_user: dict[int, set[int]],
    k: int = 10,
) -> dict[str, float]:
    """Report lower-tail ranking quality hidden by aggregate means."""

    users = [user for user, relevant in relevant_by_user.items() if relevant]
    if not users:
        return {
            "recall_at_k_p10": 0.0,
            "recall_at_k_median": 0.0,
            "ndcg_at_k_p10": 0.0,
            "zero_hit_rate": 0.0,
        }
    recalls = np.asarray(
        [recall_at_k(recommendations_by_user.get(user, []), relevant_by_user[user], k) for user in users]
    )
    ndcgs = np.asarray(
        [ndcg_at_k(recommendations_by_user.get(user, []), relevant_by_user[user], k) for user in users]
    )
    return {
        "recall_at_k_p10": float(np.quantile(recalls, 0.10)),
        "recall_at_k_median": float(np.median(recalls)),
        "ndcg_at_k_p10": float(np.quantile(ndcgs, 0.10)),
        "zero_hit_rate": float(np.mean(recalls == 0.0)),
    }


def ranking_metrics_by_activity(
    recommendations_by_user: dict[int, list[int]],
    relevant_by_user: dict[int, set[int]],
    interaction_counts: dict[int, int],
    k: int = 10,
) -> list[dict[str, float | str]]:
    """Break ranking quality out by observed user-history length."""

    users = [user for user, relevant in relevant_by_user.items() if relevant]
    if not users:
        return []
    missing = [user for user in users if user not in interaction_counts]
    if missing:
        raise ValueError(f"missing interaction counts for users: {missing[:5]}")
    counts = np.asarray([interaction_counts[user] for user in users], dtype=float)
    if np.any(counts < 0):
        raise ValueError("interaction counts must not be negative")
    ordered_users = sorted(users, key=lambda user: (interaction_counts[user], user))
    partitions = np.array_split(np.asarray(ordered_users, dtype=int), 3)
    cohorts = zip(
        ("short_history", "medium_history", "long_history"),
        ([int(user) for user in partition] for partition in partitions),
    )
    rows = []
    for cohort, cohort_users in cohorts:
        if not cohort_users:
            continue
        subset_relevant = {user: relevant_by_user[user] for user in cohort_users}
        metrics = ranking_metrics(recommendations_by_user, subset_relevant, k=k)
        cohort_counts = [interaction_counts[user] for user in cohort_users]
        rows.append(
            {
                "cohort": cohort,
                "min_interactions": float(min(cohort_counts)),
                "max_interactions": float(max(cohort_counts)),
                **metrics,
            }
        )
    return rows


def bootstrap_ranking_intervals(
    recommendations_by_user: dict[int, list[int]],
    relevant_by_user: dict[int, set[int]],
    k: int = 10,
    n_resamples: int = 500,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    users = [user for user, relevant in relevant_by_user.items() if relevant]
    if not users:
        return {
            "recall_at_k_ci_low": 0.0,
            "recall_at_k_ci_high": 0.0,
            "ndcg_at_k_ci_low": 0.0,
            "ndcg_at_k_ci_high": 0.0,
        }

    recall_values = np.asarray(
        [recall_at_k(recommendations_by_user.get(user, []), relevant_by_user[user], k) for user in users]
    )
    ndcg_values = np.asarray(
        [ndcg_at_k(recommendations_by_user.get(user, []), relevant_by_user[user], k) for user in users]
    )
    rng = np.random.default_rng(seed)
    sample_indices = rng.integers(0, len(users), size=(n_resamples, len(users)))
    recall_samples = recall_values[sample_indices].mean(axis=1)
    ndcg_samples = ndcg_values[sample_indices].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    return {
        "recall_at_k_ci_low": float(np.quantile(recall_samples, tail)),
        "recall_at_k_ci_high": float(np.quantile(recall_samples, 1.0 - tail)),
        "ndcg_at_k_ci_low": float(np.quantile(ndcg_samples, tail)),
        "ndcg_at_k_ci_high": float(np.quantile(ndcg_samples, 1.0 - tail)),
    }


def paired_ranking_bootstrap(
    baseline_recommendations: dict[int, list[int]],
    candidate_recommendations: dict[int, list[int]],
    relevant_by_user: dict[int, set[int]],
    k: int = 10,
    n_resamples: int = 500,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    users = [user for user, relevant in relevant_by_user.items() if relevant]
    if not users:
        return {
            "recall_delta": 0.0,
            "recall_delta_ci_low": 0.0,
            "recall_delta_ci_high": 0.0,
            "probability_recall_improves": 0.0,
            "ndcg_delta": 0.0,
            "ndcg_delta_ci_low": 0.0,
            "ndcg_delta_ci_high": 0.0,
            "probability_ndcg_improves": 0.0,
        }

    baseline_recall = np.asarray(
        [recall_at_k(baseline_recommendations.get(user, []), relevant_by_user[user], k) for user in users]
    )
    candidate_recall = np.asarray(
        [recall_at_k(candidate_recommendations.get(user, []), relevant_by_user[user], k) for user in users]
    )
    baseline_ndcg = np.asarray(
        [ndcg_at_k(baseline_recommendations.get(user, []), relevant_by_user[user], k) for user in users]
    )
    candidate_ndcg = np.asarray(
        [ndcg_at_k(candidate_recommendations.get(user, []), relevant_by_user[user], k) for user in users]
    )
    recall_delta = candidate_recall - baseline_recall
    ndcg_delta = candidate_ndcg - baseline_ndcg
    rng = np.random.default_rng(seed)
    sample_indices = rng.integers(0, len(users), size=(n_resamples, len(users)))
    recall_samples = recall_delta[sample_indices].mean(axis=1)
    ndcg_samples = ndcg_delta[sample_indices].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    return {
        "recall_delta": float(np.mean(recall_delta)),
        "recall_delta_ci_low": float(np.quantile(recall_samples, tail)),
        "recall_delta_ci_high": float(np.quantile(recall_samples, 1.0 - tail)),
        "probability_recall_improves": float(np.mean(recall_samples > 0.0)),
        "ndcg_delta": float(np.mean(ndcg_delta)),
        "ndcg_delta_ci_low": float(np.quantile(ndcg_samples, tail)),
        "ndcg_delta_ci_high": float(np.quantile(ndcg_samples, 1.0 - tail)),
        "probability_ndcg_improves": float(np.mean(ndcg_samples > 0.0)),
    }


def per_user_ranking_lift(
    baseline_recommendations: dict[int, list[int]],
    candidate_recommendations: dict[int, list[int]],
    relevant_by_user: dict[int, set[int]],
    k: int = 10,
    tie_tolerance: float = 1e-12,
) -> dict[str, float]:
    """Summarize how often a candidate improves ranking quality for each user."""

    if k < 1:
        raise ValueError("k must be positive")
    if tie_tolerance < 0.0:
        raise ValueError("tie_tolerance must not be negative")
    users = [user for user, relevant in relevant_by_user.items() if relevant]
    if not users:
        return {
            "users": 0.0,
            "mean_recall_lift": 0.0,
            "recall_win_rate": 0.0,
            "recall_tie_rate": 0.0,
            "mean_ndcg_lift": 0.0,
            "ndcg_win_rate": 0.0,
            "ndcg_tie_rate": 0.0,
        }

    recall_lifts = []
    ndcg_lifts = []
    for user in users:
        relevant = relevant_by_user[user]
        baseline = baseline_recommendations.get(user, [])
        candidate = candidate_recommendations.get(user, [])
        recall_lifts.append(
            recall_at_k(candidate, relevant, k) - recall_at_k(baseline, relevant, k)
        )
        ndcg_lifts.append(
            ndcg_at_k(candidate, relevant, k) - ndcg_at_k(baseline, relevant, k)
        )
    recall_values = np.asarray(recall_lifts)
    ndcg_values = np.asarray(ndcg_lifts)
    return {
        "users": float(len(users)),
        "mean_recall_lift": float(recall_values.mean()),
        "recall_win_rate": float(np.mean(recall_values > tie_tolerance)),
        "recall_tie_rate": float(np.mean(np.abs(recall_values) <= tie_tolerance)),
        "mean_ndcg_lift": float(ndcg_values.mean()),
        "ndcg_win_rate": float(np.mean(ndcg_values > tie_tolerance)),
        "ndcg_tie_rate": float(np.mean(np.abs(ndcg_values) <= tie_tolerance)),
    }


def catalog_coverage(recommendations_by_user: dict[int, list[int]], n_items: int) -> float:
    if n_items < 1:
        raise ValueError("n_items must be positive")
    recommended_items = {
        int(item)
        for recommendations in recommendations_by_user.values()
        for item in recommendations
    }
    return len(recommended_items) / n_items


def personalization(recommendations_by_user: dict[int, list[int]]) -> float:
    lists = [set(items) for items in recommendations_by_user.values() if items]
    if len(lists) < 2:
        return 0.0

    similarities = []
    for left, right in combinations(lists, 2):
        union = left | right
        if union:
            similarities.append(len(left & right) / len(union))
    if not similarities:
        return 0.0
    return float(1.0 - np.mean(similarities))


def recommendation_stability(
    reference: dict[int, list[int]],
    perturbed: dict[int, list[int]],
    k: int = 10,
) -> dict[str, float]:
    if k < 1:
        raise ValueError("k must be positive")
    users = sorted(set(reference) & set(perturbed))
    if not users:
        return {"users": 0.0, "mean_topk_retention": 0.0, "mean_jaccard": 0.0}

    retention = []
    jaccard = []
    for user in users:
        baseline = set(_top_k(reference[user], k))
        candidate = set(_top_k(perturbed[user], k))
        overlap = baseline & candidate
        retention.append(len(overlap) / len(baseline) if baseline else 0.0)
        union = baseline | candidate
        jaccard.append(len(overlap) / len(union) if union else 1.0)
    return {
        "users": float(len(users)),
        "mean_topk_retention": float(np.mean(retention)),
        "mean_jaccard": float(np.mean(jaccard)),
    }


def recommendation_exposure(
    recommendations_by_user: dict[int, list[int]],
    n_items: int,
    k: int = 10,
) -> np.ndarray:
    if n_items < 1:
        raise ValueError("n_items must be positive")
    exposure = np.zeros(n_items, dtype=float)
    for recommendations in recommendations_by_user.values():
        for item in _top_k(recommendations, k):
            if not 0 <= int(item) < n_items:
                raise ValueError("recommended item index is outside the catalog")
            exposure[int(item)] += 1.0
    return exposure


def exposure_gini(
    recommendations_by_user: dict[int, list[int]],
    n_items: int,
    k: int = 10,
) -> float:
    exposure = np.sort(recommendation_exposure(recommendations_by_user, n_items, k))
    total = float(exposure.sum())
    if total == 0.0:
        return 0.0
    ranks = np.arange(1, n_items + 1, dtype=float)
    return float(np.sum((2.0 * ranks - n_items - 1.0) * exposure) / (n_items * total))


def normalized_exposure_entropy(
    recommendations_by_user: dict[int, list[int]],
    n_items: int,
    k: int = 10,
) -> float:
    exposure = recommendation_exposure(recommendations_by_user, n_items, k)
    total = float(exposure.sum())
    if total == 0.0 or n_items == 1:
        return 0.0
    probabilities = exposure[exposure > 0] / total
    entropy = -float(np.sum(probabilities * np.log(probabilities)))
    return entropy / float(np.log(n_items))


def effective_catalog_size(
    recommendations_by_user: dict[int, list[int]],
    n_items: int,
    k: int = 10,
) -> float:
    """Return the inverse-Simpson number of meaningfully exposed items."""

    exposure = recommendation_exposure(recommendations_by_user, n_items, k)
    total = float(exposure.sum())
    if total == 0.0:
        return 0.0
    probabilities = exposure / total
    return float(1.0 / np.sum(probabilities**2))


def novelty_at_k(
    recommendations_by_user: dict[int, list[int]],
    item_popularity: dict[int, int],
    total_interactions: int,
    k: int = 10,
) -> float:
    if total_interactions < 1:
        raise ValueError("total_interactions must be positive")
    values = []
    for recommendations in recommendations_by_user.values():
        for item in _top_k(recommendations, k):
            probability = item_popularity.get(int(item), 0) / total_interactions
            values.append(-float(np.log2(max(probability, 1.0 / total_interactions))))
    return float(np.mean(values)) if values else 0.0


def recommendation_popularity_bias(
    recommendations_by_user: dict[int, list[int]],
    item_popularity: dict[int, int],
    k: int = 10,
) -> dict[str, float]:
    """Summarize how strongly recommendations favor frequently observed items."""

    if any(popularity < 0 for popularity in item_popularity.values()):
        raise ValueError("item popularity must not be negative")
    catalog_values = np.asarray(list(item_popularity.values()), dtype=float)
    recommended_values = np.asarray(
        [
            item_popularity.get(int(item), 0)
            for recommendations in recommendations_by_user.values()
            for item in _top_k(recommendations, k)
        ],
        dtype=float,
    )
    if recommended_values.size == 0:
        return {
            "mean_recommended_popularity": 0.0,
            "median_recommended_popularity": 0.0,
            "popularity_bias_ratio": 0.0,
            "zero_history_share": 0.0,
        }
    catalog_mean = float(catalog_values.mean()) if catalog_values.size else 0.0
    recommended_mean = float(recommended_values.mean())
    return {
        "mean_recommended_popularity": recommended_mean,
        "median_recommended_popularity": float(np.median(recommended_values)),
        "popularity_bias_ratio": recommended_mean / catalog_mean if catalog_mean else 0.0,
        "zero_history_share": float(np.mean(recommended_values == 0.0)),
    }


def long_tail_share_at_k(
    recommendations_by_user: dict[int, list[int]],
    item_popularity: dict[int, int],
    quantile: float = 0.50,
    k: int = 10,
) -> float:
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be between 0 and 1")
    if not item_popularity:
        return 0.0
    cutoff = float(np.quantile(list(item_popularity.values()), quantile))
    items = [
        int(item)
        for recommendations in recommendations_by_user.values()
        for item in _top_k(recommendations, k)
    ]
    if not items:
        return 0.0
    tail_items = [item for item in items if item_popularity.get(item, 0) <= cutoff]
    return len(tail_items) / len(items)


def recall_by_popularity_segment(
    recommendations_by_user: dict[int, list[int]],
    relevant_by_user: dict[int, set[int]],
    item_popularity: dict[int, int],
    quantile: float = 0.50,
    k: int = 10,
) -> dict[str, float]:
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be between 0 and 1")
    if not item_popularity:
        return {
            "head_recall_at_k": 0.0,
            "tail_recall_at_k": 0.0,
            "head_relevant_items": 0.0,
            "tail_relevant_items": 0.0,
        }

    cutoff = float(np.quantile(list(item_popularity.values()), quantile))
    head_hits = tail_hits = head_total = tail_total = 0
    for user, relevant in relevant_by_user.items():
        top = set(_top_k(recommendations_by_user.get(user, []), k))
        for item in relevant:
            if item_popularity.get(int(item), 0) <= cutoff:
                tail_total += 1
                tail_hits += int(item in top)
            else:
                head_total += 1
                head_hits += int(item in top)
    return {
        "head_recall_at_k": head_hits / head_total if head_total else 0.0,
        "tail_recall_at_k": tail_hits / tail_total if tail_total else 0.0,
        "head_relevant_items": float(head_total),
        "tail_relevant_items": float(tail_total),
    }

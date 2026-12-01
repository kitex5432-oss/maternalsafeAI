"""
models/ml_models.py
Machine Learning and Deep Learning Models for Maternal Complication Risk Prediction.
Implements:
1. Multinomial Logistic Regression (L2 Regularized Baseline)
2. Random Forest Classifier (Bagging + Feature Subsampling Ensemble)
3. Gradient Boosted Decision Trees (GBDT with shrinkage)
4. TabLLM In-Context Reasoning Classifier
"""

import math
import os
import random
import sys
from typing import List, Dict, Tuple, Any

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np


class DecisionNode:
    """Node in a decision tree for classification."""
    def __init__(
        self,
        feature_idx: int = None,
        threshold: float = None,
        left: "DecisionNode" = None,
        right: "DecisionNode" = None,
        value: np.ndarray = None
    ):
        self.feature_idx = feature_idx
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value  # Class probabilities array if leaf node


class SimpleDecisionTree:
    """Single classification decision tree using Gini impurity."""
    def __init__(self, max_depth: int = 5, min_samples_split: int = 4, max_features: int = None, seed: int = 42):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self.root = None
        self.n_classes = None

    def _gini(self, y: np.ndarray) -> float:
        m = len(y)
        if m == 0:
            return 0.0
        counts = np.bincount(y, minlength=self.n_classes)
        probs = counts / m
        return 1.0 - np.sum(probs ** 2)

    def _best_split(self, X: np.ndarray, y: np.ndarray) -> Tuple[int, float, float]:
        m, n = X.shape
        if m < self.min_samples_split:
            return None, None, 0.0

        current_gini = self._gini(y)
        best_gain = 0.0
        best_idx, best_thr = None, None

        feat_indices = np.arange(n)
        if self.max_features is not None and self.max_features < n:
            feat_indices = self.rng.choice(n, size=self.max_features, replace=False)

        for idx in feat_indices:
            values = np.unique(X[:, idx])
            if len(values) <= 1:
                continue
            # Sample thresholds to speed up search
            if len(values) > 10:
                percentiles = np.linspace(10, 90, 9)
                thresholds = np.percentile(values, percentiles)
            else:
                thresholds = (values[:-1] + values[1:]) / 2.0

            for thr in thresholds:
                left_mask = X[:, idx] <= thr
                right_mask = ~left_mask

                if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                    continue

                w_left = np.sum(left_mask) / m
                w_right = 1.0 - w_left
                gain = current_gini - (w_left * self._gini(y[left_mask]) + w_right * self._gini(y[right_mask]))

                if gain > best_gain:
                    best_gain = gain
                    best_idx = idx
                    best_thr = thr

        return best_idx, best_thr, best_gain

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int = 0) -> DecisionNode:
        m = len(y)
        counts = np.bincount(y, minlength=self.n_classes)
        probs = counts / (m if m > 0 else 1.0)

        if depth >= self.max_depth or len(np.unique(y)) <= 1 or m < self.min_samples_split:
            return DecisionNode(value=probs)

        feat_idx, thr, gain = self._best_split(X, y)
        if feat_idx is None or gain <= 1e-5:
            return DecisionNode(value=probs)

        left_mask = X[:, feat_idx] <= thr
        right_mask = ~left_mask

        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self._build_tree(X[right_mask], y[right_mask], depth + 1)
        return DecisionNode(feature_idx=feat_idx, threshold=thr, left=left_child, right=right_child, value=probs)

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.n_classes = len(np.unique(y))
        self.root = self._build_tree(X, y, depth=0)
        return self

    def _predict_row(self, node: DecisionNode, x: np.ndarray) -> np.ndarray:
        if node.feature_idx is None or node.left is None or node.right is None:
            return node.value
        if x[node.feature_idx] <= node.threshold:
            return self._predict_row(node.left, x)
        else:
            return self._predict_row(node.right, x)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._predict_row(self.root, row) for row in X])


class RandomForestRiskClassifier:
    """
    Random Forest ensemble for maternal risk classification.
    Uses bagging and random feature selection across diverse decision trees.
    """
    def __init__(self, n_estimators: int = 35, max_depth: int = 6, max_features: int = 4, seed: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.seed = seed
        self.trees: List[SimpleDecisionTree] = []
        self.n_classes = 3

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.trees = []
        rng = np.random.RandomState(self.seed)
        m = len(X)
        self.n_classes = int(np.max(y)) + 1

        for i in range(self.n_estimators):
            # Bootstrap sample
            boot_idx = rng.choice(m, size=m, replace=True)
            X_boot, y_boot = X[boot_idx], y[boot_idx]

            tree = SimpleDecisionTree(
                max_depth=self.max_depth,
                min_samples_split=4,
                max_features=self.max_features,
                seed=self.seed + i * 17
            )
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        tree_probs = [tree.predict_proba(X) for tree in self.trees]
        return np.mean(tree_probs, axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)


class MultinomialLogisticRegression:
    """
    Multinomial Logistic Regression baseline with L2 regularization.
    Trained via mini-batch gradient descent with Softmax cross-entropy.
    """
    def __init__(self, lr: float = 0.05, l2_reg: float = 1e-4, epochs: int = 150, batch_size: int = 32, seed: int = 42):
        self.lr = lr
        self.l2_reg = l2_reg
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.W = None
        self.b = None

    def _softmax(self, z: np.ndarray) -> np.ndarray:
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def fit(self, X: np.ndarray, y: np.ndarray):
        rng = np.random.RandomState(self.seed)
        m, n = X.shape
        n_classes = int(np.max(y)) + 1

        self.W = rng.normal(0, 0.01, size=(n, n_classes))
        self.b = np.zeros((1, n_classes))

        # One-hot encode targets
        Y_onehot = np.zeros((m, n_classes))
        Y_onehot[np.arange(m), y] = 1.0

        for epoch in range(self.epochs):
            indices = np.arange(m)
            rng.shuffle(indices)

            for start in range(0, m, self.batch_size):
                end = min(start + self.batch_size, m)
                batch_idx = indices[start:end]
                X_b, Y_b = X[batch_idx], Y_onehot[batch_idx]

                logits = np.dot(X_b, self.W) + self.b
                probs = self._softmax(logits)

                grad_W = (np.dot(X_b.T, (probs - Y_b)) / len(batch_idx)) + self.l2_reg * self.W
                grad_b = np.mean(probs - Y_b, axis=0, keepdims=True)

                self.W -= self.lr * grad_W
                self.b -= self.lr * grad_b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = np.dot(X, self.W) + self.b
        return self._softmax(logits)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)


class GradientBoostedTreesClassifier:
    """
    Gradient Boosted Decision Trees for multi-class maternal risk.
    Uses one-vs-rest boosting with shrinkage learning rate.
    """
    def __init__(self, n_estimators: int = 25, lr: float = 0.1, max_depth: int = 4, seed: int = 42):
        self.n_estimators = n_estimators
        self.lr = lr
        self.max_depth = max_depth
        self.seed = seed
        self.models_per_class: List[List[SimpleDecisionTree]] = []
        self.init_logits = None
        self.n_classes = 3

    def _softmax(self, z: np.ndarray) -> np.ndarray:
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def fit(self, X: np.ndarray, y: np.ndarray):
        m, n = X.shape
        self.n_classes = int(np.max(y)) + 1
        self.models_per_class = [[] for _ in range(self.n_classes)]

        # Initialize raw logits
        counts = np.bincount(y, minlength=self.n_classes)
        prior_probs = (counts + 1e-5) / np.sum(counts + 1e-5)
        self.init_logits = np.log(prior_probs).reshape(1, -1)
        raw_predictions = np.tile(self.init_logits, (m, 1))

        # One-hot encoded labels
        Y_onehot = np.zeros((m, self.n_classes))
        Y_onehot[np.arange(m), y] = 1.0

        for round_num in range(self.n_estimators):
            probs = self._softmax(raw_predictions)
            residuals = Y_onehot - probs  # Negative gradient

            for c in range(self.n_classes):
                # Pseudo-binary labels for tree fitting
                binary_target = (residuals[:, c] > 0).astype(int)
                tree = SimpleDecisionTree(
                    max_depth=self.max_depth,
                    min_samples_split=6,
                    max_features=max(2, int(n * 0.7)),
                    seed=self.seed + round_num * 13 + c
                )
                tree.fit(X, binary_target)
                self.models_per_class[c].append(tree)

                # Update predictions
                tree_preds = tree.predict_proba(X)[:, 1] - 0.5
                raw_predictions[:, c] += self.lr * tree_preds

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        m = len(X)
        raw_predictions = np.tile(self.init_logits, (m, 1))

        for c in range(self.n_classes):
            for tree in self.models_per_class[c]:
                tree_preds = tree.predict_proba(X)[:, 1] - 0.5
                raw_predictions[:, c] += self.lr * tree_preds

        return self._softmax(raw_predictions)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)


class TabLLMClassifier:
    """
    LLM-based Tabular Predictor mimicking TabLLM zero/few-shot in-context learning.
    Combines rule-based clinical ontology with TabLLM serialization.
    """
    def __init__(self, llm_engine):
        self.engine = llm_engine

    def predict_single(self, patient_dict: Dict[str, Any]) -> Tuple[int, List[float]]:
        inf = self.engine.run_in_context_inference(patient_dict)
        score = inf["confidence_score"]
        pred_label = inf["predicted_risk_level"]

        if pred_label == "High":
            probs = [max(0.02, 0.1 - score * 0.1), max(0.05, 0.3 - score * 0.2), min(0.95, score)]
        elif pred_label == "Moderate":
            probs = [0.20, 0.60, 0.20]
        else:
            probs = [min(0.90, 1.0 - score), max(0.05, score * 0.6), 0.05]

        total = sum(probs)
        norm_probs = [p / total for p in probs]
        pred_class = int(np.argmax(norm_probs))
        return pred_class, norm_probs

    def evaluate_cohort(self, cohort: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
        preds = []
        prob_list = []
        for p in cohort:
            c, probs = self.predict_single(p)
            preds.append(c)
            prob_list.append(probs)
        return np.array(preds), np.array(prob_list)


if __name__ == "__main__":
    from models.dataset import load_cohort_from_file
    from models.custom_dl_model import normalize_tabular_features

    cohort = load_cohort_from_file("data/maternal_risk_cohort.json")
    X = np.array([normalize_tabular_features(p["vitals_and_demographics"]) for p in cohort])
    y = np.array([p["risk_level"] for p in cohort])

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Test Random Forest
    rf = RandomForestRiskClassifier(n_estimators=20, max_depth=5)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    rf_acc = np.mean(rf_preds == y_test)
    print(f"Random Forest Test Accuracy: {rf_acc:.4f}")

    # Test Gradient Boosted Trees
    gbdt = GradientBoostedTreesClassifier(n_estimators=15, lr=0.1)
    gbdt.fit(X_train, y_train)
    gbdt_preds = gbdt.predict(X_test)
    gbdt_acc = np.mean(gbdt_preds == y_test)
    print(f"Gradient Boosted Trees Test Accuracy: {gbdt_acc:.4f}")

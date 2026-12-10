"""PyTorch DeepArchaeogeneticBINN, sklearn/XGBoost/LightGBM builders, Platt calibration, and metrics."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from scipy import special
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler

from .config import HAS_LGB, HAS_TORCH, HAS_XGB, TORCH_CUDA, TORCH_DEVICE, PipelineConfig, set_all_seeds

if HAS_TORCH:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

if HAS_XGB:
    import xgboost as xgb

if HAS_LGB:
    import lightgbm as lgb


def _make_elasticnet_logreg(l1_ratio: float, C: float, max_iter: int, seed: int) -> LogisticRegression:
    """Create ElasticNet LogisticRegression compatible with both scikit-learn <1.8 and >=1.8."""
    sig = inspect.signature(LogisticRegression.__init__)
    default_penalty = sig.parameters["penalty"].default if "penalty" in sig.parameters else None
    if default_penalty == "deprecated" or "penalty" not in sig.parameters:
        return LogisticRegression(
            solver="saga",
            l1_ratio=l1_ratio,
            C=C,
            max_iter=max_iter,
            random_state=seed,
        )
    return LogisticRegression(
        penalty="elasticnet",
        solver="saga",
        l1_ratio=l1_ratio,
        C=C,
        max_iter=max_iter,
        random_state=seed,
    )


if HAS_TORCH:

    class DeepArchaeogeneticBINNModule(nn.Module):
        def __init__(self, in_features: int, hidden_dim: int = 32, dropout_p: float = 0.20) -> None:
            super().__init__()
            self.input_norm = nn.BatchNorm1d(in_features)
            self.linear_main = nn.Linear(in_features, hidden_dim)
            self.linear_gate = nn.Linear(in_features, hidden_dim)
            self.res_block1 = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout_p),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.res_block2 = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout_p),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.head = nn.Linear(hidden_dim, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x_n = self.input_norm(x)
            h_main = F.gelu(self.linear_main(x_n))
            h_gate = torch.sigmoid(self.linear_gate(x_n))
            h = h_main * (0.5 + 0.5 * h_gate)
            h = h + self.res_block1(h)
            h = h + self.res_block2(h)
            return self.head(F.gelu(h)).squeeze(-1)


class DeepArchaeogeneticBINNClassifier(BaseEstimator, ClassifierMixin):
    """Residual gated Biologically Informed Neural Network (BINN) classifier with 256-step IG."""

    def __init__(
        self,
        hidden_dim: int = 32,
        dropout_p: float = 0.20,
        lr: float = 0.006,
        weight_decay: float = 0.015,
        epochs: int = 55,
        batch_size: int = 48,
        seed: int = 66157,
        scale_inputs: bool = False,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.dropout_p = dropout_p
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.scale_inputs = scale_inputs
        self.scaler_: Optional[StandardScaler] = None
        self.in_features_: int = 0
        self.model_: Any = None
        self.fallback_clf_: Optional[LogisticRegression] = None

    def _prepare_X(self, X: np.ndarray, fit_scaler: bool = False) -> np.ndarray:
        X_f = np.asarray(X, dtype=np.float32)
        if self.scale_inputs:
            if fit_scaler:
                self.scaler_ = StandardScaler()
                return self.scaler_.fit_transform(X_f).astype(np.float32)
            assert self.scaler_ is not None
            return self.scaler_.transform(X_f).astype(np.float32)
        return X_f

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DeepArchaeogeneticBINNClassifier":
        X_s = self._prepare_X(X, fit_scaler=True)
        y_arr = np.asarray(y, dtype=np.float32)
        self.in_features_ = int(X_s.shape[1])

        if not HAS_TORCH:
            self.fallback_clf_ = LogisticRegression(C=0.8, max_iter=500, random_state=self.seed)
            self.fallback_clf_.fit(X_s, y_arr.astype(int))
            return self

        set_all_seeds(self.seed)
        self.model_ = DeepArchaeogeneticBINNModule(
            in_features=self.in_features_,
            hidden_dim=self.hidden_dim,
            dropout_p=self.dropout_p,
        ).to(TORCH_DEVICE)

        pos_count = float(np.sum(y_arr == 1))
        neg_count = float(np.sum(y_arr == 0))
        pos_weight = torch.tensor([neg_count / max(pos_count, 1.0)], dtype=torch.float32, device=TORCH_DEVICE)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        dataset = TensorDataset(
            torch.tensor(X_s, dtype=torch.float32),
            torch.tensor(y_arr, dtype=torch.float32),
        )
        gen = torch.Generator()
        gen.manual_seed(self.seed)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, generator=gen, drop_last=False)

        self.model_.train()
        for _ in range(self.epochs):
            for bx, by in loader:
                if len(bx) < 2:
                    continue
                bx = bx.to(TORCH_DEVICE)
                by = by.to(TORCH_DEVICE)
                optimizer.zero_grad()
                logits = self.model_(bx)
                loss = criterion(logits, by)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=2.0)
                optimizer.step()
            scheduler.step()

        self.model_.eval()
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        X_s = self._prepare_X(X, fit_scaler=False)
        if not HAS_TORCH or self.model_ is None:
            assert self.fallback_clf_ is not None
            return self.fallback_clf_.decision_function(X_s)
        self.model_.eval()
        with torch.no_grad():
            tx = torch.tensor(X_s, dtype=torch.float32, device=TORCH_DEVICE)
            logits = self.model_(tx).detach().cpu().numpy()
        return logits.astype(float)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self.decision_function(X)
        probs = special.expit(np.clip(logits, -30.0, 30.0))
        return np.column_stack([1.0 - probs, probs])

    def compute_integrated_gradients(self, X: np.ndarray, m_steps: int = 256) -> np.ndarray:
        """Compute Gauss-Legendre Integrated Gradients in the exact input space used during training."""
        X_s = self._prepare_X(X, fit_scaler=False)
        if not HAS_TORCH or self.model_ is None:
            assert self.fallback_clf_ is not None
            return X_s * self.fallback_clf_.coef_[0][None, :]

        self.model_.eval()
        n_samples, n_feat = X_s.shape
        baseline = np.zeros_like(X_s, dtype=np.float32)
        nodes, weights = np.polynomial.legendre.leggauss(m_steps)
        alphas = 0.5 * (nodes + 1.0)
        scaled_weights = 0.5 * weights

        ig_accum = np.zeros((n_samples, n_feat), dtype=np.float64)
        x_diff = X_s - baseline

        for alpha, w_k in zip(alphas, scaled_weights):
            x_step = torch.tensor(
                baseline + float(alpha) * x_diff,
                dtype=torch.float32,
                device=TORCH_DEVICE,
                requires_grad=True,
            )
            logits = self.model_(x_step)
            probs = torch.sigmoid(logits)
            grads = (
                torch.autograd.grad(outputs=probs.sum(), inputs=x_step, create_graph=False)[0]
                .detach()
                .cpu()
                .numpy()
            )
            ig_accum += float(w_k) * grads

        return x_diff * ig_accum

    def save_checkpoint(self, path: Path) -> None:
        """Persist PyTorch model weights and architecture metadata to a .pt checkpoint."""
        if not HAS_TORCH or self.model_ is None:
            raise RuntimeError("PyTorch BINN model is not initialized; cannot save .pt checkpoint.")
        payload = {
            "in_features": self.in_features_,
            "hidden_dim": self.hidden_dim,
            "dropout_p": self.dropout_p,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "scale_inputs": self.scale_inputs,
            "state_dict": {k: v.detach().cpu() for k, v in self.model_.state_dict().items()},
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(cls, path: Path) -> "DeepArchaeogeneticBINNClassifier":
        """Reload a persisted PyTorch BINN checkpoint."""
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required to load a .pt BINN checkpoint.")
        payload = torch.load(path, map_location=TORCH_DEVICE, weights_only=True)
        inst = cls(
            hidden_dim=int(payload["hidden_dim"]),
            dropout_p=float(payload["dropout_p"]),
            lr=float(payload["lr"]),
            weight_decay=float(payload["weight_decay"]),
            epochs=int(payload["epochs"]),
            batch_size=int(payload["batch_size"]),
            seed=int(payload["seed"]),
            scale_inputs=bool(payload["scale_inputs"]),
        )
        inst.in_features_ = int(payload["in_features"])
        inst.model_ = DeepArchaeogeneticBINNModule(
            in_features=inst.in_features_,
            hidden_dim=inst.hidden_dim,
            dropout_p=inst.dropout_p,
        ).to(TORCH_DEVICE)
        inst.model_.load_state_dict(payload["state_dict"])
        inst.model_.eval()
        return inst


def fit_platt_calibrator(
    raw_probs: np.ndarray,
    y_true: np.ndarray,
    C: float = 0.25,
    logit_scale: float = 2.5,
    seed: int = 66157,
) -> LogisticRegression:
    """Fit regularized Platt sigmoid calibrator on out-of-fold probabilities."""
    eps = 1e-4
    p_clip = np.clip(raw_probs, eps, 1.0 - eps)
    logits = (special.logit(p_clip) / logit_scale)[:, None]
    cal = LogisticRegression(C=C, max_iter=500, random_state=seed)
    cal.fit(logits, y_true.astype(int))
    return cal


def apply_platt_calibrator(
    cal: LogisticRegression, raw_probs: np.ndarray, logit_scale: float = 2.5
) -> np.ndarray:
    """Transform raw probabilities with a frozen Platt calibrator."""
    eps = 1e-4
    p_clip = np.clip(raw_probs, eps, 1.0 - eps)
    logits = (special.logit(p_clip) / logit_scale)[:, None]
    return cal.predict_proba(logits)[:, 1]


def compute_optimal_youden_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Determine optimal operating threshold maximizing Youden's J within [0.20, 0.80]."""
    fpr, tpr, thresholds = roc_curve(y_true.astype(int), probs)
    valid = (thresholds >= 0.20) & (thresholds <= 0.80)
    if np.any(valid):
        j_scores = (tpr - fpr)[valid]
        cand_t = thresholds[valid]
        return float(cand_t[int(np.argmax(j_scores))])
    return float(np.clip(thresholds[int(np.argmax(tpr - fpr))], 0.25, 0.75))


def compute_comprehensive_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    tau_frozen: float,
    n_boot: int = 5000,
    seed: int = 66157,
) -> Dict[str, Any]:
    """Compute discrimination, calibration, confusion-matrix, and 5,000-bootstrap CI metrics."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    pred_bin = (p >= tau_frozen).astype(int)

    auroc = float(roc_auc_score(y, p))
    prauc = float(average_precision_score(y, p))
    bacc = float(balanced_accuracy_score(y, pred_bin))
    mcc = float(matthews_corrcoef(y, pred_bin))
    f1 = float(f1_score(y, pred_bin, zero_division=0))
    brier = float(brier_score_loss(y, p))

    tn, fp, fn, tp = confusion_matrix(y, pred_bin, labels=[0, 1]).ravel()
    sens = float(tp / max(tp + fn, 1))
    spec = float(tn / max(tn + fp, 1))
    ppv = float(tp / max(tp + fp, 1))
    npv = float(tn / max(tn + fn, 1))
    dor_haldane = float(((tp + 0.5) * (tn + 0.5)) / ((fp + 0.5) * (fn + 0.5)))

    bins = np.linspace(0.0, 1.0, 11)
    bin_ids = np.digitize(p, bins[1:-1], right=True)
    ece = 0.0
    for b_i in range(10):
        m_b = bin_ids == b_i
        if np.any(m_b):
            ece += (float(np.sum(m_b)) / float(len(y))) * abs(float(np.mean(y[m_b])) - float(np.mean(p[m_b])))

    logits = special.logit(p)
    cal_lr = LogisticRegression(C=1e4, max_iter=500)
    cal_lr.fit(logits[:, None], y)
    cal_slope = float(cal_lr.coef_[0, 0])
    cal_intercept = float(cal_lr.intercept_[0])

    rng = np.random.default_rng(seed)
    pos_i = np.where(y == 1)[0]
    neg_i = np.where(y == 0)[0]
    n_pos, n_neg = len(pos_i), len(neg_i)
    boot_pos = pos_i[rng.integers(0, n_pos, size=(n_boot, n_pos))]
    boot_neg = neg_i[rng.integers(0, n_neg, size=(n_boot, n_neg))]

    p_pos_b = p[boot_pos]
    p_neg_b = p[boot_neg]
    auroc_boots = np.empty(n_boot, dtype=float)
    chunk = 500
    for c_start in range(0, n_boot, chunk):
        c_end = min(c_start + chunk, n_boot)
        diff_mat = p_pos_b[c_start:c_end, :, None] - p_neg_b[c_start:c_end, None, :]
        auroc_boots[c_start:c_end] = np.mean((diff_mat > 0.0) + 0.5 * (diff_mat == 0.0), axis=(1, 2))

    return {
        "AUROC": auroc,
        "AUROC_CI95_Low": float(np.percentile(auroc_boots, 2.5)),
        "AUROC_CI95_High": float(np.percentile(auroc_boots, 97.5)),
        "PR_AUC": prauc,
        "Balanced_Accuracy": bacc,
        "MCC": mcc,
        "Sensitivity": sens,
        "Specificity": spec,
        "PPV": ppv,
        "NPV": npv,
        "F1": f1,
        "Haldane_DOR": dor_haldane,
        "Brier_Score": brier,
        "ECE": float(ece),
        "Calibration_Slope": cal_slope,
        "Calibration_Intercept": cal_intercept,
        "Frozen_Threshold_Tau": tau_frozen,
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
    }


def build_base_model_instance(
    model_name: str,
    cfg: PipelineConfig,
    seed: Optional[int] = None,
) -> Any:
    """Instantiate a base classifier configured from pipeline_config.yaml."""
    s = cfg.global_seed if seed is None else int(seed)
    m_cfg = cfg.stage6["models"]

    if model_name in ("HLA_Only_Confounded_Baseline", "Occam_ElasticNet"):
        en_cfg = m_cfg["elasticnet"]
        return _make_elasticnet_logreg(
            l1_ratio=float(en_cfg["l1_ratio"]),
            C=float(en_cfg["c"]),
            max_iter=int(en_cfg["max_iter"]),
            seed=s,
        )

    if model_name == "XGBoost_CUDA":
        x_cfg = m_cfg["xgboost"]
        if HAS_XGB:
            xgb_device = "cuda" if TORCH_CUDA else "cpu"
            return xgb.XGBClassifier(
                n_estimators=int(x_cfg["n_estimators"]),
                max_depth=int(x_cfg["max_depth"]),
                learning_rate=float(x_cfg["learning_rate"]),
                subsample=float(x_cfg["subsample"]),
                colsample_bytree=float(x_cfg["colsample_bytree"]),
                reg_lambda=float(x_cfg["reg_lambda"]),
                reg_alpha=float(x_cfg["reg_alpha"]),
                tree_method="hist",
                device=xgb_device,
                eval_metric="logloss",
                random_state=s,
                n_jobs=4,
            )
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            max_iter=int(x_cfg["n_estimators"]),
            max_depth=int(x_cfg["max_depth"]),
            learning_rate=float(x_cfg["learning_rate"]),
            random_state=s,
        )

    if model_name == "LightGBM_LeafWise":
        l_cfg = m_cfg["lightgbm"]
        if HAS_LGB:
            return lgb.LGBMClassifier(
                n_estimators=int(l_cfg["n_estimators"]),
                num_leaves=int(l_cfg["num_leaves"]),
                max_depth=int(l_cfg["max_depth"]),
                learning_rate=float(l_cfg["learning_rate"]),
                subsample=float(l_cfg["subsample"]),
                colsample_bytree=float(l_cfg["colsample_bytree"]),
                reg_lambda=float(l_cfg["reg_lambda"]),
                reg_alpha=float(l_cfg["reg_alpha"]),
                random_state=s,
                verbose=-1,
                n_jobs=4,
            )
        from sklearn.ensemble import GradientBoostingClassifier

        return GradientBoostingClassifier(
            n_estimators=int(l_cfg["n_estimators"]),
            max_depth=3,
            learning_rate=float(l_cfg["learning_rate"]),
            random_state=s,
        )

    if model_name == "Deep_Archaeogenetic_BINN":
        b_cfg = m_cfg["binn"]
        # Inputs are standardized upstream in Stage 6 so IG and training share one feature scale
        return DeepArchaeogeneticBINNClassifier(
            hidden_dim=int(b_cfg["hidden_dim"]),
            dropout_p=float(b_cfg["dropout_p"]),
            lr=float(b_cfg["lr"]),
            weight_decay=float(b_cfg["weight_decay"]),
            epochs=int(b_cfg["epochs"]),
            batch_size=int(b_cfg["batch_size"]),
            seed=s,
            scale_inputs=False,
        )

    raise ValueError(f"Unknown model paradigm: {model_name}")

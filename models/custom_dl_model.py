"""
models/custom_dl_model.py
PyTorch Custom Deep Learning Model: Multi-Modal Maternal Risk Network (M3RN).
Specifically designed for the course bonus credit ("develop your own custom DL model").

Architecture:
1. TabularEncoder: Residual MLP with LayerNorm, GELU, and Dropout for continuous/discrete vitals.
2. ClinicalTextEncoder: Semantic projection network for unstructured clinical note embeddings.
3. CrossModalAttentionFusion: Gated cross-attention allowing clinical notes to attend to vitals.
4. MultiTask Heads:
   - Primary: 3-Class Maternal Risk Level (Low, Moderate, High).
   - Auxiliary: Multi-label specific complications (Preeclampsia, Placenta Accreta, Cardiac, Diabetes).
5. Explainable AI (XAI): Saliency-based feature attribution for clinical transparency.
"""

import math
import os
import sys
from typing import Dict, List, Tuple, Any

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Feature configuration for tabular data
NUMERICAL_FEATURES = [
    "age", "systolic_bp", "diastolic_bp", "blood_glucose", "body_temp",
    "heart_rate", "bmi", "gestational_age_weeks", "prior_cesareans", "gravidity", "parity"
]

FEATURE_MEANS = {
    "age": 29.5, "systolic_bp": 128.0, "diastolic_bp": 82.0, "blood_glucose": 6.8,
    "body_temp": 98.3, "heart_rate": 86.0, "bmi": 27.5, "gestational_age_weeks": 29.0,
    "prior_cesareans": 0.6, "gravidity": 2.2, "parity": 1.1
}

FEATURE_STDS = {
    "age": 6.5, "systolic_bp": 22.0, "diastolic_bp": 14.0, "blood_glucose": 2.8,
    "body_temp": 0.8, "heart_rate": 16.0, "bmi": 5.8, "gestational_age_weeks": 8.5,
    "prior_cesareans": 0.9, "gravidity": 1.2, "parity": 0.9
}


def normalize_tabular_features(vitals_dict: Dict[str, Any]) -> List[float]:
    """Z-score normalization of patient physiological features."""
    norm_vals = []
    for feat in NUMERICAL_FEATURES:
        val = float(vitals_dict.get(feat, FEATURE_MEANS[feat]))
        mean = FEATURE_MEANS[feat]
        std = FEATURE_STDS[feat]
        norm_vals.append((val - mean) / (std + 1e-6))
    return norm_vals


def extract_text_feature_vector(clinical_note: str) -> List[float]:
    """
    Extracts a dense 16-dimensional clinical semantic feature vector
    from the unstructured clinical narrative.
    """
    note_lower = clinical_note.lower()
    
    # 16 domain-specific clinical obstetric indicators
    indicators = [
        # Hypertensive / HELLP signals
        ("headache" in note_lower or "scotoma" in note_lower or "blurred vision" in note_lower),
        ("epigastric" in note_lower or "right upper quadrant" in note_lower),
        ("clonus" in note_lower or "hyperreflexia" in note_lower),
        ("proteinuria" in note_lower or "magnesium sulfate" in note_lower or "hydralazine" in note_lower),
        ("platelets" in note_lower and ("low" in note_lower or "88,000" in note_lower or "48,000" in note_lower or "92,000" in note_lower)),
        # Placental pathology signals
        ("placenta previa" in note_lower or "previa" in note_lower),
        ("placenta accreta" in note_lower or "increta" in note_lower or "percreta" in note_lower or "morbidly adherent" in note_lower),
        ("painless" in note_lower and "bleeding" in note_lower),
        ("massive transfusion" in note_lower or "hysterectomy" in note_lower or "abruption" in note_lower),
        ("scar defect" in note_lower or "isthmocele" in note_lower),
        # Cardiac signals
        ("cardiomyopathy" in note_lower or "lvef" in note_lower or "ejection fraction" in note_lower),
        ("orthopnea" in note_lower or "rales" in note_lower or "crackles" in note_lower or "s3 gallop" in note_lower),
        ("elevated bnp" in note_lower or "bnp" in note_lower or "pulmonary edema" in note_lower),
        # Metabolic / Gestational diabetes signals
        ("gestational diabetes" in note_lower or "type 1 diabetes" in note_lower or "type 2 diabetes" in note_lower),
        ("insulin" in note_lower or "hyperglycemia" in note_lower),
        ("macrosomia" in note_lower or "polyhydramnios" in note_lower or "shoulder dystocia" in note_lower)
    ]
    return [1.0 if ind else 0.0 for ind in indicators]


class ResidualBlock(nn.Module):
    """Residual Feed-Forward block with Layer Normalization and GELU activation."""
    def __init__(self, dim: int, dropout_rate: float = 0.15):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.gelu(self.ln1(self.fc1(x)))
        out = self.dropout(out)
        out = self.ln2(self.fc2(out))
        out = self.dropout(out)
        return F.gelu(out + residual)


class CrossModalAttentionFusion(nn.Module):
    """
    Cross-modal attention module where clinical text representations query
    and dynamically re-weight physiological tabular features.
    """
    def __init__(self, tab_dim: int, text_dim: int, hidden_dim: int):
        super().__init__()
        self.query_proj = nn.Linear(text_dim, hidden_dim)
        self.key_proj = nn.Linear(tab_dim, hidden_dim)
        self.value_proj = nn.Linear(tab_dim, hidden_dim)
        self.gate_fc = nn.Linear(hidden_dim * 2, hidden_dim)
        self.scale = math.sqrt(hidden_dim)

    def forward(self, tab_emb: torch.Tensor, text_emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        Q = self.query_proj(text_emb)  # [B, hidden_dim]
        K = self.key_proj(tab_emb)    # [B, hidden_dim]
        V = self.value_proj(tab_emb)  # [B, hidden_dim]

        # Scaled dot-product attention score
        attn_weight = torch.sigmoid((Q * K).sum(dim=-1, keepdim=True) / self.scale)  # [B, 1]
        attended_vitals = attn_weight * V

        # Gated fusion combination
        combined = torch.cat([attended_vitals, text_emb], dim=-1)
        gate = torch.sigmoid(self.gate_fc(combined))
        fused = gate * attended_vitals + (1.0 - gate) * text_emb
        return fused, attn_weight


class MultiModalMaternalRiskNetwork(nn.Module):
    """
    Custom Deep Learning Model (M3RN)
    Integrates multi-modal patient data for maternal complication risk prediction.
    """
    def __init__(self, tab_in_dim: int = 11, text_in_dim: int = 16, hidden_dim: int = 64):
        super().__init__()
        self.tab_in_dim = tab_in_dim
        self.text_in_dim = text_in_dim
        self.hidden_dim = hidden_dim

        # Tabular representation sub-network 3.2.1
        self.tab_encoder = nn.Sequential(
            nn.Linear(tab_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            ResidualBlock(hidden_dim),
            ResidualBlock(hidden_dim)
        )

        # Unstructured clinical text representation sub-network
        self.text_encoder = nn.Sequential(
            nn.Linear(text_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            ResidualBlock(hidden_dim)
        )

        # Cross-Modal Fusion
        self.fusion = CrossModalAttentionFusion(hidden_dim, hidden_dim, hidden_dim)

        # Primary Multi-Class Head: Low (0), Moderate (1), High (2)
        self.risk_classifier = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(32, 3)
        )

        # Secondary Multi-Label Auxiliary Head: 4 complications
        # [Preeclampsia/HELLP, Placental Pathology, Cardiac Strain, Gestational Diabetes]
        self.aux_classifier = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, 4)
        )

    def forward(self, tab_features: torch.Tensor, text_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tab_emb = self.tab_encoder(tab_features)
        text_emb = self.text_encoder(text_features)
        fused, attn_weights = self.fusion(tab_emb, text_emb)

        risk_logits = self.risk_classifier(fused)
        aux_logits = self.aux_classifier(fused)
        return risk_logits, aux_logits, attn_weights

    def explain_prediction(self, tab_features: torch.Tensor, text_features: torch.Tensor, target_class: int = None) -> Dict[str, Any]:
        """
        Explainable AI (XAI) feature attribution using Saliency / Gradient * Input.
        Allows clinicians to inspect which physiological biomarkers drove the prediction.
        """
        self.eval()
        tab_tensor = tab_features.clone().detach().requires_grad_(True)
        text_tensor = text_features.clone().detach().requires_grad_(True)

        risk_logits, aux_logits, _ = self.forward(tab_tensor, text_tensor)
        probabilities = F.softmax(risk_logits, dim=-1).squeeze(0)

        if target_class is None:
            target_class = torch.argmax(probabilities).item()

        target_score = risk_logits[0, target_class]
        target_score.backward()

        # Tabular attribution: Gradient * Input
        tab_grads = tab_tensor.grad.squeeze(0).cpu().numpy()
        tab_inputs = tab_tensor.squeeze(0).detach().cpu().numpy()
        attributions = np.abs(tab_grads * tab_inputs)
        total_attr = np.sum(attributions) + 1e-8
        relative_importances = {
            feat: float(round((attr / total_attr) * 100.0, 2))
            for feat, attr in zip(NUMERICAL_FEATURES, attributions)
        }

        # Sort feature importances descending
        sorted_importances = dict(sorted(relative_importances.items(), key=lambda item: item[1], reverse=True))

        aux_probs = torch.sigmoid(aux_logits).squeeze(0).detach().cpu().numpy()
        aux_complications = {
            "preeclampsia_hellp": float(round(aux_probs[0], 4)),
            "placental_pathology": float(round(aux_probs[1], 4)),
            "cardiovascular_strain": float(round(aux_probs[2], 4)),
            "gestational_diabetes": float(round(aux_probs[3], 4))
        }

        return {
            "target_class": target_class,
            "target_label": ["Low", "Moderate", "High"][target_class],
            "class_probabilities": [float(round(p, 4)) for p in probabilities.detach().cpu().numpy()],
            "feature_attributions_percent": sorted_importances,
            "auxiliary_complications": aux_complications
        }


class MaternalDataset(Dataset):
    """PyTorch Dataset wrapper for multi-modal maternal cohort."""
    def __init__(self, cohort: List[Dict[str, Any]]):
        self.tab_data = []
        self.text_data = []
        self.risk_labels = []
        self.aux_labels = []

        for p in cohort:
            norm_tab = normalize_tabular_features(p["vitals_and_demographics"])
            text_vec = extract_text_feature_vector(p.get("full_clinical_note", ""))
            
            comp = p.get("complications", {})
            aux = [
                float(comp.get("preeclampsia_hellp", 0)),
                float(comp.get("placental_disorder", 0)),
                float(comp.get("cardiovascular_strain", 0)),
                float(comp.get("gestational_diabetes", 0))
            ]

            self.tab_data.append(norm_tab)
            self.text_data.append(text_vec)
            self.risk_labels.append(p["risk_level"])
            self.aux_labels.append(aux)

        self.tab_tensor = torch.tensor(self.tab_data, dtype=torch.float32)
        self.text_tensor = torch.tensor(self.text_data, dtype=torch.float32)
        self.risk_tensor = torch.tensor(self.risk_labels, dtype=torch.long)
        self.aux_tensor = torch.tensor(self.aux_labels, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.tab_data)

    def __getitem__(self, idx: int):
        return (
            self.tab_tensor[idx],
            self.text_tensor[idx],
            self.risk_tensor[idx],
            self.aux_tensor[idx]
        )


def train_m3rn_model(
    train_cohort: List[Dict[str, Any]],
    val_cohort: List[Dict[str, Any]],
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 0.001
) -> Tuple[MultiModalMaternalRiskNetwork, Dict[str, List[float]]]:
    """Trains the custom M3RN deep learning model with multi-task loss."""
    train_dataset = MaternalDataset(train_cohort)
    val_dataset = MaternalDataset(val_cohort)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = MultiModalMaternalRiskNetwork(tab_in_dim=11, text_in_dim=16, hidden_dim=64)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    ce_loss_fn = nn.CrossEntropyLoss()
    bce_loss_fn = nn.BCEWithLogitsLoss()

    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(epochs):
        model.train()
        running_train_loss = 0.0

        for tab_b, text_b, risk_b, aux_b in train_loader:
            optimizer.zero_grad()
            risk_logits, aux_logits, _ = model(tab_b, text_b)

            loss_risk = ce_loss_fn(risk_logits, risk_b)
            loss_aux = bce_loss_fn(aux_logits, aux_b)
            total_loss = loss_risk + 0.5 * loss_aux

            total_loss.backward()
            optimizer.step()
            running_train_loss += total_loss.item() * tab_b.size(0)

        epoch_train_loss = running_train_loss / len(train_dataset)

        # Validation step
        model.eval()
        running_val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for tab_b, text_b, risk_b, aux_b in val_loader:
                risk_logits, aux_logits, _ = model(tab_b, text_b)
                loss_risk = ce_loss_fn(risk_logits, risk_b)
                loss_aux = bce_loss_fn(aux_logits, aux_b)
                total_loss = loss_risk + 0.5 * loss_aux
                running_val_loss += total_loss.item() * tab_b.size(0)

                preds = torch.argmax(risk_logits, dim=-1)
                correct += (preds == risk_b).sum().item()
                total += risk_b.size(0)

        epoch_val_loss = running_val_loss / len(val_dataset)
        epoch_val_acc = correct / total

        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)
        history["val_acc"].append(epoch_val_acc)

    return model, history


if __name__ == "__main__":
    from models.dataset import load_cohort_from_file
    cohort = load_cohort_from_file("data/maternal_risk_cohort.json")
    split = int(0.8 * len(cohort))
    train_c, val_c = cohort[:split], cohort[split:]

    print("Training custom PyTorch M3RN Deep Learning Model...")
    model, hist = train_m3rn_model(train_c, val_c, epochs=15)
    print(f"Final Val Accuracy: {hist['val_acc'][-1]:.4f}, Final Val Loss: {hist['val_loss'][-1]:.4f}")

    # Test XAI feature attribution on a test patient
    test_patient = val_c[0]
    tab_t = torch.tensor([normalize_tabular_features(test_patient["vitals_and_demographics"])], dtype=torch.float32)
    text_t = torch.tensor([extract_text_feature_vector(test_patient["full_clinical_note"])], dtype=torch.float32)
    explanation = model.explain_prediction(tab_t, text_t)
    print("\nXAI Feature Attribution on Sample Patient:")
    print(f"Predicted Class: {explanation['target_label']}")
    print(f"Top 3 Contributing Biomarkers: {list(explanation['feature_attributions_percent'].items())[:3]}")

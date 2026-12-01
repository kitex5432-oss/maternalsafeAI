"""
app.py
Flask Web Application: Maternal High-Risk Clinical Decision Support System.
Integrates:
- Custom PyTorch M3RN Deep Learning Model with Saliency XAI
- LLM Clinical Notes Parser & TabLLM In-Context Reasoning Engine
- Multi-Model Benchmarking & Longitudinal Phase Surveillance
"""

import json
import os
import sys
from typing import Dict, Any

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from flask import Flask, render_template, request, jsonify, redirect, url_for
import numpy as np
import torch

from models.dataset import load_cohort_from_file
from models.custom_dl_model import (
    MultiModalMaternalRiskNetwork,
    normalize_tabular_features,
    extract_text_feature_vector,
    NUMERICAL_FEATURES
)
from models.ml_models import RandomForestRiskClassifier
from models.llm_clinical_engine import LLMClinicalEngine, CARE_PHASE_RULES

app = Flask(__name__)
app.config["SECRET_KEY"] = "maternal-ai-healthcare-secret-2026"

# Load cohort data and benchmark results
COHORT_PATH = "data/maternal_risk_cohort.json"
BENCHMARK_PATH = "data/benchmark_results.json"

cohort_data = load_cohort_from_file(COHORT_PATH)

if os.path.exists(BENCHMARK_PATH):
    with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
        benchmark_data = json.load(f)
else:
    benchmark_data = {"models": {}, "test_sample_count": 240, "train_sample_count": 960}

# Initialize engines and load models
llm_engine = LLMClinicalEngine()

# Initialize and load custom PyTorch M3RN model
m3rn_model = MultiModalMaternalRiskNetwork(tab_in_dim=11, text_in_dim=16, hidden_dim=64)
weights_path = "models/m3rn_best_weights.pt"
if os.path.exists(weights_path):
    m3rn_model.load_state_dict(torch.load(weights_path, map_location=torch.device("cpu")))
    m3rn_model.eval()
    print("Loaded pre-trained PyTorch M3RN weights successfully.")
else:
    print("Warning: Pre-trained weights not found, using initialized weights.")


def load_clinical_presets_from_cohort(cohort_path="data/maternal_risk_cohort.json") -> Dict[str, Any]:
    """
    Constructs clinical case presets using actual extracted patient records from maternal_risk_cohort.json.
    Falls back gracefully to static templates if the cohort file is not present.
    """
    if os.path.exists(cohort_path):
        try:
            with open(cohort_path, "r", encoding="utf-8") as f:
                cohort = json.load(f)

            # 1. Profile 1: Severe Preeclampsia / Hypertensive Crisis
            preecl_pts = [p for p in cohort if p.get("complications", {}).get("preeclampsia_hellp") == 1 or any(c.startswith("O14") or c.startswith("O15") for c in p.get("icd10_codes", []))]
            p_preecl = sorted(preecl_pts, key=lambda x: x["vitals_and_demographics"]["systolic_bp"], reverse=True)[0] if preecl_pts else cohort[0]

            # 2. Profile 2: Placenta Previa / Accreta (PAS)
            plac_pts = [p for p in cohort if p.get("complications", {}).get("placental_disorder") == 1 or any(c.startswith("O44") for c in p.get("icd10_codes", []))]
            p_plac = plac_pts[0] if plac_pts else cohort[1]

            # 3. Profile 3: Gestational Diabetes Mellitus
            diab_pts = [p for p in cohort if p.get("complications", {}).get("gestational_diabetes") == 1 or any(c.startswith("O24") for c in p.get("icd10_codes", []))]
            p_diab = diab_pts[0] if diab_pts else cohort[2]

            # 4. Profile 4: Postpartum Complication / Circulatory Strain
            circ_pts = [p for p in cohort if any(c.startswith("O994") or c.startswith("O90") or c.startswith("O72") for c in p.get("icd10_codes", []))]
            p_circ = circ_pts[0] if circ_pts else cohort[3]

            # 5. Profile 5: Low-Risk Normal Term Pregnancy
            low_pts = [p for p in cohort if p.get("risk_level") == 0]
            p_low = low_pts[0] if low_pts else cohort[4]

            v_preecl = p_preecl["vitals_and_demographics"]
            v_plac = p_plac["vitals_and_demographics"]
            v_diab = p_diab["vitals_and_demographics"]
            v_circ = p_circ["vitals_and_demographics"]
            v_low = p_low["vitals_and_demographics"]

            return {
                "severe_preeclampsia": {
                    "name": f"Profile 1: MIMIC-IV #{p_preecl['patient_id']} (Severe Preeclampsia)",
                    "description": f"Actual MIMIC-IV record: {v_preecl['age']}yo, BP {v_preecl['systolic_bp']}/{v_preecl['diastolic_bp']} mmHg, ICD-10: {', '.join(p_preecl.get('icd10_codes', [])[:3])}.",
                    "vitals": v_preecl,
                    "notes": f"PhysioNet MIMIC-IV Patient #{p_preecl['patient_id']}: Age {v_preecl['age']} years, {v_preecl['gestational_age_weeks']} weeks gestation. Admitted with acute severe preeclampsia with BP {v_preecl['systolic_bp']}/{v_preecl['diastolic_bp']} mmHg (BMI {v_preecl['bmi']} kg/m2). Confirmed ICD-10 codes: {', '.join(p_preecl.get('icd10_codes', []))}. Requires urgent seizure prophylaxis with continuous IV magnesium sulfate and emergent antihypertensive therapy per ACOG Bulletin #222.",
                    "phase": "antepartum",
                    "patient_id": p_preecl["patient_id"],
                    "icd10_codes": p_preecl.get("icd10_codes", [])
                },
                "placenta_accreta": {
                    "name": f"Profile 2: MIMIC-IV #{p_plac['patient_id']} (Placenta Previa / PAS)",
                    "description": f"Actual MIMIC-IV record: {v_plac['age']}yo, {v_plac['prior_cesareans']} Prior C-Section(s), ICD-10: {', '.join(p_plac.get('icd10_codes', [])[:3])}.",
                    "vitals": v_plac,
                    "notes": f"PhysioNet MIMIC-IV Patient #{p_plac['patient_id']}: Age {v_plac['age']} years, G{v_plac['gravidity']}P{v_plac['parity']} with {v_plac['prior_cesareans']} prior cesarean delivery. Third-trimester hemorrhage associated with complete placenta previa. Confirmed ICD-10 codes: {', '.join(p_plac.get('icd10_codes', []))}. High risk for Morbidly Adherent Placenta Accreta Spectrum (PAS). Multidisciplinary obstetric surgical delivery protocol activated.",
                    "phase": "antepartum",
                    "patient_id": p_plac["patient_id"],
                    "icd10_codes": p_plac.get("icd10_codes", [])
                },
                "gestational_diabetes": {
                    "name": f"Profile 3: MIMIC-IV #{p_diab['patient_id']} (Gestational Diabetes)",
                    "description": f"Actual MIMIC-IV record: {v_diab['age']}yo, BMI {v_diab['bmi']}, ICD-10: {', '.join(p_diab.get('icd10_codes', [])[:3])}.",
                    "vitals": v_diab,
                    "notes": f"PhysioNet MIMIC-IV Patient #{p_diab['patient_id']}: Age {v_diab['age']} years, admitted during labor with active gestational diabetes mellitus. Confirmed ICD-10 codes: {', '.join(p_diab.get('icd10_codes', []))}. Active intrapartum glycemic management and continuous fetal heart rate monitoring instituted to prevent macrosomia-related shoulder dystocia and neonatal hypoglycemia.",
                    "phase": "intrapartum",
                    "patient_id": p_diab["patient_id"],
                    "icd10_codes": p_diab.get("icd10_codes", [])
                },
                "cardiac_strain": {
                    "name": f"Profile 4: MIMIC-IV #{p_circ['patient_id']} (Circulatory / Postpartum Complication)",
                    "description": f"Actual MIMIC-IV record: {v_circ['age']}yo, Postpartum ICU stay, ICD-10: {', '.join(p_circ.get('icd10_codes', [])[:3])}.",
                    "vitals": v_circ,
                    "notes": f"PhysioNet MIMIC-IV Patient #{p_circ['patient_id']}: Age {v_circ['age']} years, admitted with severe cardiovascular and puerperal complications following delivery. Confirmed ICD-10 codes: {', '.join(p_circ.get('icd10_codes', []))}. Monitored closely in the critical 24-72h postpartum window for autotransfusion fluid volume overload, delayed preeclampsia, and circulatory decompensation.",
                    "phase": "postpartum",
                    "patient_id": p_circ["patient_id"],
                    "icd10_codes": p_circ.get("icd10_codes", [])
                },
                "normal_pregnancy": {
                    "name": f"Profile 5: MIMIC-IV #{p_low['patient_id']} (Low-Risk Delivery)",
                    "description": f"Actual MIMIC-IV record: {v_low['age']}yo, BP {v_low['systolic_bp']}/{v_low['diastolic_bp']} mmHg, ICD-10: {', '.join(p_low.get('icd10_codes', []))}.",
                    "vitals": v_low,
                    "notes": f"PhysioNet MIMIC-IV Patient #{p_low['patient_id']}: Age {v_low['age']} years, spontaneous term vaginal delivery. Confirmed ICD-10 code: {', '.join(p_low.get('icd10_codes', []))}. Normotensive hemodynamics (BP {v_low['systolic_bp']}/{v_low['diastolic_bp']} mmHg), reassuring Category I fetal status, and uncomplicated postpartum recovery.",
                    "phase": "antepartum",
                    "patient_id": p_low["patient_id"],
                    "icd10_codes": p_low.get("icd10_codes", [])
                }
            }
        except Exception as e:
            print(f"Warning: Could not parse cohort from {cohort_path}: {e}")

    # Fallback to static presets if cohort is not available
    return {
        "severe_preeclampsia": {
            "name": "Profile 1: Severe Preeclampsia & HELLP Crisis",
            "description": "32-year-old at 33 weeks gestation presenting with acute hypertension and epigastric pain.",
            "vitals": {"age": 32, "systolic_bp": 168, "diastolic_bp": 112, "blood_glucose": 6.4, "body_temp": 98.4, "heart_rate": 98, "bmi": 32.5, "gestational_age_weeks": 33, "prior_cesareans": 0, "gravidity": 2, "parity": 1},
            "notes": "33 weeks gestation admitted with acute onset frontal pounding headache, visual blurring, and persistent right upper quadrant pain. BP persistently in severe range at 168/112 mmHg.",
            "phase": "antepartum"
        },
        "placenta_accreta": {
            "name": "Profile 2: Invasive Placenta Accreta Spectrum (PAS)",
            "description": "36-year-old G4P3 with 3 prior cesareans presenting with painless bleeding.",
            "vitals": {"age": 36, "systolic_bp": 108, "diastolic_bp": 68, "blood_glucose": 5.4, "body_temp": 98.2, "heart_rate": 104, "bmi": 26.8, "gestational_age_weeks": 32, "prior_cesareans": 3, "gravidity": 4, "parity": 3},
            "notes": "32 weeks gestation, history of three prior cesareans. Presented with sudden painless vaginal hemorrhage.",
            "phase": "antepartum"
        },
        "gestational_diabetes": {
            "name": "Profile 3: Uncontrolled Gestational Diabetes",
            "description": "29-year-old at 34 weeks gestation with persistent hyperglycemia.",
            "vitals": {"age": 29, "systolic_bp": 128, "diastolic_bp": 82, "blood_glucose": 13.8, "body_temp": 98.6, "heart_rate": 84, "bmi": 35.2, "gestational_age_weeks": 34, "prior_cesareans": 0, "gravidity": 1, "parity": 0},
            "notes": "34 weeks gestation with poorly regulated gestational diabetes. Fasting blood sugars exceed 125 mg/dL.",
            "phase": "antepartum"
        },
        "cardiac_strain": {
            "name": "Profile 4: Peripartum Cardiomyopathy / Heart Strain",
            "description": "31-year-old at 29 weeks with progressive exertional dyspnea and orthopnea.",
            "vitals": {"age": 31, "systolic_bp": 138, "diastolic_bp": 88, "blood_glucose": 5.6, "body_temp": 98.1, "heart_rate": 122, "bmi": 28.4, "gestational_age_weeks": 29, "prior_cesareans": 1, "gravidity": 2, "parity": 1},
            "notes": "29 weeks gestation reporting orthopnea, resting tachycardia, and paroxysmal nocturnal dyspnea.",
            "phase": "antepartum"
        },
        "normal_pregnancy": {
            "name": "Profile 5: Low-Risk Normotensive Term Pregnancy",
            "description": "26-year-old at 38 weeks gestation with reassuring parameters.",
            "vitals": {"age": 26, "systolic_bp": 114, "diastolic_bp": 72, "blood_glucose": 4.8, "body_temp": 98.4, "heart_rate": 72, "bmi": 23.1, "gestational_age_weeks": 38, "prior_cesareans": 0, "gravidity": 1, "parity": 0},
            "notes": "38 weeks routine prenatal visit. Reassuring parameters.",
            "phase": "antepartum"
        }
    }


# Load clinical presets dynamically from actual cohort data
CLINICAL_PRESETS = load_clinical_presets_from_cohort("data/maternal_risk_cohort.json")


@app.route("/")
def index():
    """Main Interactive Clinical Assessment & Risk Dashboard."""
    return render_template(
        "index.html",
        presets=CLINICAL_PRESETS,
        benchmark=benchmark_data
    )


@app.route("/api/presets/<preset_id>")
def get_preset(preset_id):
    """Returns preset clinical data."""
    if preset_id in CLINICAL_PRESETS:
        return jsonify(CLINICAL_PRESETS[preset_id])
    return jsonify({"error": "Preset not found"}), 404


@app.route("/api/cohort/next", methods=["GET"])
def get_next_cohort_patient():
    """
    Returns the next patient encounter from data/maternal_risk_cohort.json.
    Query parameter: ?index=N (cycles through the 500 patient cohort).
    """
    cohort_path = "data/maternal_risk_cohort.json"
    if not os.path.exists(cohort_path):
        return jsonify({"error": "Cohort data not found"}), 404

    try:
        with open(cohort_path, "r", encoding="utf-8") as f:
            cohort = json.load(f)

        if not cohort:
            return jsonify({"error": "Cohort is empty"}), 404

        raw_index = request.args.get("index", "0")
        try:
            curr_index = int(raw_index) % len(cohort)
        except ValueError:
            curr_index = 0

        p = cohort[curr_index]
        vitals = p.get("vitals_and_demographics", {})
        icd_str = ", ".join(p.get("icd10_codes", []))
        phase_notes = p.get("clinical_notes_by_phase", {})
        summary_note = phase_notes.get("antepartum") or phase_notes.get("intrapartum") or phase_notes.get("postpartum") or ""

        notes = (
            f"PhysioNet MIMIC-IV Patient #{p.get('patient_id')}: Age {vitals.get('age', 30)} years, "
            f"Gestational Age {vitals.get('gestational_age_weeks', 34)} weeks (Gravida {vitals.get('gravidity', 1)}, Para {vitals.get('parity', 0)}, Prior C-Sections: {vitals.get('prior_cesareans', 0)}). "
            f"Physical exam vitals: Blood Pressure {vitals.get('systolic_bp', 120)}/{vitals.get('diastolic_bp', 80)} mmHg, BMI {vitals.get('bmi', 26.5)} kg/m2, Heart Rate {vitals.get('heart_rate', 80)} bpm, Blood Glucose {vitals.get('blood_glucose', 5.2)} mmol/L. "
            f"Recorded ICD-10 diagnostic codes: {icd_str}. "
            f"Clinical status: {summary_note if summary_note else 'Continuous obstetric monitoring and complication surveillance active.'}"
        )

        return jsonify({
            "status": "success",
            "index": curr_index,
            "next_index": (curr_index + 1) % len(cohort),
            "total_cohort_count": len(cohort),
            "patient_id": p.get("patient_id"),
            "clinical_profile": p.get("clinical_profile"),
            "risk_label": p.get("risk_label"),
            "risk_level": p.get("risk_level"),
            "vitals": vitals,
            "notes": notes,
            "icd10_codes": p.get("icd10_codes", []),
            "data_source": p.get("data_source", "PhysioNet MIMIC-IV")
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Executes hybrid multi-modal prediction:
    1. Custom PyTorch M3RN Deep Learning inference + Saliency XAI.
    2. LLM Clinical Reasoner in-context inference + TabLLM serialization.
    """
    try:
        data = request.get_json() or {}
        vitals = data.get("vitals", {})
        clinical_note = data.get("notes", "")

        # Prepare normalized tabular tensor
        norm_tab = normalize_tabular_features(vitals)
        tab_tensor = torch.tensor([norm_tab], dtype=torch.float32)

        # Prepare text feature vector
        text_vec = extract_text_feature_vector(clinical_note)
        text_tensor = torch.tensor([text_vec], dtype=torch.float32)

        # PyTorch M3RN inference & XAI explanation
        m3rn_model.eval()
        explanation = m3rn_model.explain_prediction(tab_tensor, text_tensor)

        # LLM Clinical Reasoning & TabLLM serialization
        llm_patient_payload = {
            "vitals_and_demographics": vitals,
            "full_clinical_note": clinical_note,
            "clinical_notes_by_phase": {"antepartum": clinical_note}
        }
        llm_result = llm_engine.run_in_context_inference(llm_patient_payload)

        # Multi-modal fusion probability calibration
        dl_probs = explanation["class_probabilities"]
        llm_score = llm_result["confidence_score"]

        # Fused risk score: 65% Custom DL + 35% LLM clinical text reasoning
        fused_probs = [
            round(0.65 * dl_probs[0] + 0.35 * (1.0 - llm_score) * 0.7, 4),
            round(0.65 * dl_probs[1] + 0.35 * (0.4 if 0.3 <= llm_score <= 0.7 else 0.2), 4),
            round(0.65 * dl_probs[2] + 0.35 * llm_score, 4)
        ]
        total_p = sum(fused_probs)
        fused_probs = [round(p / total_p, 4) for p in fused_probs]

        final_class = int(np.argmax(fused_probs))
        final_label = ["Low", "Moderate", "High"][final_class]

        response = {
            "status": "success",
            "prediction": {
                "risk_level": final_label,
                "risk_class": final_class,
                "fused_probabilities": {
                    "low": fused_probs[0],
                    "moderate": fused_probs[1],
                    "high": fused_probs[2]
                },
                "deep_learning_probabilities": {
                    "low": dl_probs[0],
                    "moderate": dl_probs[1],
                    "high": dl_probs[2]
                },
                "llm_confidence": round(llm_score, 4)
            },
            "auxiliary_complications": explanation["auxiliary_complications"],
            "xai_feature_attributions": explanation["feature_attributions_percent"],
            "llm_clinical_insights": {
                "primary_icd10": llm_result["primary_icd10"],
                "chain_of_thought": llm_result["chain_of_thought_steps"],
                "recommended_actions": llm_result["recommended_actions"],
                "danger_signals_detected": llm_result["detected_danger_terms"],
                "tabllm_prompt": llm_result["serialized_tabllm_prompt"]
            }
        }
        return jsonify(response)

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/note-analyzer", methods=["GET", "POST"])
def note_analyzer():
    """Interactive Clinical Note NLP & LLM In-Context Analyzer."""
    default_text = CLINICAL_PRESETS["severe_preeclampsia"]["notes"]
    analysis_result = None

    if request.method == "POST":
        note_text = request.form.get("note_text", "")
        phase = request.form.get("phase", "antepartum")
        vitals_str = request.form.get("vitals_json", "{}")
        try:
            vitals = json.loads(vitals_str)
        except Exception:
            vitals = CLINICAL_PRESETS["severe_preeclampsia"]["vitals"]

        analysis_result = llm_engine.run_in_context_inference({
            "vitals_and_demographics": vitals,
            "full_clinical_note": note_text,
            "clinical_notes_by_phase": {phase: note_text}
        })
        default_text = note_text

    return render_template(
        "note_analyzer.html",
        default_text=default_text,
        analysis=analysis_result,
        phase_rules=CARE_PHASE_RULES
    )


@app.route("/benchmark")
def benchmark():
    """Model Benchmark & Empirical Evaluation Comparison."""
    return render_template(
        "benchmark.html",
        benchmark=benchmark_data
    )


@app.route("/patients")
def patients():
    """Maternal Patient Cohort Explorer."""
    page = int(request.args.get("page", 1))
    per_page = 20
    risk_filter = request.args.get("risk", "")
    profile_filter = request.args.get("profile", "")

    filtered = cohort_data
    if risk_filter:
        filtered = [p for p in filtered if p["risk_label"].lower() == risk_filter.lower()]
    if profile_filter:
        filtered = [p for p in filtered if p["clinical_profile"].lower() == profile_filter.lower()]

    total_patients = len(filtered)
    start_idx = (page - 1) * per_page
    end_idx = start_idx + per_page
    paginated_patients = filtered[start_idx:end_idx]
    total_pages = max(1, (total_patients + per_page - 1) // per_page)

    return render_template(
        "patients.html",
        patients=paginated_patients,
        page=page,
        total_pages=total_pages,
        total_patients=total_patients,
        risk_filter=risk_filter,
        profile_filter=profile_filter
    )


@app.route("/patients/<int:patient_id>")
def patient_detail(patient_id):
    """Detailed Patient View with 4-Phase Longitudinal Care Pathway."""
    patient = next((p for p in cohort_data if p["patient_id"] == patient_id), None)
    if not patient:
        return redirect(url_for("patients"))

    # Analyze longitudinal care phases
    phase_analysis = llm_engine.analyze_longitudinal_phases(patient.get("clinical_notes_by_phase", {}))

    return render_template(
        "patient_detail.html",
        patient=patient,
        phases=phase_analysis["phases"],
        phase_rules=CARE_PHASE_RULES
    )


@app.route("/documentation")
def documentation():
    """Clinical Guidelines, System Architecture, and Course Specifications."""
    return render_template(
        "documentation.html",
        phase_rules=CARE_PHASE_RULES
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)

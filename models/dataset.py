"""
models/dataset.py
Multi-modal Maternal Healthcare Dataset Generator and Loader.
Synthesizes realistic clinical cohorts combining Mendeley Maternal Health structured variables
and MIMIC-IV obstetric clinical notes across 4 longitudinal care phases:
- Pre-pregnancy (ICD-10: Z31 series)
- Antepartum / During pregnancy (ICD-10: O09, Z34)
- Intrapartum / Labor (ICD-10: O80, O82, O60-O77)
- Postpartum (ICD-10: Z39 series)
"""

import json
import math
import os
import random
from typing import Dict, List, Tuple, Any

# Clinical terminology and phrase dictionaries for realistic obstetric note generation
CLINICAL_TEMPLATES = {
    "prepregnancy": {
        "low_risk": [
            "Patient presents for routine pre-conception counseling. G1P0, LMP regular. Baseline BP 112/72 mmHg, BMI 22.4. Non-smoker, takes prenatal multivitamin with folic acid 800mcg. Normal pelvic exam, cervical cytology up to date. Rubella and varicella immune. Advised on standard lifestyle habits and genetic carrier screening.",
            "Pre-gestational wellness check. Age 26, nulliparous. No prior surgeries or chronic illnesses. Normotensive, resting pulse 68. Baseline fasting glucose 82 mg/dL. Normal renal and thyroid function panels. Cleared for conception with routine follow-up.",
            "Preconception consultation for second pregnancy. History of uncomplicated spontaneous vaginal delivery at term 3 years ago. Normal pelvic ultrasound, uterine cavity intact without synechiae. Patient advised on nutrition, hydration, and ovulation tracking."
        ],
        "hypertensive": [
            "Preconception cardiology and MFM joint consultation. History of chronic essential hypertension x4 years. Current regimen: switched from ACE-inhibitor to labetalol 100mg BID. Baseline BP today 138/88 mmHg. Baseline 24-hr urine protein 140 mg (sub-proteinuric). Serum creatinine 0.8 mg/dL. EKG shows mild LVH. High risk for superimposed preeclampsia discussed; recommended prophylactic aspirin 162mg starting at 12 weeks gestation.",
            "Patient with chronic hypertension seeking pregnancy clearance. Home BP logs indicate fluctuating pressures 135-145/85-92 mmHg. Baseline echocardiogram reveals preserved ejection fraction (60%). Advised on strict blood pressure surveillance and immediate reporting of visual changes or severe headache."
        ],
        "placental_risk": [
            "Pre-conception evaluation following two previous low-transverse cesarean deliveries. Discussion regarding increased risk of placenta previa and morbidly adherent placenta accreta spectrum (PAS). Transvaginal ultrasound demonstrates anterior lower uterine segment scar defect (isthmocele) with residual myometrial thickness of 2.1mm. High-risk MFM multidisciplinary delivery team referral recommended.",
            "Patient with prior classical cesarean delivery and open myomectomy for intramural fibroids. High suspicion for uterine scar dehiscence and abnormal placentation in subsequent pregnancies. Advised on scheduled preterm imaging and tertiary obstetric center delivery planning."
        ],
        "diabetic": [
            "Preconception endocrine visit for Type 2 Diabetes Mellitus diagnosed 3 years ago. Baseline HbA1c is 8.4%, showing suboptimal glycemic control. Discontinued oral agents and initiated subcutaneous basal-bolus insulin glargine and lispro. Target preprandial glucose 70-95 mg/dL. Renal microalbumin screen negative; dilated eye exam shows non-proliferative retinopathy without macular edema. Strongly recommended delaying conception until HbA1c < 6.5% to decrease congenital malformation risks.",
            "Patient with history of gestational diabetes in prior pregnancy and prediabetes (fasting glucose 118 mg/dL, HbA1c 6.1%). Nutritionist referral placed for carbohydrate counting and Mediterranean diet. Glucometer training completed."
        ],
        "cardiac": [
            "Cardio-obstetrics preconception evaluation. Patient has history of repaired ventricular septal defect (VSD) and mild mitral regurgitation. Baseline NYHA functional Class II. Resting echocardiogram: EF 55%, mild right ventricular enlargement. Medications reviewed, safety during organogenesis verified. Clear threshold for early decompensation during fluid shifts established.",
            "Congenital heart disease follow-up prior to planned pregnancy. History of bicuspid aortic valve with mild ascending aortic dilatation (36mm). Maternal-Fetal Medicine and Adult Congenital Heart Disease (ACHD) joint surveillance protocol initiated."
        ]
    },
    "antepartum": {
        "low_risk": [
            "28 weeks routine prenatal visit. Fundal height 28 cm, consistent with gestational age. Fetal heart tones (FHT) active at 144 bpm by Doppler. Normotensive at 116/74. Urine dipstick negative for protein and glucose. Fetal movements well established. Rh status positive, 1-hour glucose challenge test 108 mg/dL (normal). Reassurance provided.",
            "34 weeks gestation. Mother reports excellent fetal kicks (10 in 1 hour). Vital signs: BP 118/76 mmHg, HR 74 bpm, afebrile. Physical exam: fundal height 34 cm, vertex presentation confirmed by bedside Leopold maneuvers. Cervical os closed. Patient educated on signs of preterm labor.",
            "20 weeks routine anatomy ultrasound: normal fetal anatomy, normal cardiac 4-chamber view, normal biometry. Placenta fundal posterior, clear of internal os. Amniotic fluid index (AFI) 14 cm. Maternal BP 110/70. Patient feels well."
        ],
        "hypertensive": [
            "32 weeks gestation admitted with elevated blood pressure. Triaged with BP 162/108 mmHg, repeated at 168/112 mmHg 15 minutes later. Patient reports persistent frontal throbbing headache not relieved by acetaminophen, accompanied by blurred vision and floaters. Labs: Platelets 88,000/uL, AST 142 U/L, ALT 168 U/L, Serum Creatinine 1.2 mg/dL. Urine protein/creatinine ratio 0.88. Diagnosis: Severe Preeclampsia with HELLP syndrome features. Initiated IV Magnesium Sulfate 4g loading dose followed by 2g/hr infusion for seizure prophylaxis; IV hydralazine 10mg given. Betamethasone 12mg IM administered for fetal lung maturity. Continuous electronic fetal monitoring (EFM) shows Category II tracing.",
            "30 weeks gestation presenting for scheduled clinic visit. BP persistently elevated at 148/96 mmHg. Urine dipstick shows 2+ proteinuria. Patient endorses right upper quadrant epigastric tenderness on deep palpation. Reflexes hyperactive (3+) with 2 beats of ankle clonus. Labs ordered stat for preeclampsia panel. Oral nifedipine extended release 30mg initiated; close surveillance instituted.",
            "35 weeks gestation. Maternal blood pressure 156/102 mmHg. 24-hr urine protein confirmed at 1450 mg. Fetal ultrasound demonstrates asymmetric intrauterine growth restriction (IUGR) with estimated fetal weight at 6th percentile. Umbilical artery Doppler shows elevated resistance index and absent end-diastolic flow."
        ],
        "placental_risk": [
            "31 weeks gestation, G3P2 with 2 prior cesarean deliveries. Targeted ultrasound reveals placenta previa covering internal cervical os entirely, with extensive loss of retroplacental clear space and prominent bridging vessels into the bladder serosa. Doppler shows turbulent lacunar flow concerning for Placenta Accreta / Increta. Patient cautioned regarding any vaginal bleeding; strict pelvic rest maintained. Preoperative MFM, gynecologic oncology, urology, and interventional radiology multidisciplinary care conference scheduled.",
            "29 weeks gestation presenting to obstetric triage with sudden painless bright red vaginal bleeding (~150 mL). Vital signs: BP 102/64 mmHg, HR 102 bpm. External fetal monitor shows baseline 140 bpm, reactive. Speculum examination reveals active pooling in vaginal vault without cervical dilation; digital exam strictly avoided. Bedside ultrasound confirms complete placenta previa. IV access established x2, blood typed and crossmatched for 4 units PRBCs.",
            "34 weeks gestation. Serial ultrasound highlights anterior low-lying placenta 1.2 cm from internal os with focal thinning of uterine wall over previous uterine scar. Patient counseled on risk of intrapartum hemorrhage and planned scheduled cesarean delivery at 36-37 weeks."
        ],
        "diabetic": [
            "28 weeks gestation with poorly controlled Gestational Diabetes Mellitus (A1GDM). 3-hour oral glucose tolerance test: Fasting 110, 1-hr 214, 2-hr 196, 3-hr 162 mg/dL. Fasting blood sugars running 120-140 mg/dL despite diet. Ultrasound reveals fetal abdominal circumference >97th percentile, estimated fetal weight at 94th percentile (macrosomia) with polyhydramnios (AFI 26 cm, largest vertical pocket 9.2 cm). Initiated insulin regimen: NPH 16 units QAM / 10 units QHS plus insulin aspart with meals.",
            "33 weeks gestation with Pre-existing Type 1 Diabetes. Frequent postprandial glycemic excursions exceeding 200 mg/dL. Fundal height measures 38 cm (discordant by 5 cm). Continuous glucose monitor (CGM) shows time in range of only 48%. Added weekly biophysical profiles (BPP) and non-stress testing (NST). Planned delivery scheduled at 38 weeks to mitigate stillbirth and shoulder dystocia."
        ],
        "cardiac": [
            "26 weeks gestation with history of peripartum cardiomyopathy from prior delivery. Patient reports progressive orthopnea requiring 3 pillows to sleep, worsening exertional dyspnea climbing half flight of stairs, and bilateral 3+ pitting pedal edema. Vitals: HR 118 bpm, BP 134/86 mmHg, SpO2 93% on room air. Auscultation reveals bibasilar crackles and an S3 gallop. BNP markedly elevated at 840 pg/mL. Bedside echocardiogram: LVEF decreased to 38% with global hypokinesis. Admitted to Maternal-Cardiac ICU for gentle diuresis with furosemide, strict fluid restriction, and continuous telemetry.",
            "30 weeks gestation with mitral stenosis. Tachycardic at 112 bpm; maternal pulse pressure narrowing. Maternal cardiology team recommends beta-blocker therapy (metoprolol succinate) to control ventricular rate and optimize diastolic filling time."
        ]
    },
    "intrapartum": {
        "low_risk": [
            "Term 39 weeks 4 days in active labor. Cervix 6 cm dilated, 90% effaced, vertex at 0 station. Fetal heart rate baseline 135 bpm, moderate variability, positive accelerations, no decelerations (Category I tracing). Contractions every 3 minutes, palpating moderate to firm. Patient coping well with epidural analgesia. Progressing favorably towards spontaneous vaginal delivery.",
            "Admission for spontaneous rupture of membranes at 40 weeks. Clear amniotic fluid. Cervical examination: 8 cm / 100% / +1. Category I fetal heart tracing. Maternal vitals: BP 122/78 mmHg, HR 82 bpm, Temp 98.6 F. Normal labor curve.",
            "Full cervical dilation (10 cm) reached. Pushing stage uneventful for 45 minutes. Normal spontaneous vaginal delivery of viable vigorous female infant, Apgar scores 8 at 1 min and 9 at 5 min. Third stage: placenta delivered intact via gentle traction. Estimated blood loss 250 mL. Uterus firm."
        ],
        "hypertensive": [
            "Intrapartum management of severe preeclampsia at 36 weeks. Patient maintained on continuous IV magnesium sulfate 2 g/hr. Hourly neurological assessments: deep tendon reflexes 1+, no clonus, urine output monitored via Foley catheter at 45 mL/hr. BP spiked to 174/114 mmHg; administered IV labetalol 20mg with repeat 40mg 10 minutes later, bringing pressure to 142/90. Category II fetal tracing with recurrent variable decelerations; maternal repositioning and supplemental oxygen instituted.",
            "Emergency intrapartum stabilization. Patient at 37 weeks developed severe epigastric pain, vomiting, and visual aura followed by a 45-second tonic-clonic eclamptic seizure. Airway secured, bite block placed, turned to left lateral decubitus. Bolus of 6g Magnesium Sulfate administered IV over 15 minutes. Stat cesarean delivery performed under general anesthesia. Arterial line placed. Maternal ICU admission post-op.",
            "Labor induction for severe gestational hypertension. Cervical ripening with Foley balloon. Recurrent severe range pressures requiring multiple hydralazine pushes. Uteroplacental insufficiency manifested by late decelerations on EFM. Decision made to proceed with urgent cesarean delivery."
        ],
        "placental_risk": [
            "Scheduled multidisciplinary cesarean delivery at 35 weeks for invasive placenta increta. Pfannenstiel incision converted to midline vertical laparotomy. Massive transfusion protocol (MTP) activated in blood bank on standby. Hysterectomy required following extraction of infant due to uncontrollable placental bed hemorrhage penetrating anterior serosa. 4 units PRBCs, 4 units FFP, and 1 pack platelets transfused. Total estimated blood loss 2,400 mL. Pelvic packing and surgical drain placed.",
            "Intrapartum catastrophic hemorrhage during emergent repeat cesarean. Dissection of lower uterine segment reveals morbidly adherent placenta accreta. Vascular clamps applied to uterine arteries. Cell saver utilized. Patient stabilized with supportive vasopressors and transferred intubated to Surgical ICU.",
            "Active labor with sudden onset of hypertonic uterine contractions and profuse dark vaginal bleeding. Fetal bradycardia down to 70 bpm for 4 minutes. Clinical presentation indicative of acute placental abruption. Immediate emergent crash cesarean delivery performed within 12 minutes."
        ],
        "diabetic": [
            "Labor induction at 38 weeks for macrosomic infant in gestational diabetic mother. Maternal blood glucose titrated using continuous regular insulin infusion maintaining levels between 80-110 mg/dL to prevent neonatal hypoglycemia. Second stage of labor complicated by shoulder dystocia upon delivery of head. McRoberts maneuver and suprapubic pressure successfully resolved impaction within 40 seconds. Infant birth weight 4,520 grams. Cord blood pH 7.24. Neonatology evaluated infant at bedside.",
            "Intrapartum glycemic management during labor. Hourly fingerstick glucose checks showing 105, 98, 102 mg/dL on dextrose-saline drip. Fetal monitoring Category I. Labor progressed through spontaneous vaginal delivery with second-degree perineal laceration repaired."
        ],
        "cardiac": [
            "Intrapartum labor in patient with severe cardiac dysfunction. Multidisciplinary team (cardiology, obstetric anesthesia, MFM) at bedside. Radial arterial line and continuous pulse oximetry established. Strict zero net fluid balance maintained. Early segmental epidural placed to minimize catecholamine surge and tachycardia. Assisted second stage delivery with low forceps to eliminate maternal Valsalva pushing efforts. Avoided methergine and hemabate due to pulmonary hypertension risks; oxytocin administered slowly.",
            "Acute peripartum pulmonary edema during active labor. Sudden drop in SpO2 to 86%, pink frothy sputum, tachypnea at 34 breaths/min. IV furosemide 40mg administered; BiPAP initiated. Fetal distress prompted emergency operative delivery under epidural anesthesia."
        ]
    },
    "postpartum": {
        "low_risk": [
            "Postpartum day 1 following normal spontaneous delivery. Patient ambulating well, tolerating regular diet, voiding spontaneously. Vitals: BP 114/72 mmHg, HR 70 bpm, Temp 98.4 F. Uterus firm, well contracted at the umbilicus. Lochia rubra moderate, no large clots. Perineum healing nicely with minimal edema. Newborn latching effectively. Discharge education reviewed.",
            "Postpartum day 2 routine discharge check. Stable hemodynamics throughout stay. Pain controlled with oral ibuprofen. Complete blood count shows stable hematocrit at 34%. Patient provided standard postpartum danger signs brochure (warning signs of hemorrhage, infection, and hypertension). Follow-up scheduled at 6 weeks.",
            "Postpartum 24-hour evaluation. Vital signs normal, breastfeeding progressing without nipple trauma. Deep vein thrombosis prophylaxis encouraged with early ambulation and sequential compression devices. Cleared for routine postpartum recovery."
        ],
        "hypertensive": [
            "Postpartum day 1 monitoring for preeclampsia with severe features. Maintained on IV magnesium sulfate for 24 hours postpartum to prevent late eclampsia. Vital signs: BP 152/98 mmHg. Urine output adequate at 55 mL/hr. Repeat laboratory evaluation shows AST trending down to 68 U/L and platelets stabilizing at 115,000/uL. Transitioned to oral labetalol 200mg BID. Patient instructed on home blood pressure monitoring cuff and strict warning signs.",
            "Postpartum day 4 readmission via emergency department. Patient delivered uncomplicated pregnancy 5 days ago, now presents with pounding occipital headache, peripheral edema, and BP 178/104 mmHg. Diagnosed with Delayed-Onset Postpartum Preeclampsia. IV magnesium sulfate initiated for 24 hours; oral nifedipine titrated to achieve target BP < 140/90 mmHg.",
            "Postpartum day 2 ICU transfer following HELLP syndrome delivery. Persistent severe epigastric tenderness, hemolytic anemia, and thrombocytopenia (platelets 48,000/uL). Coagulation panel monitored for disseminated intravascular coagulation (DIC). Dexamethasone pulse therapy considered; close nephrology consultation."
        ],
        "placental_risk": [
            "Postoperative day 2 following cesarean hysterectomy for placenta percreta. Patient extubated, hemodynamically stable in Stepdown ICU. Blood pressure 118/74 mmHg, HR 88 bpm. Hemoglobin stable at 9.8 g/dL following transfusion. Abdominal Jackson-Pratt drain output serosanguineous, 45 mL over 12 hours. Foley catheter draining clear urine without hematuria. Enoxaparin started for chemical DVT prophylaxis.",
            "Postpartum day 1 complicated by secondary postpartum hemorrhage. Sudden passage of large blood clots (>500 mL) with boggy lower uterine segment. Responded to uterine massage, IV oxytocin infusion, and sublingual misoprostol 800mcg. Hemoglobin checked and fluid resuscitation provided.",
            "Postoperative day 3 recovery from placenta accreta repair. Surgical site clean, dry, and intact with staples in place. Pain controlled on oral multimodal analgesics. Bowel sounds present, passing flatus. Planning discharge home on Post-op Day 4."
        ],
        "diabetic": [
            "Postpartum day 1 glycemic management for diabetic mother. Following placental expulsion and rapid drop in human placental lactogen, maternal insulin resistance dramatically dropped. Maternal insulin requirements decreased by 60%; glucose maintained at 90-130 mg/dL on small sliding scale insulin. Neonatal intensive care team reports infant has successfully stabilized blood sugars after transient hypoglycemia treated with oral glucose gel.",
            "Postpartum day 2 counseling for gestational diabetes. Fasting glucose normal at 88 mg/dL on standard diet without medication. Patient counseled regarding 50% lifetime risk of developing Type 2 Diabetes; scheduled 75g 2-hour oral glucose tolerance test at 6-12 weeks postpartum."
        ],
        "cardiac": [
            "Postpartum day 2 (48 hours critical window). Autotransfusion of uteroplacental blood and mobilization of extravascular fluid leading to hypervolemia. Patient developed resting tachycardia (HR 124 bpm), dyspnea on minimal exertion, and nocturnal cough. Lung exam reveals bibasilar inspiratory rales. Echocardiogram shows mild mitral regurgitation and elevated pulmonary pressures. Aggressive IV diuresis with bumetanide administered. Telemetry monitoring continued.",
            "Postpartum day 3 cardiac evaluation. Maternal heart rate stabilized to 78 bpm on low-dose metoprolol. Negative fluid balance of 1.5 liters achieved over 24 hours. Dyspnea resolved, oxygen saturation 98% on room air. Cardiology outpatient clinic visit confirmed for 2 weeks."
        ]
    }
}

ICD10_MAP = {
    "prepregnancy": ["Z31.83", "Z31.0", "Z31.9"],
    "antepartum": ["O09.89", "O09.21", "Z34.8", "O14.13", "O44.13", "O24.414"],
    "intrapartum": ["O80", "O82", "O60.1", "O62.0", "O72.0", "O66.0"],
    "postpartum": ["Z39.1", "Z39.2", "O14.24", "O90.8", "O90.2"]
}


def generate_patient_record(patient_id: int, rng: random.Random) -> Dict[str, Any]:
    """
    Generates a single synthetic patient record reflecting realistic clinical distributions,
    aligning with both Mendeley Maternal Health tabular data and MIMIC-IV clinical notes.
    """
    # Deterministic risk profile assignment for realistic correlation
    risk_selector = rng.random()
    if risk_selector < 0.40:
        clinical_profile = "low_risk"
        risk_level = 0  # Low
    elif risk_selector < 0.70:
        clinical_profile = rng.choice(["hypertensive", "diabetic", "low_risk"])
        risk_level = 1  # Moderate
    else:
        clinical_profile = rng.choice(["hypertensive", "placental_risk", "cardiac", "diabetic"])
        risk_level = 2  # High / Critical

    # Structured features based on clinical profile
    if clinical_profile == "low_risk":
        age = rng.randint(18, 34)
        systolic_bp = rng.randint(95, 122)
        diastolic_bp = rng.randint(60, 80)
        blood_glucose = round(rng.uniform(4.0, 6.5), 1)  # mmol/L
        body_temp = round(rng.uniform(97.6, 98.8), 1)     # Fahrenheit
        heart_rate = rng.randint(64, 85)
        bmi = round(rng.uniform(19.0, 26.5), 1)
        prior_cesareans = rng.choice([0, 0, 0, 1])
        gestational_age = rng.randint(12, 40)
        gravidity = rng.randint(1, 3)
        parity = max(0, gravidity - 1)
        preeclampsia_flag = 0
        placental_flag = 0
        cardiac_flag = 0
        diabetes_flag = 0

    elif clinical_profile == "hypertensive":
        age = rng.randint(24, 45)
        if risk_level == 2:
            systolic_bp = rng.randint(145, 185)
            diastolic_bp = rng.randint(95, 120)
            preeclampsia_flag = 1
        else:
            systolic_bp = rng.randint(130, 145)
            diastolic_bp = rng.randint(85, 95)
            preeclampsia_flag = rng.choice([0, 1])
        blood_glucose = round(rng.uniform(4.8, 8.0), 1)
        body_temp = round(rng.uniform(97.8, 99.4), 1)
        heart_rate = rng.randint(78, 115)
        bmi = round(rng.uniform(26.0, 39.5), 1)
        prior_cesareans = rng.choice([0, 1, 2])
        gestational_age = rng.randint(20, 39)
        gravidity = rng.randint(1, 5)
        parity = max(0, gravidity - 1)
        placental_flag = rng.choice([0, 0, 1])
        cardiac_flag = 1 if systolic_bp >= 160 else 0
        diabetes_flag = rng.choice([0, 1])

    elif clinical_profile == "placental_risk":
        age = rng.randint(28, 44)
        systolic_bp = rng.randint(100, 138)
        diastolic_bp = rng.randint(65, 88)
        blood_glucose = round(rng.uniform(4.2, 7.2), 1)
        body_temp = round(rng.uniform(97.5, 99.1), 1)
        heart_rate = rng.randint(75, 118)  # can be tachycardic due to blood loss
        bmi = round(rng.uniform(21.0, 34.0), 1)
        prior_cesareans = rng.choice([1, 2, 3, 4])  # strong clinical driver of PAS
        gestational_age = rng.randint(24, 38)
        gravidity = rng.randint(2, 6)
        parity = max(1, gravidity - 1)
        placental_flag = 1
        preeclampsia_flag = 0
        cardiac_flag = 0
        diabetes_flag = rng.choice([0, 0, 1])

    elif clinical_profile == "diabetic":
        age = rng.randint(22, 42)
        systolic_bp = rng.randint(118, 148)
        diastolic_bp = rng.randint(76, 96)
        blood_glucose = round(rng.uniform(7.8, 16.5), 1)  # marked hyperglycemia
        body_temp = round(rng.uniform(97.8, 99.0), 1)
        heart_rate = rng.randint(72, 102)
        bmi = round(rng.uniform(28.0, 44.0), 1)
        prior_cesareans = rng.choice([0, 1, 2])
        gestational_age = rng.randint(16, 39)
        gravidity = rng.randint(1, 4)
        parity = max(0, gravidity - 1)
        diabetes_flag = 1
        preeclampsia_flag = 1 if systolic_bp >= 140 else 0
        placental_flag = 0
        cardiac_flag = 0

    else:  # cardiac
        age = rng.randint(23, 43)
        systolic_bp = rng.randint(125, 165)
        diastolic_bp = rng.randint(80, 105)
        blood_glucose = round(rng.uniform(4.5, 7.8), 1)
        body_temp = round(rng.uniform(97.5, 99.2), 1)
        heart_rate = rng.randint(95, 135)  # resting maternal tachycardia
        bmi = round(rng.uniform(22.0, 37.0), 1)
        prior_cesareans = rng.choice([0, 1, 2])
        gestational_age = rng.randint(18, 38)
        gravidity = rng.randint(1, 4)
        parity = max(0, gravidity - 1)
        cardiac_flag = 1
        preeclampsia_flag = rng.choice([0, 1])
        placental_flag = 0
        diabetes_flag = 0

    # Clinical Notes per Phase
    notes = {}
    for phase in ["prepregnancy", "antepartum", "intrapartum", "postpartum"]:
        template_pool = CLINICAL_TEMPLATES[phase].get(clinical_profile, CLINICAL_TEMPLATES[phase]["low_risk"])
        note_text = rng.choice(template_pool)
        notes[phase] = note_text

    # Synthesize comprehensive full clinical note for LLM ingestion
    full_clinical_note = (
        f"[PRE-PREGNANCY EVALUATION]\n{notes['prepregnancy']}\n\n"
        f"[ANTEPARTUM PROGRESSION]\n{notes['antepartum']}\n\n"
        f"[INTRAPARTUM CLINICAL SUMMARY]\n{notes['intrapartum']}\n\n"
        f"[POSTPARTUM STATUS & DISCHARGE]\n{notes['postpartum']}"
    )

    # TabLLM-style serialized string representation (NeurIPS/AISTATS TabLLM formulation)
    tabllm_text = (
        f"Maternal Patient {patient_id}: Age {age} years, Gestational Age {gestational_age} weeks. "
        f"Gravidity {gravidity}, Parity {parity}, Prior Cesarean Deliveries {prior_cesareans}. "
        f"Physical exam vitals: Systolic Blood Pressure {systolic_bp} mmHg, Diastolic Blood Pressure {diastolic_bp} mmHg, "
        f"Heart Rate {heart_rate} bpm, Body Temperature {body_temp} F, BMI {bmi} kg/m2, Blood Glucose {blood_glucose} mmol/L. "
        f"Primary clinical notes summary: {notes['antepartum']} {notes['postpartum']}"
    )

    assigned_icd10 = []
    if preeclampsia_flag:
        assigned_icd10.append("O14.13")  # Severe preeclampsia
    if placental_flag:
        assigned_icd10.append("O44.13")  # Placenta previa with hemorrhage
    if diabetes_flag:
        assigned_icd10.append("O24.414") # Gestational diabetes
    if cardiac_flag:
        assigned_icd10.append("O90.8")   # Maternal cardiac complication
    if not assigned_icd10:
        assigned_icd10.append("Z34.8")   # Normal pregnancy supervision

    return {
        "patient_id": patient_id,
        "clinical_profile": clinical_profile,
        "risk_level": risk_level,  # 0: Low, 1: Moderate, 2: High
        "risk_label": ["Low", "Moderate", "High"][risk_level],
        "vitals_and_demographics": {
            "age": age,
            "systolic_bp": systolic_bp,
            "diastolic_bp": diastolic_bp,
            "blood_glucose": blood_glucose,
            "body_temp": body_temp,
            "heart_rate": heart_rate,
            "bmi": bmi,
            "gestational_age_weeks": gestational_age,
            "prior_cesareans": prior_cesareans,
            "gravidity": gravidity,
            "parity": parity
        },
        "complications": {
            "preeclampsia_hellp": preeclampsia_flag,
            "placental_disorder": placental_flag,
            "cardiovascular_strain": cardiac_flag,
            "gestational_diabetes": diabetes_flag
        },
        "clinical_notes_by_phase": notes,
        "full_clinical_note": full_clinical_note,
        "tabllm_serialized": tabllm_text,
        "icd10_codes": assigned_icd10
    }


def generate_cohort(n_patients: int = 1200, seed: int = 42) -> List[Dict[str, Any]]:
    """
    Generates a full synthetic maternal patient cohort.
    Default size: 1,200 patient encounters.
    """
    rng = random.Random(seed)
    cohort = [generate_patient_record(i + 1, rng) for i in range(n_patients)]
    return cohort


def save_cohort_to_file(cohort: List[Dict[str, Any]], filepath: str = "data/maternal_risk_cohort.json") -> None:
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(cohort, f, indent=2)
    print(f"Saved {len(cohort)} patient records to {filepath}")


def load_cohort_from_file(filepath: str = "data/maternal_risk_cohort.json") -> List[Dict[str, Any]]:
    if not os.path.exists(filepath):
        cohort = generate_cohort()
        save_cohort_to_file(cohort, filepath)
        return cohort
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    cohort = generate_cohort(1200, seed=2026)
    save_cohort_to_file(cohort, "data/maternal_risk_cohort.json")
    print(f"Generated sample patient #1: {cohort[0]['tabllm_serialized']}")

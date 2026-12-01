/**
 * static/js/main.js
 * MaternalSafe AI Client-Side Application Logic.
 * Handles Preset Loading, AJAX Predictions, Dynamic DOM updates, and XAI Charting.
 */

let xaiChartInstance = null;
let currentCohortIndex = 0;

/**
 * Populates form inputs with patient vitals and clinical notes.
 */
function populateForm(vitals, notes) {
    vitals = vitals || {};
    document.getElementById("age").value = vitals.age ?? 28;
    document.getElementById("gestational_age_weeks").value = vitals.gestational_age_weeks ?? 32;
    document.getElementById("bmi").value = vitals.bmi ?? 25.0;
    document.getElementById("gravidity").value = vitals.gravidity ?? 1;
    document.getElementById("parity").value = vitals.parity ?? 0;
    document.getElementById("prior_cesareans").value = vitals.prior_cesareans ?? 0;
    document.getElementById("systolic_bp").value = vitals.systolic_bp ?? 120;
    document.getElementById("diastolic_bp").value = vitals.diastolic_bp ?? 80;
    document.getElementById("heart_rate").value = vitals.heart_rate ?? 80;
    document.getElementById("blood_glucose").value = vitals.blood_glucose ?? 5.2;
    document.getElementById("body_temp").value = vitals.body_temp ?? 98.4;
    document.getElementById("clinical_notes").value = notes || "";
}

/**
 * Loads a preset clinical case scenario into the input form.
 */
async function loadPreset(presetId) {
    try {
        const response = await fetch(`/api/presets/${presetId}`);
        if (!response.ok) throw new Error("Failed to load preset");

        const data = await response.json();
        populateForm(data.vitals, data.notes);

        // Highlight active preset button
        document.querySelectorAll(".btn-preset").forEach(btn => btn.classList.remove("active"));
        const activeBtn = document.querySelector(`[data-preset-id="${presetId}"]`);
        if (activeBtn) activeBtn.classList.add("active");

        // Trigger prediction run automatically
        runPrediction();

    } catch (err) {
        console.error("Error loading preset:", err);
    }
}

/**
 * Loads the next patient encounter from the actual cohort (data/maternal_risk_cohort.json).
 */
async function loadNextPatient() {
    try {
        const response = await fetch(`/api/cohort/next?index=${currentCohortIndex}`);
        if (!response.ok) throw new Error("Failed to load next cohort patient");

        const data = await response.json();
        currentCohortIndex = data.next_index;

        populateForm(data.vitals, data.notes);

        // Update counter label on button
        const counterEl = document.getElementById("nextCohortCounter");
        if (counterEl) {
            counterEl.textContent = `Patient #${data.patient_id} (${data.index + 1} of ${data.total_cohort_count}) - ${data.risk_label} Risk`;
        }

        // Highlight active state
        document.querySelectorAll(".btn-preset").forEach(btn => btn.classList.remove("active"));
        const nextBtn = document.getElementById("btnLoadNextCohort");
        if (nextBtn) nextBtn.classList.add("active");

        // Trigger prediction run automatically
        runPrediction();

    } catch (err) {
        console.error("Error loading next cohort patient:", err);
    }
}

/**
 * Resets the clinical input form to default values.
 */
function resetForm() {
    document.getElementById("predictionForm").reset();
    runPrediction();
}

/**
 * Executes multi-modal AI prediction via POST /api/predict.
 */
async function runPrediction(event) {
    if (event) event.preventDefault();

    const spinner = document.getElementById("loadingSpinner");
    const resultsContainer = document.getElementById("resultsContainer");

    if (spinner) spinner.style.display = "block";
    if (resultsContainer) resultsContainer.style.opacity = "0.5";

    const vitalsPayload = {
        age: parseInt(document.getElementById("age").value) || 28,
        gestational_age_weeks: parseInt(document.getElementById("gestational_age_weeks").value) || 32,
        bmi: parseFloat(document.getElementById("bmi").value) || 25.0,
        gravidity: parseInt(document.getElementById("gravidity").value) || 1,
        parity: parseInt(document.getElementById("parity").value) || 0,
        prior_cesareans: parseInt(document.getElementById("prior_cesareans").value) || 0,
        systolic_bp: parseInt(document.getElementById("systolic_bp").value) || 120,
        diastolic_bp: parseInt(document.getElementById("diastolic_bp").value) || 80,
        heart_rate: parseInt(document.getElementById("heart_rate").value) || 80,
        blood_glucose: parseFloat(document.getElementById("blood_glucose").value) || 5.2,
        body_temp: parseFloat(document.getElementById("body_temp").value) || 98.4
    };

    const notesPayload = document.getElementById("clinical_notes").value || "";

    try {
        const response = await fetch("/api/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                vitals: vitalsPayload,
                notes: notesPayload
            })
        });

        if (!response.ok) throw new Error("Prediction API call failed");
        const data = await response.json();

        updateDiagnosticUI(data);

    } catch (err) {
        console.error("Prediction error:", err);
    } finally {
        if (spinner) spinner.style.display = "none";
        if (resultsContainer) resultsContainer.style.opacity = "1";
    }
}

/**
 * Updates UI elements with model outputs.
 */
function updateDiagnosticUI(data) {
    if (!data || data.status !== "success") return;

    const pred = data.prediction;
    const banner = document.getElementById("riskBanner");
    const riskTitle = document.getElementById("riskLevelText");
    const riskIcon = document.getElementById("riskIcon");
    const fusedConfidence = document.getElementById("fusedConfidence");

    // 1. Update Top Banner
    if (banner && riskTitle) {
        banner.className = "risk-banner";
        if (pred.risk_level === "High") {
            banner.classList.add("banner-high");
            riskTitle.innerText = "High / Critical Risk";
            riskIcon.innerHTML = '<i class="fa-solid fa-triangle-exclamation"></i>';
            fusedConfidence.innerText = (pred.fused_probabilities.high * 100).toFixed(1) + "%";
        } else if (pred.risk_level === "Moderate") {
            banner.classList.add("banner-moderate");
            riskTitle.innerText = "Moderate Risk";
            riskIcon.innerHTML = '<i class="fa-solid fa-circle-exclamation"></i>';
            fusedConfidence.innerText = (pred.fused_probabilities.moderate * 100).toFixed(1) + "%";
        } else {
            banner.classList.add("banner-low");
            riskTitle.innerText = "Low Risk";
            riskIcon.innerHTML = '<i class="fa-solid fa-circle-check"></i>';
            fusedConfidence.innerText = (pred.fused_probabilities.low * 100).toFixed(1) + "%";
        }
    }

    // 2. Update Probability Progress Bars
    const pLow = (pred.fused_probabilities.low * 100).toFixed(1);
    const pMod = (pred.fused_probabilities.moderate * 100).toFixed(1);
    const pHigh = (pred.fused_probabilities.high * 100).toFixed(1);

    document.getElementById("barLow").style.width = pLow + "%";
    document.getElementById("valLow").innerText = pLow + "%";

    document.getElementById("barModerate").style.width = pMod + "%";
    document.getElementById("valModerate").innerText = pMod + "%";

    document.getElementById("barHigh").style.width = pHigh + "%";
    document.getElementById("valHigh").innerText = pHigh + "%";

    // 3. Auxiliary Complications
    const aux = data.auxiliary_complications || {};
    const pPreecl = ((aux.preeclampsia_hellp || 0) * 100).toFixed(1);
    const pPlacen = ((aux.placental_pathology || 0) * 100).toFixed(1);
    const pCard = ((aux.cardiovascular_strain || 0) * 100).toFixed(1);
    const pDiab = ((aux.gestational_diabetes || 0) * 100).toFixed(1);

    document.getElementById("valPreeclampsia").innerText = pPreecl + "%";
    document.getElementById("barPreeclampsia").style.width = pPreecl + "%";

    document.getElementById("valPlacental").innerText = pPlacen + "%";
    document.getElementById("barPlacental").style.width = pPlacen + "%";

    document.getElementById("valCardiac").innerText = pCard + "%";
    document.getElementById("barCardiac").style.width = pCard + "%";

    document.getElementById("valDiabetes").innerText = pDiab + "%";
    document.getElementById("barDiabetes").style.width = pDiab + "%";

    // 4. Update XAI Biomarker Attribution Chart
    renderXAIChart(data.xai_feature_attributions);

    // 5. Update LLM Insights
    const llm = data.llm_clinical_insights || {};
    document.getElementById("badgeICD").innerText = llm.primary_icd10 || "Z34.8";

    // Chain of thought
    const cotList = document.getElementById("cotList");
    if (cotList) {
        cotList.innerHTML = "";
        (llm.chain_of_thought || []).forEach(step => {
            const li = document.createElement("li");
            li.innerText = step;
            cotList.appendChild(li);
        });
    }

    // Recommendations
    const recList = document.getElementById("recList");
    if (recList) {
        recList.innerHTML = "";
        (llm.recommended_actions || []).forEach(act => {
            const li = document.createElement("li");
            li.innerText = act;
            recList.appendChild(li);
        });
    }

    // TabLLM prompt text
    const tabPromptElem = document.getElementById("tabllmPromptText");
    if (tabPromptElem) {
        tabPromptElem.innerText = llm.tabllm_prompt || "";
    }
}

/**
 * Renders Explainable AI (XAI) feature attribution horizontal bar chart using Chart.js.
 */
function renderXAIChart(attributions) {
    const canvas = document.getElementById("xaiChart");
    if (!canvas || !attributions) return;

    const labels = Object.keys(attributions).map(k => k.replace(/_/g, " ").toUpperCase());
    const values = Object.values(attributions);

    if (xaiChartInstance) {
        xaiChartInstance.destroy();
    }

    const ctx = canvas.getContext("2d");
    xaiChartInstance = new Chart(ctx, {
        type: "bar",
        data: {
            labels: labels,
            datasets: [{
                label: "Attribution (%)",
                data: values,
                backgroundColor: "rgba(79, 70, 229, 0.75)",
                borderColor: "rgb(79, 70, 229)",
                borderWidth: 1,
                borderRadius: 4
            }]
        },
        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            return `Attribution: ${context.parsed.x.toFixed(1)}%`;
                        }
                    }
                }
            },
            scales: {
                x: {
                    beginAtZero: true,
                    title: { display: true, text: "Relative Contribution (%)", font: { size: 10 } }
                },
                y: {
                    ticks: { font: { size: 9 } }
                }
            }
        }
    });
}

🚆 RAILRAKSHA
Explainable AI-Based Predictive Train Traffic Conflict Detection, 3D Digital Twin & Decision Support System

Show Image Show Image Show Image Show Image Show Image

RAILRAKSHA is an open-source, browser-based 3D Digital Twin and Explainable AI (XAI) framework that predicts train-pair headway conflicts 45–90 seconds ahead of a hard separation breach, explains why an alert was raised, and recommends precedence / loop-line hold decisions to section controllers.

⚠️ Academic prototype. RAILRAKSHA is a human-in-the-loop, advisory decision-support demonstrator. It is not SIL-4 certified and does not replace Kavach or any certified ATP hardware.

📌 Table of Contents
Problem Statement
Key Features
System Architecture
Simulation Setup
Core Physics & Formulas
Machine Learning Pipeline
Results
Explainability (SHAP + LIME)
Operator Decision Card
Tech Stack
Getting Started
Project Structure
Limitations
Future Work
Team
Citation
🎯 Problem Statement

Aligned with Smart India Hackathon SIH-25022: AI-Powered Train Traffic Control and Optimization System (Ministry of Railways).

Dense mixed-traffic corridors (Vande Bharat, Rajdhani, freight) face headway compression from weather-induced adhesion loss, station-throat bottlenecks and slow freight clearance.

Layer	Today	Gap
Kavach (ATP)	Enforces emergency braking after a signal/speed authority is violated	Reactive, not predictive
Section controllers	Fixed-block panels & manual stringline charts	No real-time, physics-informed lookahead
Academic ML for rail	Mostly macro delay prediction	Opaque "black boxes" that dispatchers can't audit

RAILRAKSHA fills this gap with a proactive, explainable, interactive advisory layer.

✨ Key Features
🔮 Predictive conflict detection — classifies train pairs into CLEAR / CAUTION / DANGER using Time-to-Collision (TTC), net gap, closing speed, weather and station-throat context.
🧠 11-model ML benchmark — Linear, Ridge, Lasso, KNN, MLP, AdaBoost, Gradient Boosting, Random Forest, LightGBM, XGBoost, CatBoost.
🔍 Dual explainability — global SHAP (TreeExplainer) + case-level LIME surrogates, cross-validated against physical ground truth.
🌐 Interactive 3D Digital Twin — 4-track electrified corridor, OHE masts, 3-aspect signals, real Indian rolling-stock GLB models (Babylon.js / WebGL).
🌦️ Dynamic weather physics — Clear, Rain, Snow, Thunderstorm coupled to adhesion speed caps and TTC safety multipliers.
🛑 Stepped braking controller — realistic integer km/h step-downs instead of instant speed snaps, plus a deterministic physical-separation guardrail.
❓ What-If "No-AI" estimator — counterfactual time to minimum-gap breach.
🗣️ Multilingual announcements — Web Speech API in 8 Indian languages (Hindi, English, Bengali, Tamil, Telugu, Marathi, Gujarati, Punjabi).
📋 Operator Decision Cards — precedence recommendation, siding hold, 300 s What-If impact and SHAP/LIME rationale.
🏗️ System Architecture
┌──────────────────────────────┐
│  Deterministic 10 Hz         │
│  Kinematic Simulation        │  6 hard-coded trains, 12 km corridor
└──────────────┬───────────────┘
               │ telemetry (gap, v_close, TTC, weather, throat)
               ▼
┌──────────────────────────────┐
│  Feature Engineering         │  adaptive thresholds, rolling averages
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│  ML Classifier / Regressor   │  CatBoost · XGBoost · LightGBM · ...
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│  XAI Layer (SHAP + LIME)     │  < 150 ms attribution
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│  3D Digital Twin (Babylon.js)│  alerts · What-If · Decision Cards · audio
└──────────────────────────────┘

Digital Twin subsystems: corridor geometry · GLB rolling-stock calibration · weather & environment · multilingual acoustic announcements · operator console.

🧪 Simulation Setup

No external or proprietary dataset is used — real collision/near-miss telemetry is confidential and rare. Instead, a physics-grounded simulation generates the data.

Corridor: 12,000 m, 30 signalling blocks of 400 m
Reference station: Z = 1,180 m, platform length 320 m
Window: 2-hour (120 min) departure window, 10 Hz sampling
Presets: normal, traffic, conflict; randomized initial headway 90–480 m
Weather: clear, rain, snow, thunderstorm
ID	Train	Class	Priority	Departure
T01	Rajdhani Express (12951)	WAP-7 + 5 LHB	P1	00:05
T02	Vande Bharat Express (22436)	Semi-high-speed EMU	P1	00:22
T03	Freight BOXN Rake (58712)	WAG-9 + 8 BOXN	P3	00:45
T04	Rajdhani Express (12301)	WAP-7 + 5 LHB	P1	01:10
T05	Vande Bharat Express (20801)	Semi-high-speed EMU	P1	01:32
T06	Freight Container (58714)	WAG-9 + 8 Container	P3	01:48
📐 Core Physics & Formulas

Net track gap

G_net = max(0, ΔZ_wrapped − L_leader/2 − L_follower/2)

Closing velocity & Time-to-Collision

V_close = max(0, (V_follower − V_leader) / 3.6)
TTC     = G_net / V_close   if V_close > 0.05 m/s, else ∞

Context-aware thresholds

τ_caution_eff = 7.0 s × α_throat × β_weather
τ_danger_eff  = 3.0 s × α_throat × β_weather
Factor	Values
α_throat	1.35 if within 650 m of station, else 1.00
β_weather	Clear 1.00 · Rain 1.25 · Thunderstorm 1.40 · Snow 1.55
Speed caps	Clear 1.00 · Rain 0.78 · Thunderstorm 0.62 · Snow 0.58

Stepped braking (seconds per 1 km/h step)

Mode	Δτ_tick
Normal	0.42 s
AI predictive (CAUTION)	0.30 s
Intermediate (DANGER)	0.16 s
AI emergency braking	0.09 s

Physical guardrail: hard minimum gap G_min = 40 m, target recovery gap 55 m — enforced even when AI assistance is off.

What-If No-AI breach time

t_breach = max(0, G_net − G_min) / V_close      (flag if < 25 s)
🤖 Machine Learning Pipeline
Targets: 3-class risk state (CLEAR / CAUTION / DANGER) and continuous risk score ∈ [0, 1]
Validation: chronological window split (70 / 15 / 15) + scenario-stratified 5-fold CV to limit temporal leakage
Tuning: GridSearchCV / Bayesian search, early stopping
Metrics: Precision, Recall, Macro F1, Brier score, RMSE, MAE, R², correlation
Preprocessing: StandardScaler (linear models), MinMaxScaler (KNN), native categorical handling (CatBoost)
📊 Results

Held-out test window, 3-class classification + continuous risk regression:

Model	Macro F1	Precision	Recall	Brier ↓	RMSE ↓	R²
CatBoost	0.9640	0.9662	0.9619	0.0281	0.1842	0.9412
XGBoost	0.9612	0.9635	0.9590	0.0294	0.1890	0.9381
LightGBM	0.9541	0.9560	0.9522	0.0332	0.2041	0.9278
Random Forest	0.9483	0.9510	0.9457	0.0390	0.2153	0.9196
Gradient Boosting	0.9320	0.9345	0.9296	0.0465	0.2480	0.8934
MLP	0.9152	0.9180	0.9125	0.0542	0.2764	0.8675
AdaBoost	0.8940	0.8975	0.8906	0.0680	0.3120	0.8312
Linear / Logistic	0.8421	0.8460	0.8383	0.0915	0.3852	0.7428
Ridge (L2)	0.8394	0.8430	0.8359	0.0928	0.3881	0.7389
Lasso (L1)	0.8310	0.8352	0.8269	0.0964	0.3960	0.7281
KNN (k=7)	0.8180	0.8225	0.8136	0.1045	0.4280	0.6824
Engineering outcomes
Component	Target	Achieved
Simulation core	≥ 4 trains, ≥ 8 blocks, 10 Hz	6 trains, 30 blocks, 10 Hz
Classifier	≥ 92% P/R/F1, Brier < 0.08	96.4% F1, Brier 0.0281
Warning lead time	45–90 s	52–88 s
XAI latency & fidelity	< 150 ms, 100% sign agreement	38–112 ms, 100%
3D rendering	60 FPS	60 FPS (Chromium)

Results are measured on simulated telemetry; they demonstrate the methodology, not real-world operational performance.

🔍 Explainability (SHAP + LIME)

Global SHAP importance (mean |φ|)

Rank	Feature	Mean |φ|
1	Time-to-Collision	0.384
2	Net track gap	0.312
3	Closing velocity	0.248
4	Weather adhesion	0.176
5	Station-throat proximity	0.142

LIME converts individual alerts into readable rules (e.g., TTC ≤ 3.0 s, Net_Gap ≤ 65 m) that mirror a controller's mental rulebook. A SHAP–LIME mirror plot cross-validates the top drivers, and explanation signs are checked against kinematic ground truth.

📋 Operator Decision Card

Example generated for a Vande Bharat vs. Freight convergence near the station throat:

Field	Recommendation
Alert	CAUTION — headway compression approaching station throat
Precedence	Grant main-line precedence to T05 (20801 Vande Bharat)
Siding hold	Hold T03 (58712 Freight) on loop track L2 for 4.2 min
What-If (300 s)	Express delay 0 min · freight delay 4.2 min · throughput preserved
Counterfactual	No-AI breach avoided (t_breach = 19.4 s)
Actions	ACCEPT DISPATCH PLAN · MODIFY HOLD TIME · RUN WHAT-IF SIMULATION
🛠️ Tech Stack
Area	Tools
ML	Python, scikit-learn, XGBoost, LightGBM, CatBoost
Explainability	SHAP, LIME
Data & plots	Pandas, NumPy, Matplotlib
3D / Frontend	HTML5, JavaScript, Babylon.js (WebGL)
Audio	Web Speech API (SpeechSynthesisUtterance)
Planned backend	FastAPI + WebSocket
🚀 Getting Started
Prerequisites
Python 3.10+
A modern Chromium-based browser (for the 3D Digital Twin)
Installation
bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
Run the Digital Twin

Open RailRaksha_FIXED.html in Chrome/Edge, or serve it locally:

bash
python -m http.server 8000
# then visit http://localhost:8000/RailRaksha_FIXED.html

Make sure the .glb 3D assets sit next to the HTML file (or update their paths). If an asset fails to load, the twin falls back to procedural geometry.

Train & evaluate models
bash
python train_models.py          # benchmark all 11 models
python explain.py               # SHAP + LIME analysis

(Adjust script names to match your repository.)

📁 Project Structure
RailRaksha/
├── RailRaksha_FIXED.html        # Babylon.js 3D Digital Twin + operator console
├── assets/                      # GLB models (Vande Bharat, WAP-7, WAG-9, LHB coaches)
├── simulation/                  # 10 Hz kinematic simulation engine
├── models/                      # ML training & evaluation
├── explainability/              # SHAP / LIME analysis
├── figures/                     # plots used in the paper
├── docs/                        # report, presentation, research paper
├── requirements.txt
└── README.md

(Update to match your actual folder layout.)


👥 Team

Students (B.Tech CSE – Data Science, The NorthCap University, Gurugram)

Sahil Mallick (23CSU271)
Saiyam Taneja (23CSU273)
Sarthak Sabharwal (23CSU284)

Faculty guidance

Dr. Nidhi Malik — Associate Professor, Dept. of CSE, NCU
Dr. Manvi Breja — Assistant Professor, Dept. of CSE, NCU

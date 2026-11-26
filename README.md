# 🚆 RailRaksha – AI-Assisted Railway Traffic Monitoring, Conflict Detection & Scheduling

**An Explainable AI-Based Railway Traffic Management System with 3D Digital Twin Simulation, Predictive Risk Classification and Human-in-the-Loop Decision Support.**

RailRaksha is an academic railway traffic monitoring and scheduling prototype developed to demonstrate how 3D simulation, Machine Learning and Explainable AI can work together to identify potential train conflicts, understand their causes and compare possible traffic recovery strategies.

The project combines an interactive 3D railway corridor, synthetic railway telemetry, multiple ML classifiers, SHAP/LIME-style explanations and a separate train-status monitoring interface.

**Institution:** The NorthCap University, Gurugram  
**Department:** Computer Science and Engineering (Data Science)  
**Academic Session:** 2026–2027

## 👨‍💻 Project Team

**Developed at The NorthCap University, Gurugram**

| Team Member | University ID |
|---|---|
| Saiyam Taneja | 23CSU273 |
| Sahil Mallick | 23CSU271 |
| Sarthak Sabharwal | 23CSU284 |

### Faculty Supervisors

- Dr. Nidhi Malik
- Dr. Manvi Breja

---

## 📌 Project Overview

Railway corridors often handle multiple trains with different speeds, priorities and operational requirements. When a leading train slows down unexpectedly, following trains may experience reduced headway, increased collision risk and cascading delays.

RailRaksha addresses this problem through a virtual railway environment where users can:

- Visualize railway traffic through an interactive 3D simulation.
- Monitor train movement, speed and separation.
- Detect potential train-following conflicts using Time-to-Collision (TTC).
- Classify traffic conditions into CLEAR, CAUTION and DANGER.
- Understand model predictions through Explainable AI.
- Compare simulated traffic recovery and scheduling decisions.
- View separately sourced third-party train-status information.

The primary objective is to make railway traffic situations more understandable, measurable and easier to analyze through an integrated decision-support interface.

## 🎯 Key Features

### 1. Interactive 3D Railway Digital Twin

- Browser-based railway simulation using Babylon.js and WebGL.
- Four-track virtual railway corridor.
- Approximately 12 km simulated corridor.
- Eight simulated train objects.
- Train movement visualization with 3D train assets.
- Camera controls and different viewing perspectives.
- Railway signals and station environments.
- Weather scenario simulation, including rain, thunderstorms and fog.

### 2. Railway Conflict Detection

The simulator monitors important traffic parameters:

- Leader train speed.
- Follower train speed.
- Net distance between trains.
- Relative closing velocity.
- Time-to-Collision (TTC).
- Weather-related safety adjustment.
- Station-throat proximity.

The system uses deterministic safety checks to demonstrate potential conflict situations and simulated braking responses.

### 3. Machine Learning-Based Risk Classification

RailRaksha implements three machine learning classifiers:

- Random Forest
- CatBoost
- XGBoost

The models classify synthetic railway telemetry into three risk categories:

| Category | Meaning |
|---|---|
| CLEAR | No conflict condition under the defined rules |
| CAUTION | Potentially developing traffic conflict |
| DANGER | High simulated conflict risk |

### 4. Explainable Artificial Intelligence (XAI)

RailRaksha integrates explainability techniques to make model predictions easier to understand.

**SHAP (SHapley Additive exPlanations)**

- Identifies the contribution of individual features to model predictions.
- Helps understand which parameters influence a risk classification.

**LIME-style Local Explanation**

- Uses local perturbations around an individual prediction.
- Builds a weighted Ridge Regression surrogate.
- Displays local feature contributions.

This makes the ML advisory layer more interpretable rather than presenting only a predicted class.

### 5. AI-Assisted Traffic Scheduling

The project includes a traffic operations and scheduling interface to examine possible traffic recovery decisions.

Key capabilities include:

- Comparing baseline and alternative traffic recovery choices.
- Simulating train holding and staggered restart strategies.
- Reviewing train priority and operational context.
- Examining potential delay propagation.
- Exploring hypothetical what-if scenarios.
- Keeping scheduling recommendations subject to human review.

### 6. Live Train Status Integration

RailRaksha includes an optional read-only integration with the RailRadar API.

Features include:

- Train-status lookup.
- Route and station metadata.
- Reported delay information.
- Manual refresh functionality.
- API request quota tracking.
- SQLite-based response caching.
- Snapshot-based status history.

External train-status information is kept separate from the simulated railway movement. It is not treated as verified train GPS or signalling information.

---

## 🏗️ System Architecture

RailRaksha follows a layered architecture consisting of a frontend simulation, backend services, synthetic data generation, ML inference and an optional external status provider.

### Architecture Workflow

```text
                 RAILRAKSHA SYSTEM
                         |
          +--------------+--------------+
          |                             |
     FRONTEND LAYER                BACKEND LAYER
          |                             |
   HTML / CSS / JS                  Python
          |                             |
      Babylon.js                    FastAPI
          |                             |
   3D Railway Scene             REST API Services
          |                             |
   Train Monitoring          +----------+----------+
          |                  |                     |
   Conflict Detection    Synthetic Data       ML Models
          |                  |                     |
   TTC & Gap Checks       Generation         RF / CatBoost
          |                                     / XGBoost
          |                                         |
          |                                    XAI ENGINE
          |                                      SHAP
          |                                   LIME-style
          |                                         |
          +----------------+------------------------+
                           |
                    Decision Support
                           |
                     Human Review

             EXTERNAL STATUS LAYER
                        |
                    RailRadar
                        |
                  SQLite Cache
                        |
               Read-Only Status Data
```

### Technology Responsibilities

| Component | Technology | Responsibility |
|---|---|---|
| Frontend | HTML, CSS, JavaScript | User interface and controls |
| 3D Engine | Babylon.js, WebGL | Railway visualization |
| 3D Assets | GLB | Train models and objects |
| Backend | Python, FastAPI | API and model services |
| Data Processing | Pandas, NumPy | Synthetic telemetry |
| Machine Learning | Scikit-learn | Random Forest |
| Boosting | CatBoost, XGBoost | Risk classification |
| Explainability | SHAP | Feature attribution |
| Local Explanation | Ridge Regression | LIME-style explanations |
| Database | SQLite | Status response caching |
| External API | RailRadar | Read-only train-status information |

---

## 📊 Synthetic Dataset & Data Generation

One of the major challenges in railway safety research is the limited availability of publicly accessible, verified railway collision and near-miss telemetry.

To address this limitation, RailRaksha implements a reproducible synthetic railway telemetry generation pipeline.

The dataset is generated using controlled railway traffic scenarios and predefined physical risk conditions.

### Dataset Statistics

| Parameter | Value |
|---|---:|
| Total scenarios | 36 |
| Frames per scenario | 180 |
| Total synthetic records | 6,480 |
| Training records | 3,780 |
| Validation records | 1,260 |
| Testing records | 1,440 |
| Risk classes | 3 |
| ML features | 10 |

### Dataset Splitting

The dataset is divided by complete scenario groups instead of randomly splitting individual frames.

| Subset | Scenarios | Records |
|---|---:|---:|
| Training | 21 | 3,780 |
| Validation | 7 | 1,260 |
| Testing | 8 | 1,440 |

This prevents frames from the same generated scenario from appearing in multiple subsets.

### ML Feature Engineering

The synthetic telemetry dataset contains ten features:

| Feature | Description |
|---|---|
| leader_speed_kmh | Speed of the leading train |
| follower_speed_kmh | Speed of the following train |
| closing_velocity_mps | Relative closing speed |
| net_gap_m | Distance between trains |
| ttc_s | Time-to-Collision |
| distance_station_throat_m | Distance from station throat |
| weather_safety_multiplier | Environmental adjustment factor |
| priority | Simulated train priority |
| block_occupancy | Simulated block occupancy |
| hold_duration_s | Train holding duration |

### Risk Label Generation

The dataset uses predefined rules to generate three risk labels.

Let:

- Gap = Net distance between trains.
- TTC = Time-to-Collision.
- F = Weather and station adjustment factor.

The synthetic classification conditions are:

**DANGER**
- Gap ≤ 40 metres OR TTC ≤ 3 × F.

**CAUTION**
- Gap ≤ 65 metres OR TTC ≤ 7 × F, provided the DANGER condition is not satisfied.

**CLEAR**
- Neither DANGER nor CAUTION condition is satisfied.

These thresholds are experimental simulation rules, not official railway safety standards.

---

## 🧠 Machine Learning Methodology

Three supervised machine learning algorithms are trained and compared using the generated synthetic telemetry dataset.

### 1. Random Forest

Random Forest is used as an ensemble baseline for classifying railway traffic risk.

It combines multiple decision trees to classify observations into CLEAR, CAUTION and DANGER.

### 2. CatBoost

CatBoost is implemented as a gradient-boosting classifier.

Configuration used:
- Iterations: 180
- Depth: 6

### 3. XGBoost

XGBoost is implemented to capture nonlinear relationships between railway traffic features.

Configuration used:
- Estimators: 150
- Maximum Depth: 5
- Learning Rate: 0.07
- Subsample: 0.9

### Model Training Pipeline

1. Generate synthetic railway scenarios.
2. Extract and prepare ten telemetry features.
3. Generate risk labels using predefined rules.
4. Divide the dataset by scenario groups.
5. Train Random Forest, CatBoost and XGBoost.
6. Evaluate the models on held-out scenarios.
7. Generate predictions and model explanations.
8. Compare classification metrics.

---

## 📈 Model Performance & Evaluation

The models are evaluated using:

- Accuracy
- Macro F1-score
- Confusion Matrix
- DANGER-class false negatives
- DANGER-class false positives

### Held-Out Synthetic Test Results

| Model | Accuracy | Macro F1 | Missed DANGER |
|---|---:|---:|---:|
| Random Forest | 99.51% | 98.27% | 1 |
| CatBoost | 99.44% | 97.97% | 1 |
| XGBoost | 99.58% | 98.59% | 0 |
| Exact Target Rule | 100% | 100% | 0 |

<sub>Results are from the final project report's synthetic held-out test evaluation.</sub>

### Key Observations

- XGBoost achieved the highest recorded test accuracy and Macro F1-score among the three ML classifiers.
- Random Forest and CatBoost also demonstrated high agreement with the generated risk labels.
- The exact target rule achieved 100% because it is the rule used to generate the labels.

These metrics measure how well the models reproduce synthetic classification rules. They do not establish real-world accident prediction accuracy or railway safety improvements.

---

## ⚙️ Core Mathematical Concepts

### 1. Relative Closing Velocity

The relative closing velocity is calculated as:

\[
V_c = \frac{V_f - V_l}{3.6}
\]

Where:

- \(V_f\) = Follower speed in km/h.
- \(V_l\) = Leader speed in km/h.
- \(V_c\) = Relative closing velocity in m/s.

### 2. Time-to-Collision (TTC)

\[
TTC = \frac{\text{Net Gap}}{\text{Closing Velocity}}
\]

TTC represents the estimated time before two following trains reach the same position under the simplified constant-relative-speed assumption.

If the closing velocity is zero or negative, the following train is not closing on the leading train under this calculation.

### 3. Risk Classification

The TTC and net-gap values are evaluated against predefined thresholds and an environmental adjustment factor to determine the synthetic risk category.

---

## 🖥️ Application Modules

RailRaksha organizes its functionality into multiple operational interfaces.

| Module | Functionality |
|---|---|
| Overview | System overview and traffic information |
| Train Monitor | Train movement and telemetry monitoring |
| Conflict Centre | Conflict identification and risk analysis |
| AI Dispatch | Traffic planning and recovery decisions |
| Digital Twin | Interactive 3D railway environment |
| Assistant | AI-assisted interaction |
| Tools | Supporting system utilities |
| Data Studio | External status and data management |

```text
RailRaksha-project/
│
├── RailRaksha_SIH25022_RESEARCH_V2.html
├── RailRaksha_Timetable_Operations_Dashboard.html
│
├── railraksha_data_layer.js
├── railraksha_data_studio.js
├── railraksha_live_panel.js
│
├── backend/
│   ├── app.py
│   ├── generate_data.py
│   ├── train.py
│   └── railway_live.py
│
├── data/
│   ├── exports/
│   │   └── synthetic_telemetry.csv
│   │
│   ├── scenarios/
│   │   └── catalog.json
│   │
│   └── models/
│       ├── random_forest.joblib
│       ├── catboost.joblib
│       ├── xgboost.joblib
│       └── evaluation.json
│
├── assets/
│   └── trains/
│       └── GLB train models
│
├── tests/
│   ├── test_pipeline.py
│   ├── test_railway_live.py
│   └── test_budget_and_fleet.py
│
├── requirements.txt
└── README.md
```

---

## 🔬 Research Contribution

RailRaksha explores the integration of multiple technologies in a single railway traffic decision-support prototype.

Its major contributions include:

1. **Interactive Railway Simulation:** A 3D railway environment for observing train movement and conflict scenarios.

2. **Synthetic Telemetry Generation:** A reproducible dataset generation pipeline for controlled railway traffic experiments.

3. **Multi-Model Comparison:** Evaluation of Random Forest, CatBoost and XGBoost for three-class risk classification.

4. **Explainable AI:** Integration of SHAP and LIME-style local explanations to understand model predictions.

5. **Traffic Decision Support:** A human-reviewed interface for comparing simulated traffic recovery strategies.

6. **Data Provenance:** Separation of simulated railway states, synthetic ML outputs and third-party reported train-status information.

---

## 🚀 Future Scope

- Integration of independently verified railway operational datasets.
- Evaluation on real-world train movement and conflict records.
- Advanced railway timetable optimization algorithms.
- Reinforcement Learning for traffic recovery planning.
- More realistic braking-distance and train-dynamics simulation.
- Integration of validated railway infrastructure geometry.
- Improved uncertainty estimation and probability calibration.
- Advanced multi-train traffic prediction.
- Stronger backend security and deployment architecture.

---





## 🔗 Project Repository

[GitHub – RailRaksha](https://github.com/SaiyamTaneja/RailRaksha-project)

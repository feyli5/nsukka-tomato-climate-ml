🍅 Nsukka Tomato Climate Resilience & AI Extension Evaluator

An end-to-end AgriTech Machine Learning and AI Evaluation application built from primary agricultural economics field research across Nsukka Local Government Area, Enugu State, Nigeria (Okpe, 2025 — University of Nigeria, Nsukka).

📌 Overview

Smallholder tomato farmers in Nsukka LGA operate largely under rain-fed conditions and face severe climate variability, post-harvest spoilage, and extension service deficits. This project digitizes empirical field survey findings across 80 tomato farmers in Ede-Oballa, Lejja, Opi, and Nsukka Town into an interactive decision-support and AI evaluation pipeline:
1. Statistical Survey Calibration: Reconstructs realistic farmer socioeconomic distributions, adoption patterns (15 climate strategies), and 4-point Likert constraint scores matching empirical field survey statistics.
2. PyTorch vs. Random Forest Benchmark: Evaluates a regularized PyTorch MLP (76.2% 5-fold CV accuracy) against a Random Forest Classifier (0.841 ROC-AUC) to predict high climate-resilience adoption.
3. Grounded AI Extension Officer + Evaluation Rubric: Generates localized agronomy guidance tailored to farmer constraints (such as cultural barriers and limited extension agent access) and audits every output with a deterministic rubric checker for local grounding and zero unrealistic CAPEX hallucinations.

📊 Key Empirical Findings (Nsukka LGA)

• Top Adopted Strategies: Reforestation (73.8%), Cover Cropping (57.5%), Afforestation (56.3%), Nitrogen-Rich Crops (56.3%), Organic Farming (55.0%), and Irrigation (51.2%).
• Primary Adoption Barriers (4-Point Likert Mean): Cultural & traditional beliefs (3.45), lack of extension agents (2.77), educational training gaps (2.72), and complexity of adaptation (2.60).

🛠️ Tech Stack

• Modeling & Data: Python, PyTorch, scikit-learn, Pandas, NumPy
• Deployment & UI: Streamlit Community Cloud

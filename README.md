# Generative AI for Big Data Analytics-enabled Quality Control

## 📌 Project Overview

This project implements an end-to-end Big Data Analytics framework for RFID-enabled smart manufacturing. It addresses the "5V" challenges of industrial data (Volume, Velocity, Variety, Verification, Value) by combining robust data engineering algorithms with Generative AI interpretation.

**Key Features:**

* **O(N) Data Cleansing:** Implements a Hash Map-based logical deduplication algorithm to handle high-velocity RFID streams.
* **Interaction Mining:** Uses Sparse Matrix techniques to identify "Deadly Combinations" of Workers, Machines, and Processes.
* **Root Cause Analysis:** Trains a Decision Tree Classifier (Gini Impurity) to extract interpretable failure rules.
* **GenAI Reporting:** Integrates Gemini 2.5 Pro as a presentation layer to synthesize technical insights into managerial reports.

## 🛠️ Technology Stack

* **Language:** Python 3.9+
* **Data Manipulation:** Pandas, NumPy (Hash Map & Sparse Matrix logic)
* **Machine Learning:** Scikit-learn (Decision Tree, Rule Extraction)
* **Visualization:** Matplotlib, Seaborn
* **GenAI:** Gemini 2.5 Pro API (Concept)

## 📂 Project Structure

* `src/`: Contains the core source code for data cleaning and analysis.
* `output/`: Contains generated charts, heatmaps, and decision tree visualizations.

## 🚀 How to Run

1. Install dependencies: `pip install -r requirements.txt`
2. Run data cleaning: `python src/clean_rfid_data.py`
3. Perform analysis: `python src/qc_comprehensive_analysis.py`

---

**Note:** This repository serves as the supplementary material for the course "Data Structures and Algorithms" (IMSE3158).


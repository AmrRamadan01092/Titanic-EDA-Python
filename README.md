# 🚢 Titanic Exploratory Data Analysis (Python)

An end-to-end **Exploratory Data Analysis (EDA)** project on the Titanic dataset (`titanic.csv`) built with **Python**, **Pandas**, **NumPy**, and **Matplotlib**.

## 🛠️ Tools & Stack
- **Language:** Python 3
- **Data Manipulation & Stats:** Pandas, NumPy
- **Data Visualization:** Matplotlib
- **Documentation:** PDF Report (`Titanic Exploratory Data Analysis Report.pdf`)

## 📋 Workflow & Steps Covered
- 📥 **Data Loading & Inspection:** Loaded `titanic.csv` (891 rows, 12 columns) and inspected data types and structure.
- 🧹 **Data Cleaning:** Checked duplicates (0 found), imputed missing `Age` values with the median (`28.0`) and `Embarked` with the mode (`S`), and dropped `Cabin` due to high missingness → final shape `(891, 11)`.
- 📊 **Descriptive Statistics:** Computed summary metrics and analyzed survival rates across demographics and ticket classes.
- 🔗 **Correlation Analysis:** Evaluated feature correlations against `Survived` (including encoded `Sex_num`).
- 📈 **Visualizations (5 Charts):** Survival Count, Survival Rate by Sex, Survival Rate by Passenger Class, Age Distribution, and Correlation Matrix Heatmap.
- 💡 **Insights & Recommendations:** Extracted key patterns, anomalies, and predictive/operational recommendations in the attached PDF report.

## 🔍 Key Findings
- 🎯 **Overall Survival Rate:** `38.38%`
- 🚻 **By Sex:** `74.20%` for females vs. `18.89%` for males (`Sex_num` correlation: `+0.54`)
- 🎟️ **By Passenger Class:** `62.96%` (1st Class), `47.28%` (2nd Class), and `24.24%` (3rd Class) (`Pclass` correlation: `-0.34`)
- 💰 **Fare & Outliers:** Ticket fare shows a positive correlation with survival (`+0.26`) with notable high-fare outliers up to `512.33`.

## 📂 Repository Contents
- `titanic_eda.py` — Complete Python script for cleaning, EDA, correlation, and Matplotlib charts.
- `titanic.csv` — Source dataset.
- `Titanic Exploratory Data Analysis Report.pdf` — Full English analytical report with summary, insights, and recommendations.

---
✍️ **Author:** Amr Abdel Majeed Abdullah Ramadan

# ⚡ NeurAcademia — AI Student Performance Predictor

An AI-powered machine learning system that predicts student academic performance based on study habits, sleep patterns, past scores, and extracurricular activities. Built with **Streamlit**, **Scikit-learn**, and **Plotly** for interactive, real-time predictions.

---

## 🎯 Features

- **6 ML Models** — Linear Regression, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting
- **Cross-Validation** — 5-fold CV for reliable model evaluation
- **Feature Importance** — Visual analysis of which factors impact performance most
- **Interactive Charts** — Plotly-powered correlation heatmaps, scatter plots, violin plots, and more
- **Real-time Predictions** — Input student data and get instant score predictions with grade classification
- **PDF Reports** — Download detailed prediction reports with personalized recommendations
- **Cyberpunk UI** — Dark neon glassmorphism theme with 3D hover effects and animations

---

## 📊 Dataset

The project uses the **Student Performance Dataset** with 10,000 records and 6 features:

| Feature | Type | Description |
|---------|------|-------------|
| Hours Studied | Integer | Daily study hours (0-10) |
| Previous Scores | Integer | Past exam scores (0-100) |
| Extracurricular Activities | String | Yes / No |
| Sleep Hours | Integer | Daily sleep hours (4-10) |
| Sample Question Papers Practiced | Integer | Number of practice papers |
| **Performance Index** | Float | **Target variable** (0-100) |

---

## 🛠️ Tech Stack

- **Python 3.x**
- **Streamlit** — Web application framework
- **Scikit-learn** — Machine learning algorithms
- **Plotly** — Interactive visualizations
- **Pandas & NumPy** — Data processing
- **ReportLab** — PDF report generation

---

## 🚀 Getting Started

### Prerequisites

Make sure you have **Python 3.8+** installed.

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/neuracademia.git
   cd neuracademia
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the app:**
   ```bash
   streamlit run ai_project.py
   ```

4. Open your browser and go to `http://localhost:8501`

---

## 📸 Pages

### 🏠 Home
Dataset overview with key metrics, data preview, and performance distribution chart.

### 📊 Explore Data
Deep dive analytics including correlation heatmap, feature distributions, scatter plots, pair plots, and violin plots.

### 🤖 Train Models
Train all 6 ML models with one click. Compare R² scores, RMSE, MAE, cross-validation results, view actual vs predicted plots, residual analysis, and feature importance.

### 🎯 Predict
Enter student details and get instant predictions with grade classification, personalized recommendations, and downloadable PDF reports.

### ℹ️ About
Project overview, tech stack, and goals.

---

## 📈 Model Performance

| Model | R² Score | Description |
|-------|----------|-------------|
| Linear Regression | ~0.94 | Baseline model |
| Ridge Regression | ~0.94 | L2 regularized |
| Lasso Regression | ~0.94 | L1 regularized |
| Decision Tree | ~0.95 | Non-linear patterns |
| Random Forest | ~0.97 | Ensemble bagging |
| **Gradient Boosting** | **~0.98** | **Best accuracy** |

---

## 🌐 Deployment

This app is deployed on **Streamlit Community Cloud**:

🔗 **Live Demo**: [Coming Soon]

---

## 📄 License

This project is for educational purposes.

---

> Built with ⚡ by NeurAcademia

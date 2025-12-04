# Credit Risk A/B Testing Framework

A machine learning-powered A/B testing framework for optimizing loan approval strategies, balancing customer acquisition with default risk management.

## 🎯 Project Overview

This project analyzes 50,000+ loan applications to build a credit risk model and tests different approval strategies through A/B testing. The goal is to quantify trade-offs between approval rates, default rates, and revenue potential to enable data-driven decision-making.

## 📊 Key Results

### Model Performance
- **Accuracy:** 69.3%
- **ROC-AUC Score:** 0.701
- **Dataset:** 50,000+ loans from Lending Club

### A/B Testing Results

**Conservative Strategy (Threshold: 0.40)**
- Approval Rate: 46.3%
- Default Rate: 6.5%
- Best for: Established companies prioritizing portfolio quality

**Growth Strategy (Threshold: 0.50)**
- Approval Rate: 67.5%
- Default Rate: 8.6%
- Best for: Growth-stage companies prioritizing market share

**Key Insight:** Growing approval by 46% increases defaults by 32%, but generates $3.6M more revenue. The trade-off is statistically significant (p < 0.05).

## 🚀 Features

- **Credit Risk Model:** Random Forest classifier with 69% accuracy
- **A/B Testing Framework:** Compare multiple approval strategies
- **Interactive Dashboard:** Streamlit app for visualizing results
- **Statistical Analysis:** Chi-square tests for significance
- **Comprehensive Visualizations:** Risk distribution, trade-off curves, sensitivity analysis

## 🛠️ Tech Stack

- **Python 3.10**
- **Machine Learning:** scikit-learn, pandas, numpy
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Dashboard:** Streamlit
- **Statistical Analysis:** SciPy

## 📁 Project Structure
```
├── 01_data_prep.py          # Data cleaning and preprocessing
├── 02_train_model.py         # Train Random Forest model
├── 03_ab_testing.py          # Run A/B tests and generate visualizations
├── dashboard.py              # Interactive Streamlit dashboard
├── requirements.txt          # Python dependencies
└── README.md
```

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.10+
- Conda (recommended) or pip

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/credit-risk-ab-testing.git
cd credit-risk-ab-testing
```

2. **Create virtual environment**
```bash
# Using Conda (recommended)
conda create -n credit-risk python=3.10 -y
conda activate credit-risk

# OR using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Download dataset**
- Get Lending Club dataset from [Kaggle](https://www.kaggle.com/datasets/ethon0426/lending-club-20072020q1)
- Place `accepted_2007_to_2018Q4.csv.gz` in project root

## 🎮 Usage

### Run Complete Pipeline
```bash
# Step 1: Prepare data
python 01_data_prep.py

# Step 2: Train model
python 02_train_model.py

# Step 3: Run A/B tests
python 03_ab_testing.py

# Step 4: Launch dashboard
streamlit run dashboard.py
```

### View Results

After running the scripts, you'll get:
- Model performance metrics
- A/B test comparison charts
- Interactive dashboard at `http://localhost:8501`

## 📈 Visualizations

The project generates several visualizations:
- Risk-Approval Trade-off Curve
- Default Probability Distribution
- Financial Impact Comparison
- Threshold Sensitivity Analysis

## 💡 Key Insights

1. **No Universal Solution:** The "best" strategy depends on company stage, risk appetite, and competitive dynamics
2. **Quantified Trade-offs:** Growing approval by 46% increases defaults by 32%
3. **Statistical Rigor:** All results tested for significance (p < 0.05)
4. **Decision Framework:** Enables product teams to choose strategies based on business context

## 🎓 Learning Outcomes

This project demonstrates:
- End-to-end ML pipeline (data prep → modeling → evaluation)
- A/B testing methodology for product decisions
- Statistical analysis and hypothesis testing
- Trade-off analysis and decision frameworks
- Data visualization and dashboard development

## 📝 Future Enhancements

- [ ] Add more sophisticated models (XGBoost, LightGBM)
- [ ] Incorporate profit optimization directly into model training
- [ ] Multi-armed bandit testing for dynamic threshold adjustment
- [ ] Real-time API for loan approval predictions

## 👤 Author

**Rohith Majji**
- LinkedIn: [linkedin.com/in/rohith-majji-008563289](https://linkedin.com/in/rohith-majji-008563289)
- GitHub: [@majjirohith](https://github.com/majjirohith)
- Email: majjirohith@gmail.com

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- Dataset: Lending Club (via Kaggle)
- Inspired by real-world credit risk management challenges in fintech
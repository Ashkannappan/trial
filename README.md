# Chance of Admission Prediction

![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange)
![Pandas](https://img.shields.io/badge/pandas-1.3%2B-yellow)
![License](https://img.shields.io/badge/license-MIT-green)

A Machine Learning pipeline that predicts the likelihood of graduate admission based on various academic and extracurricular criteria.

## 📌 Project Overview
The **Chance of Admission Prediction** model uses a Random Forest Regressor to estimate the probability of getting accepted into a Master's program. By analyzing standardized test scores (GRE, TOEFL), university ratings, statement of purpose (SOP) strength, letter of recommendation (LOR) strength, undergraduate GPA, and research experience, it provides a realistic acceptance probability.

## 🗂️ Project Structure
```
Chance_Of_Admission/
├── assets/                    # Generated visualizations
│   ├── cgpa_histogram.png
│   ├── correlation_matrix.png
│   └── feature_importance.png
├── data/                      # Dataset folder
│   └── Admission_Predict.csv
├── models/                    # Trained machine learning models
│   └── admission_model.pkl
├── src/                       # Source code
│   ├── train.py               # Script to train and save the model
│   └── predict.py             # Script for inference
├── requirements.txt           # Python dependencies
├── .gitignore                 # Ignored files
└── README.md                  # Project documentation
```

## 📊 Dataset Description
The dataset contains the following parameters:
- **GRE Score**: (out of 340)
- **TOEFL Score**: (out of 120)
- **University Rating**: (out of 5)
- **Statement of Purpose (SOP)**: Strength (out of 5)
- **Letter of Recommendation (LOR)**: Strength (out of 5)
- **Undergraduate GPA (CGPA)**: (out of 10)
- **Research Experience**: (0 = No, 1 = Yes)
- **Chance of Admit**: Target Variable (ranges from 0.0 to 1.0)

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/KannappanS2005/Chance_Of_Admission.git
cd Chance_Of_Admission
```

### 2. Install Dependencies
Make sure you have Python 3.8+ installed. Install the required libraries via:
```bash
pip install -r requirements.txt
```

### 3. Model Training
To retrain the Random Forest model and generate the evaluation metrics & plots:
```bash
python src/train.py
```
*This will evaluate the model, save the `.pkl` artifact into the `models/` folder, and save data visualizations in the `assets/` folder.*

### 4. Make a Prediction
Use the inference script to predict the admission chance for a new applicant profile via command-line arguments:
```bash
python src/predict.py --gre 320 --toefl 110 --rating 4 --sop 4.5 --lor 4.5 --cgpa 9.0 --research 1
```

**Expected Output:**
```
Predicted Chance of Admission: 0.83 (83%)
```

## 📈 Data Insights
Some visual insights generated during training:

### Correlation Matrix
Provides insight into which features most strongly correlate with admission chances (e.g., CGPA and GRE Score).
![Correlation Matrix](assets/correlation_matrix.png)

### Feature Importance
Highlights the most predictive attributes used by the Random Forest model.
![Feature Importance](assets/feature_importance.png)

## 👨‍💻 Author
**Kannappan**
- GitHub: [@KannappanS2005](https://github.com/KannappanS2005)

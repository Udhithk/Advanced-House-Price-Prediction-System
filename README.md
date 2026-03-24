# 🏠 Advanced House Price Prediction System

## 📌 Overview

This project is an end-to-end machine learning system that predicts house prices using advanced regression techniques. It demonstrates the complete ML workflow including data preprocessing, feature engineering, model training, hyperparameter tuning, and deployment using a web application.

---

## 🚀 Features

* End-to-end machine learning pipeline using Scikit-learn
* Feature engineering (house age, location-based features)
* Log transformation to handle skewed target variable
* Advanced model training using XGBoost
* Hyperparameter tuning using GridSearchCV
* Outlier removal for improved performance
* Interactive web application using Streamlit

---

## 🧠 Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* XGBoost
* Streamlit

---

## 📊 Model Performance

* Achieved strong R² score after optimization
* Improved performance using feature engineering and tuning

---

## 📁 Project Structure

```
house-price-advanced/
│
├── app.py
├── data/
│   └── data.csv
├── models/
│   └── pipeline.pkl
├── src/
│   ├── train.py
│   ├── predict.py
│   └── __init__.py
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the repository

```
git clone <your-repo-link>
cd house-price-advanced
```

### 2️⃣ Create virtual environment

```
python -m venv venv
venv\Scripts\activate
```

### 3️⃣ Install dependencies

```
pip install -r requirements.txt
```

---

## ▶️ How to Run

### Step 1: Train the model

```
python src/train.py
```

### Step 2: Run the web app

```
streamlit run app.py
```

---

## 📸 Usage

* Enter house details such as bedrooms, bathrooms, area, and location
* Click on **Predict Price**
* The model outputs the estimated house price

---

## 🎯 Key Highlights

* Built a production-ready ML pipeline
* Applied feature engineering and data preprocessing techniques
* Improved model accuracy using log transformation and tuning
* Developed an interactive UI for real-time predictions

---

## 📌 Future Improvements

* Deploy the model on cloud platforms (Render/AWS)
* Add more advanced features for better accuracy
* Integrate database support
* Improve UI/UX

---

## 👨‍💻 Author

* Udhith

---

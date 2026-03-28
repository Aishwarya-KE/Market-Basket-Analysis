# Market-Basket-Analysis
# 🛒 Market Basket Analysis & Recommendation System

## 📌 Overview

This project is an AI-powered Market Basket Analysis system that identifies relationships between products using association rule mining. It helps predict which items are likely to be purchased together, enabling smarter business decisions and personalized recommendations.

---

## 🚀 Features

* 🔍 Product-to-product recommendation system
* 📊 Association rule mining using Apriori algorithm
* 🎛️ Interactive sliders for support & confidence tuning
* 🧠 Intelligent recommendations based on real transaction data
* 📈 Dynamic results with explainable insights

---

## 🛠️ Tech Stack

* Python
* Pandas
* MLxtend
* Streamlit

---

## 📂 Project Structure

```
Market_Basket_Project/
│── app.py                  # Streamlit UI
│── mba_project.py          # Core logic (Apriori & rules)
│── requirements.txt        # Dependencies
│── README.md               # Project documentation
```

---

## ▶️ How to Run Locally

### 1. Clone the repository

```
git clone https://github.com/Aishwarya-KE/Market-Basket-Analysis.git
cd Market-Basket-Analysis
```

### 2. Install dependencies

```
pip install -r requirements.txt
```

### 3. Run the application

```
streamlit run app.py
```

---

## 📊 How It Works

* Processes transaction dataset
* Applies Apriori algorithm to find frequent itemsets
* Generates association rules based on support, confidence, and lift
* Displays recommendations based on selected products

---

## 💡 Example

👉 Input: `Milk`
👉 Output: `Bread, Butter`

---

## 📈 Future Enhancements

* Multi-product recommendation system
* Real-time data integration
* Advanced visualization dashboards
* Deployment on cloud (Streamlit/Render)

---

## 👨‍💻 Author

Aishwarya K E

---

## ⭐ Acknowledgment

This project demonstrates practical implementation of data mining techniques for real-world retail analytics.

---

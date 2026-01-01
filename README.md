# 🎭 Emotion Detection from Text using NLP

This project is an end-to-end **Emotion Detection System** that classifies human emotions from text using classical Natural Language Processing (NLP) techniques and Machine Learning models.

The final model is deployed as an **interactive web application** using Streamlit with **Dark / Light mode support**.

---

## 🚀 Features

- Text-based emotion classification
- NLP preprocessing (cleaning, stopword removal, tokenization)
- TF-IDF feature extraction
- Support Vector Machine (SVM) classifier
- Interactive Streamlit UI
- Dark / Light mode toggle
- Emoji-based emotion output

---

## 🧠 Emotions Supported

- Anger 😡  
- Fear 😨  
- Joy 😄  
- Sadness 😢  
- Surprise 😲  
- Love ❤️  

---

## 🛠️ Tech Stack

- **Python**
- **NLTK** – text preprocessing
- **Scikit-learn** – ML models
- **TF-IDF Vectorizer**
- **Support Vector Machine (SVM)**
- **Streamlit** – web UI

---

## 📊 Model Performance

- Compared multiple models:
  - Naive Bayes (Bag of Words)
  - Logistic Regression (TF-IDF)
  - Support Vector Machine (TF-IDF)
- **SVM + TF-IDF** achieved the best performance
- Evaluation done using:
  - Accuracy score
  - Classification report
  - Confusion matrix

---

## 📁 Project Structure

NLP/
│
├── app.py # Streamlit application
├── notebook.ipynb # Training & experimentation
├── train.txt # Dataset
├── svm_emotion_model.pkl # Trained SVM model
├── tfidf_vectorizer.pkl # TF-IDF vectorizer
├── requirements.txt
└── README.md


## ▶️ How to Run the Project

### 1️⃣ Create & activate virtual environment (optional but recommended)
```bash
python -m venv myenv
myenv\Scripts\activate

2️⃣ Install dependencies
pip install -r requirements.txt

3️⃣ Run Streamlit app
streamlit run app.py

The app will open automatically in your browser.
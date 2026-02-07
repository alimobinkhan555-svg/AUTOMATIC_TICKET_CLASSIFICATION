# Automatic Ticket Classification

This project implements an Automatic Ticket Classification system using Natural Language Processing (NLP) and Machine Learning techniques. It classifies customer service tickets into predefined categories such as credit card, loan, account, etc., based on the complaint text.

The project follows a complete NLP pipeline: data preprocessing, feature extraction using TF-IDF, topic modeling using NMF, and supervised classification.

---

## Problem Statement
Customer service departments receive thousands of complaint tickets daily. Manually reading and categorizing these tickets is time-consuming and error-prone. This project automates the classification of tickets to improve efficiency and response time.

---

## Approach
1. Text Preprocessing  
   - Lowercasing  
   - Removing punctuation  
   - Stopword removal  
   - Lemmatization  

2. Feature Extraction  
   - TF-IDF (Term Frequency–Inverse Document Frequency)

3. Topic Modeling  
   - Non-negative Matrix Factorization (NMF) to discover latent topics in complaints

4. Supervised Learning  
   - Logistic Regression classifier trained on TF-IDF features

5. Evaluation  
   - Accuracy score  
   - Classification report (precision, recall, F1-score)

---

## Project Structure
automatic-ticket-classification/
│
├── data/
│   └── complaints.csv
│
├── notebooks/
│   └── Automatic_Ticket_Classification.ipynb
│
├── src/
│   ├── train_model.py
│   └── predict.py
│
├── README.md
├── requirements.txt
└── .gitignore

---

## Requirements
- Python 3.8+
- Libraries listed in requirements.txt

Install dependencies using:
pip install -r requirements.txt

---

## How to Run

1. Train and evaluate the model:
python src/train_model.py

This will:
- Load the dataset  
- Clean the text  
- Train the classifier  
- Print accuracy and classification report  

2. Predict category for new tickets:
python src/predict.py

Enter a complaint such as:
My credit card was charged twice

Output:
Predicted Category: credit_card

---

## Dataset
The dataset contains customer complaint texts and their corresponding categories.

Typical columns:
- complaint – text of the ticket  
- category – label of the complaint  

---

## Technologies Used
- Python  
- Pandas  
- Scikit-learn  
- NLTK  
- Matplotlib  
- Seaborn  

---

## Use Case
- Automating customer support ticket routing  
- Reducing manual workload  
- Improving response time in financial institutions  

---

## Notes
- This project trains the model in memory and does not persist it to disk.
- The notebook version (.ipynb) contains exploratory analysis and visualizations.
- The src folder contains script-based implementation for reproducibility.

---

## Author
Ali Mobin Khan

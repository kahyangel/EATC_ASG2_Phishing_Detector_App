# Phishing URL Detector
A Streamlit machine-learning application that analyses the structural characteristics of a URL and estimates whether it is legitimate or potentially phishing.

## Project Overview

Phishing websites often imitate trusted services to trick users into revealing passwords, banking details, or other personal information. This project uses a trained Random Forest classifier to analyse URL-based features, such as URL length, punctuation counts, redirection patterns, and special characters.

Users can paste a URL into the Streamlit web application and receive:

- A phishing or legitimate prediction
- Prediction confidence
- Phishing probability
- Low, Medium, or High risk level
- Suspicious URL characteristics
- Recommended safety actions
- The extracted features used by the model

## Problem Statement

Users may accidentally visit phishing websites that imitate legitimate services and steal sensitive information. A simple detection tool can help users assess a URL before interacting with the website.

## Proposed Solution

The solution consists of two main components:

1. **Machine-learning notebook** — loads the dataset, performs exploratory data analysis, trains and evaluates the model, and saves the trained model.

2. **Streamlit web application** — loads the saved model and analyses URLs entered by users.

## Key Features

- **URL Analysis:** Allows users to enter a URL for analysis.
- **Phishing Detection:** Classifies the URL as legitimate or phishing.
- **Risk Assessment:** Displays the predicted phishing probability and risk level.
- **Result Explanation:** Shows suspicious structural characteristics detected in the URL.
- **Safety Guidance:** Provides recommended actions based on the assessed risk.
- **Input Validation:** Rejects empty or invalid inputs that do not begin with `http://` or `https://`.

## Technologies Used

- **Python:** Main programming language
- **Streamlit:** Web application interface
- **Pandas:** Dataset handling and feature preparation
- **NumPy:** Numerical operations
- **Scikit-learn:** Model training, prediction, and evaluation
- **Random Forest:** Classification model
- **Matplotlib:** Exploratory data analysis and evaluation charts
- **Joblib:** Saving and loading the trained model
- **Google Colab:** Notebook development and model training
- **GitHub:** Source-code and deployment-file hosting
- **Streamlit Community Cloud:** Cloud deployment

## Dataset

The project uses `web-page-phishing.csv`, which contains numeric URL characteristics and a binary target column named `phishing`.

- `0` represents a legitimate URL.
- `1` represents a phishing URL.

Examples of input features include:

- URL length
- Number of dots
- Number of hyphens
- Number of slashes
- Number of question marks
- Number of `@` symbols
- Number of percentage signs
- Number of redirection patterns

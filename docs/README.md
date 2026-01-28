# Project Documentation  
## AI-Powered Customer Feedback Sentiment Analyzer

This document provides a detailed overview of the implementation, methodology, and results of the **AI-Powered Customer Feedback Sentiment Analyzer** project.

The project focuses on applying Natural Language Processing (NLP) and Machine Learning techniques to automatically classify customer reviews into **positive**, **neutral**, and **negative** sentiments.



## 1. Problem Statement

Customer reviews contain valuable insights about product quality and user satisfaction. However, manually analyzing large volumes of textual feedback is time-consuming and inefficient.

The objective of this project is to:
Automatically analyze customer reviews
Classify sentiment into three categories
Compare different machine learning models
Provide interpretable and visual results



## 2. Dataset Description

The dataset used in this project is B2W-Reviews01.csv, which contains real customer reviews.

### Main Columns:
**overall_rating**: Numerical rating given by the customer (1–5)
**review_text**: Textual review written by the customer

### Sentiment Labeling Strategy:
Ratings **1–2** → Negative  
Rating **3** → Neutral  
Ratings **4–5** → Positive  

This labeling approach allows transforming a regression-like rating problem into a multi-class classification task.


## 3. Data Preprocessing

To prepare the data for machine learning models, the following preprocessing steps were applied:

Conversion of text to lowercase
Removal of numbers and special characters using regular expressions
Handling missing or non-string values
Creation of a cleaned text column (clean_review)

These steps reduce noise and improve feature quality.



## 4. Feature Extraction

The cleaned text data is transformed into numerical features using **TF-IDF (Term Frequency–Inverse Document Frequency)**.

### Configuration:
Unigrams and bigrams (1,2)
Maximum of 5000 features

TF-IDF was chosen because it:
Captures word importance
Reduces the impact of frequently occurring but less informative words
Works efficiently with linear classifiers



## 5. Machine Learning Models

Two supervised machine learning models were implemented and compared:

### 5.1 Logistic Regression
Used as the primary classification model
Performs well with high-dimensional sparse data
Provides interpretable feature coefficients

### 5.2 Multinomial Naive Bayes
Used as a baseline probabilistic model
Commonly applied in text classification tasks
Fast and computationally efficient



## 6. Model Evaluation

The dataset was split into training and testing sets using an 80/20 ratio.

### Evaluation Metrics:
Accuracy
Precision
Recall
F1-score
Confusion Matrix

### Results Summary:

 Model:
 Logistic Regression -  Accuracy  **83.36%** |
  Naive Bayes - Accuracy  **80.58%**

Logistic Regression achieved higher overall performance and was selected as the preferred model.

Neutral sentiment showed lower recall, which is expected due to mixed or weak emotional signals in neutral reviews.



## 7. Model Interpretability

To improve transparency, the most influential words for each sentiment class were extracted from the Logistic Regression model.

Examples:
**Positive**: ótimo, excelente, maravilhoso, recomendo  
**Negative**: horrível, ruim, péssimo, não recomendo  
**Neutral**: atende, porém, produto bom  

This confirms that the model learns meaningful and human-interpretable patterns.



## 8. Visualization

Several visualizations were generated to better understand the data and results:
Sentiment distribution bar chart
Confusion matrix
Word clouds for:
  - All reviews
  - Positive reviews
  - Negative reviews

These visual tools help communicate insights effectively.



## 9. Limitations

Neutral sentiment classification remains challenging
Class imbalance affects performance
The model relies on traditional ML techniques rather than deep learning



## 10. Future Improvements

Hyperparameter tuning using GridSearchCV
Handling class imbalance with resampling techniques
Using deep learning models (LSTM, BERT)
Deploying the model as a REST API or web application



## 11. Conclusion

This project demonstrates a complete NLP and machine learning pipeline, from data preprocessing to model evaluation and interpretation.

It reflects practical, real-world problem-solving skills and follows best practices suitable for **entry-level AI/ML engineering roles**.



## Author
Blina Breznica
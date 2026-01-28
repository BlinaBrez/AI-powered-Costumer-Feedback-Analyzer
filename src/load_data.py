import pandas as pd
import re
import numpy as np
import matplotlib.pyplot as plt
from wordcloud import WordCloud

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# =========================
# Data Loading
# =========================
def load_data(path):
    return pd.read_csv(path)

# =========================
# Sentiment Labeling
# =========================
def categorize_sentiment(rating):
    if rating <= 2:
        return "negative"
    elif rating == 3:
        return "neutral"
    return "positive"

# =========================
# Text Cleaning
# =========================
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-zà-ú\s]", "", text)
    return text

# =========================
# Visualization
# =========================
def plot_sentiment_distribution(data):
    counts = data["sentiment"].value_counts()
    counts.plot(kind="bar")
    plt.title("Number of Reviews by Sentiment")
    plt.xlabel("Sentiment")
    plt.ylabel("Number of Reviews")
    plt.show()

def generate_wordcloud(text, title):
    wc = WordCloud(width=800, height=400, background_color="white").generate(text)
    plt.figure(figsize=(12, 6))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title(title)
    plt.show()

# =========================
# Model Interpretation
# =========================
def print_top_words(model, vectorizer):
    feature_names = vectorizer.get_feature_names_out()
    for i, label in enumerate(model.classes_):
        top10 = np.argsort(model.coef_[i])[-10:]
        print(f"Top words for {label}: {', '.join(feature_names[top10])}")

# =========================
# Main Pipeline
# =========================
def main():
    # Load data
    data = load_data("../data/B2W-Reviews01.csv")

    # Create sentiment labels
    data["sentiment"] = data["overall_rating"].apply(categorize_sentiment)

    # Clean text
    data["clean_review"] = data["review_text"].apply(clean_text)

    # Visualization
    plot_sentiment_distribution(data)

    # Features and labels
    X = data["clean_review"]
    y = data["sentiment"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2)
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Logistic Regression
    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train_tfidf, y_train)
    y_pred_lr = lr_model.predict(X_test_tfidf)

    print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred_lr))
    print(classification_report(y_test, y_pred_lr))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred_lr, labels=lr_model.classes_)
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=lr_model.classes_
    ).plot()
    plt.title("Confusion Matrix - Logistic Regression")
    plt.show()

    # Naive Bayes
    nb_model = MultinomialNB()
    nb_model.fit(X_train_tfidf, y_train)
    y_pred_nb = nb_model.predict(X_test_tfidf)

    print("Naive Bayes Accuracy:", accuracy_score(y_test, y_pred_nb))
    print(classification_report(y_test, y_pred_nb))

    # Model interpretation
    print_top_words(lr_model, vectorizer)

    # Word Clouds
    generate_wordcloud(" ".join(data["clean_review"]), "All Reviews")
    generate_wordcloud(
        " ".join(data[data["sentiment"] == "positive"]["clean_review"]),
        "Positive Reviews"
    )
    generate_wordcloud(
        " ".join(data[data["sentiment"] == "negative"]["clean_review"]),
        "Negative Reviews"
    )

    print("Project completed successfully.")

# =========================
# Entry Point
# =========================
if __name__ == "__main__":
    main()
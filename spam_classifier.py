"""
Spam Email Classifier
====================

A machine learning model to classify emails as spam or ham (legitimate).
Uses text preprocessing, feature extraction, and various ML algorithms.

Author: AI Assistant
Date: 2025
"""

import pandas as pd
import numpy as np
import re
import pickle
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import Pipeline
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

class SpamClassifier:
    """
    A comprehensive spam email classifier with text preprocessing and multiple ML models.
    """
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )
        self.models = {
            'Naive Bayes': MultinomialNB(),
            'SVM': SVC(kernel='linear', probability=True),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000)
        }
        self.best_model = None
        self.best_model_name = None
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        
    def preprocess_text(self, text):
        """
        Preprocess text by cleaning, tokenizing, and stemming.
        
        Args:
            text (str): Input text to preprocess
            
        Returns:
            str: Preprocessed text
        """
        if pd.isna(text):
            return ""
            
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and stem
        tokens = [self.stemmer.stem(token) for token in tokens 
                 if token not in self.stop_words and len(token) > 2]
        
        return ' '.join(tokens)
    
    def load_data(self, file_path):
        """
        Load and preprocess the email dataset.
        
        Args:
            file_path (str): Path to the CSV file containing emails
            
        Returns:
            tuple: X (features), y (labels)
        """
        print("Loading data...")
        df = pd.read_csv(file_path)
        
        # Combine subject and body
        df['combined_text'] = df['subject'] + ' ' + df['body']
        
        # Preprocess text
        print("Preprocessing text...")
        df['processed_text'] = df['combined_text'].apply(self.preprocess_text)
        
        # Prepare features and labels
        X = df['processed_text']
        y = df['label'].map({'spam': 1, 'ham': 0})
        
        print(f"Dataset loaded: {len(X)} emails")
        print(f"Spam emails: {sum(y)}")
        print(f"Ham emails: {len(y) - sum(y)}")
        
        return X, y
    
    def train_models(self, X, y):
        """
        Train multiple models and select the best one.
        
        Args:
            X: Feature matrix
            y: Target labels
        """
        print("\nTraining models...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Vectorize text
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)
        
        results = {}
        
        for name, model in self.models.items():
            print(f"Training {name}...")
            
            # Train model
            model.fit(X_train_vec, y_train)
            
            # Predict
            y_pred = model.predict(X_test_vec)
            
            # Calculate accuracy
            accuracy = accuracy_score(y_test, y_pred)
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'predictions': y_pred,
                'test_labels': y_test
            }
            
            print(f"{name} Accuracy: {accuracy:.4f}")
        
        # Select best model
        self.best_model_name = max(results.keys(), key=lambda k: results[k]['accuracy'])
        self.best_model = results[self.best_model_name]['model']
        
        print(f"\nBest model: {self.best_model_name}")
        print(f"Best accuracy: {results[self.best_model_name]['accuracy']:.4f}")
        
        return results, X_test_vec, y_test
    
    def predict(self, text):
        """
        Predict if a given text is spam or ham.
        
        Args:
            text (str): Email text to classify
            
        Returns:
            tuple: (prediction, probability)
        """
        if self.best_model is None:
            raise ValueError("Model not trained yet. Call train_models() first.")
        
        # Preprocess text
        processed_text = self.preprocess_text(text)
        
        # Vectorize
        text_vec = self.vectorizer.transform([processed_text])
        
        # Predict
        prediction = self.best_model.predict(text_vec)[0]
        probability = self.best_model.predict_proba(text_vec)[0]
        
        return prediction, probability
    
    def save_model(self, filepath='results/spam_classifier.pkl'):
        """
        Save the trained model and vectorizer.
        
        Args:
            filepath (str): Path to save the model
        """
        model_data = {
            'model': self.best_model,
            'vectorizer': self.vectorizer,
            'model_name': self.best_model_name
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to {filepath}")


def main():
    """
    Main function to run the spam classifier training and evaluation.
    """
    # Initialize classifier
    classifier = SpamClassifier()
    
    # Load data
    X, y = classifier.load_data('data/sample_emails.csv')
    
    # Train models
    results, X_test, y_test = classifier.train_models(X, y)
    
    # Save model
    classifier.save_model()
    
    # Test prediction
    test_emails = [
        "Congratulations! You've won $1,000,000! Click here to claim your prize!",
        "Hi John, just wanted to confirm our meeting tomorrow at 2 PM.",
        "Get cheap Viagra without prescription. Order now and save 80%!",
        "Thank you for the excellent presentation yesterday. The client was very impressed."
    ]
    
    print("\n=== Sample Predictions ===")
    for email in test_emails:
        prediction, probability = classifier.predict(email)
        label = "SPAM" if prediction == 1 else "HAM"
        confidence = max(probability)
        print(f"Email: {email[:50]}...")
        print(f"Prediction: {label} (Confidence: {confidence:.3f})")
        print("-" * 50)


if __name__ == "__main__":
    main()
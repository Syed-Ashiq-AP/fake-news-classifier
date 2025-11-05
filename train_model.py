"""
Model Training Script for Fake News Detection
Trains and evaluates multiple models, selects the best one
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, classification_report, confusion_matrix
)
from preprocessor import TextPreprocessor


class FakeNewsClassifier:
    """Main classifier for fake news detection"""
    
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.model = None
        self.model_name = None
        self.best_score = 0
    
    def train_and_evaluate_models(self, X_train, X_test, y_train, y_test):
        """
        Train multiple models and select the best one
        
        Args:
            X_train, X_test: Training and testing features
            y_train, y_test: Training and testing labels
            
        Returns:
            dict: Results for all models
        """
        models = {
            'Logistic Regression': LogisticRegression(
                max_iter=1000,
                random_state=42,
                C=2.0,
                class_weight='balanced'
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=300,
                max_depth=100,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                class_weight='balanced',
                n_jobs=-1
            ),
            'Naive Bayes': MultinomialNB(alpha=0.1)
        }
        
        results = {}
        
        print("Training and evaluating models...\n")
        print("=" * 80)
        
        for name, model in models.items():
            print(f"\n{name}:")
            print("-" * 80)
            
            # Train the model
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            
            # Cross-validation score
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1')
            cv_mean = cv_scores.mean()
            
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'cv_f1_mean': cv_mean,
                'cv_f1_std': cv_scores.std()
            }
            
            print(f"Accuracy:  {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall:    {recall:.4f}")
            print(f"F1-Score:  {f1:.4f}")
            print(f"Cross-Val F1: {cv_mean:.4f} (+/- {cv_scores.std():.4f})")
            
            # Keep track of best model
            if f1 > self.best_score:
                self.best_score = f1
                self.model = model
                self.model_name = name
        
        print("\n" + "=" * 80)
        print(f"\nBest Model: {self.model_name} (F1-Score: {self.best_score:.4f})")
        print("=" * 80)
        
        return results
    
    def train(self, texts, labels, test_size=0.2, max_features=5000):
        """
        Complete training pipeline
        
        Args:
            texts (list): List of news article texts
            labels (list): List of labels (0=real, 1=fake)
            test_size (float): Proportion of data for testing
            max_features (int): Maximum number of TF-IDF features
            
        Returns:
            dict: Training results
        """
        print("Starting Fake News Detection Model Training")
        print("=" * 80)
        
        # Preprocess texts
        print("\n1. Preprocessing texts...")
        processed_texts = [self.preprocessor.preprocess(text) for text in texts]
        
        # Split data
        print("2. Splitting data into train/test sets...")
        X_train_text, X_test_text, y_train, y_test = train_test_split(
            processed_texts, labels, test_size=test_size, random_state=42, stratify=labels
        )
        
        # Vectorize
        print("3. Extracting TF-IDF features...")
        X_train = self.preprocessor.fit_transform(X_train_text, max_features)
        X_test = self.preprocessor.transform(X_test_text)
        
        print(f"   Feature matrix shape: {X_train.shape}")
        
        # Train models
        print("\n4. Training multiple models...")
        results = self.train_and_evaluate_models(X_train, X_test, y_train, y_test)
        
        # Show confusion matrix for best model
        print(f"\nConfusion Matrix for {self.model_name}:")
        y_pred = self.model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        print(cm)
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Real', 'Fake']))
        
        return results
    
    def predict(self, text):
        """
        Predict if a news article is fake or real
        
        Args:
            text (str): News article text
            
        Returns:
            tuple: (prediction, probability)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Preprocess
        processed = self.preprocessor.preprocess(text)
        
        # Vectorize
        features = self.preprocessor.transform([processed])
        
        # Predict
        prediction = self.model.predict(features)[0]
        probability = self.model.predict_proba(features)[0]
        
        return prediction, probability
    
    def save_model(self, model_path='fake_news_model.pkl', vectorizer_path='vectorizer.pkl'):
        """Save trained model and vectorizer"""
        if self.model is None:
            raise ValueError("No model to save. Train the model first.")
        
        model_data = {
            'model': self.model,
            'model_name': self.model_name,
            'preprocessor': self.preprocessor
        }
        
        joblib.dump(model_data, model_path)
        print(f"\nModel saved to {model_path}")
    
    @classmethod
    def load_model(cls, model_path='fake_news_model.pkl'):
        """Load trained model"""
        model_data = joblib.load(model_path)
        
        classifier = cls()
        classifier.model = model_data['model']
        classifier.model_name = model_data['model_name']
        classifier.preprocessor = model_data['preprocessor']
        
        return classifier


if __name__ == '__main__':
    # This will be used by the demo script
    print("Model training module loaded successfully.")
    print("Use demo.py to train and test the model.")

"""
Main Script for Fake News Detection Model Training
Uses real fake_or_real_news dataset from local file
"""

import pandas as pd
import numpy as np
from train_model import FakeNewsClassifier


def load_dataset(filepath='fake_or_real_news.csv'):
    """
    Load the fake_or_real_news dataset
    
    Args:
        filepath (str): Path to the CSV file
        
    Returns:
        pd.DataFrame: Loaded dataset
    """
    print("=" * 80)
    print("LOADING DATASET")
    print("=" * 80)
    
    try:
        df = pd.read_csv(filepath)
        print(f"\nDataset loaded successfully from '{filepath}'")
        print(f"Total articles: {len(df)}")
        print(f"\nDataset columns: {df.columns.tolist()}")
        
        # Check for missing values
        print(f"\nMissing values:")
        print(df.isnull().sum())
        
        # Show label distribution
        print(f"\nLabel distribution:")
        print(df['label'].value_counts())
        
        return df
        
    except FileNotFoundError:
        print(f"\nError: Dataset file '{filepath}' not found!")
        print("Please ensure the file is in the current directory.")
        raise


def preprocess_dataset(df):
    """
    Preprocess the dataset for training
    
    Args:
        df (pd.DataFrame): Raw dataset
        
    Returns:
        tuple: (texts, labels)
    """
    print("\n" + "=" * 80)
    print("PREPROCESSING DATASET")
    print("=" * 80)
    
    # Remove rows with missing text
    df = df.dropna(subset=['text'])
    print(f"\nRows after removing missing text: {len(df)}")
    
    # Combine title and text for better context
    df['combined_text'] = df['title'].fillna('') + ' ' + df['text'].fillna('')
    
    # Convert labels to binary (0=REAL, 1=FAKE)
    label_map = {'REAL': 0, 'FAKE': 1}
    df['label_binary'] = df['label'].map(label_map)
    
    # Extract texts and labels
    texts = df['combined_text'].tolist()
    labels = df['label_binary'].tolist()
    
    print(f"Final dataset size: {len(texts)} articles")
    print(f"  - Real news: {labels.count(0)}")
    print(f"  - Fake news: {labels.count(1)}")
    
    return texts, labels


def train_model(texts, labels, test_size=0.2, max_features=8000):
    """
    Train the fake news detection model
    
    Args:
        texts (list): List of news article texts
        labels (list): List of labels
        test_size (float): Test set proportion
        max_features (int): Maximum TF-IDF features
        
    Returns:
        FakeNewsClassifier: Trained classifier
    """
    print("\n" + "=" * 80)
    print("MODEL TRAINING")
    print("=" * 80)
    
    classifier = FakeNewsClassifier()
    
    results = classifier.train(
        texts=texts,
        labels=labels,
        test_size=test_size,
        max_features=max_features
    )
    
    return classifier


def test_predictions(classifier):
    """
    Test the model with sample predictions
    
    Args:
        classifier (FakeNewsClassifier): Trained classifier
    """
    print("\n" + "=" * 80)
    print("TESTING PREDICTIONS")
    print("=" * 80)
    
    test_articles = [
        {
            'text': "Scientists at Harvard University published new research in Nature showing promising results for a cancer treatment. The study included 500 patients over 2 years.",
            'expected': 'REAL'
        },
        {
            'text': "BREAKING: Government hiding aliens in Area 51! Anonymous insider reveals shocking truth! Share before they delete this!",
            'expected': 'FAKE'
        },
        {
            'text': "The Federal Reserve announced a 0.25% interest rate increase following today's meeting. The decision was expected by most economists.",
            'expected': 'REAL'
        },
        {
            'text': "SHOCKING DISCOVERY! This one weird trick makes you lose 50 pounds in one week! Doctors hate it! Click now before it's banned!",
            'expected': 'FAKE'
        },
        {
            'text': "The city council approved a $50 million budget for infrastructure improvements including road repairs and new bike lanes.",
            'expected': 'REAL'
        }
    ]
    
    correct = 0
    total = len(test_articles)
    
    for i, article in enumerate(test_articles, 1):
        print(f"\nTest {i}/{total}:")
        print("-" * 80)
        print(f"Text: {article['text'][:80]}...")
        print(f"Expected: {article['expected']}")
        
        prediction, probability = classifier.predict(article['text'])
        label = "FAKE" if prediction == 1 else "REAL"
        confidence = probability[prediction] * 100
        
        print(f"Predicted: {label} (Confidence: {confidence:.2f}%)")
        print(f"Probabilities - Real: {probability[0]*100:.2f}% | Fake: {probability[1]*100:.2f}%")
        
        if label == article['expected']:
            print("✓ CORRECT")
            correct += 1
        else:
            print("✗ INCORRECT")
    
    print("\n" + "=" * 80)
    print(f"Test Accuracy: {correct}/{total} ({correct/total*100:.1f}%)")
    print("=" * 80)


def main():
    """Main execution function"""
    print("\n" + "=" * 80)
    print("FAKE NEWS DETECTION - MAIN TRAINING SCRIPT")
    print("=" * 80)
    
    # Step 1: Load dataset
    df = load_dataset('fake_or_real_news.csv')
    
    # Step 2: Preprocess dataset
    texts, labels = preprocess_dataset(df)
    
    # Step 3: Train model
    classifier = train_model(
        texts=texts,
        labels=labels,
        test_size=0.2,
        max_features=8000
    )
    
    # Step 4: Save model
    print("\n" + "=" * 80)
    print("SAVING MODEL")
    print("=" * 80)
    classifier.save_model('fake_news_model.pkl')
    
    # Step 5: Test predictions
    test_predictions(classifier)
    
    # Final instructions
    print("\n" + "=" * 80)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print("\nNext steps:")
    print("1. Interactive mode: python predict.py --interactive")
    print("2. Single prediction: python predict.py --text \"your news text\"")
    print("\nModel saved as: fake_news_model.pkl")
    print("=" * 80)


if __name__ == '__main__':
    main()

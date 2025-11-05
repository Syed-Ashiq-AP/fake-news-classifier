"""
Text Preprocessing Module for Fake News Detection
Handles text cleaning, normalization, and feature extraction
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer

# Download required NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)


class TextPreprocessor:
    """Handles all text preprocessing operations"""
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.vectorizer = None
    
    def clean_text(self, text):
        """
        Clean and normalize text
        
        Args:
            text (str): Raw text to clean
            
        Returns:
            str: Cleaned text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove mentions and hashtags
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Remove numbers
        text = re.sub(r'\d+', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def tokenize_and_lemmatize(self, text):
        """
        Tokenize and lemmatize text
        
        Args:
            text (str): Cleaned text
            
        Returns:
            str: Processed text with lemmatized tokens
        """
        # Tokenize
        tokens = text.split()
        
        # Remove stopwords and lemmatize
        tokens = [
            self.lemmatizer.lemmatize(token)
            for token in tokens
            if token not in self.stop_words and len(token) > 2
        ]
        
        return ' '.join(tokens)
    
    def preprocess(self, text):
        """
        Complete preprocessing pipeline
        
        Args:
            text (str): Raw text
            
        Returns:
            str: Fully preprocessed text
        """
        text = self.clean_text(text)
        text = self.tokenize_and_lemmatize(text)
        return text
    
    def fit_vectorizer(self, texts, max_features=5000):
        """
        Fit TF-IDF vectorizer on training texts
        
        Args:
            texts (list): List of preprocessed texts
            max_features (int): Maximum number of features
        """
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 3),  # Use unigrams, bigrams, and trigrams
            min_df=3,  # Minimum document frequency
            max_df=0.7,  # Maximum document frequency
            sublinear_tf=True,  # Apply sublinear tf scaling
            use_idf=True
        )
        self.vectorizer.fit(texts)
    
    def transform(self, texts):
        """
        Transform texts to TF-IDF features
        
        Args:
            texts (list): List of preprocessed texts
            
        Returns:
            array: TF-IDF feature matrix
        """
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit_vectorizer first.")
        return self.vectorizer.transform(texts)
    
    def fit_transform(self, texts, max_features=5000):
        """
        Fit vectorizer and transform texts in one step
        
        Args:
            texts (list): List of preprocessed texts
            max_features (int): Maximum number of features
            
        Returns:
            array: TF-IDF feature matrix
        """
        self.fit_vectorizer(texts, max_features)
        return self.transform(texts)

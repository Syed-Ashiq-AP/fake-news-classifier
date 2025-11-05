"""
Fake News Prediction Interface
Interactive script for predicting fake news from user input
"""

import sys
from train_model import FakeNewsClassifier


class FakeNewsPredictor:
    """User-friendly interface for fake news prediction"""
    
    def __init__(self, model_path='fake_news_model.pkl'):
        """
        Initialize predictor with trained model
        
        Args:
            model_path (str): Path to saved model
        """
        print("Loading Fake News Detection Model...")
        try:
            self.classifier = FakeNewsClassifier.load_model(model_path)
            print(f"Model loaded successfully: {self.classifier.model_name}")
            print("=" * 80)
        except FileNotFoundError:
            print(f"\nError: Model file '{model_path}' not found.")
            print("Please run demo.py first to train the model.")
            sys.exit(1)
    
    def predict(self, text):
        """
        Predict if news is fake or real
        
        Args:
            text (str): News article text
            
        Returns:
            dict: Prediction results
        """
        prediction, probability = self.classifier.predict(text)
        
        label = "FAKE" if prediction == 1 else "REAL"
        confidence = probability[prediction] * 100
        
        return {
            'label': label,
            'confidence': confidence,
            'probability_real': probability[0] * 100,
            'probability_fake': probability[1] * 100
        }
    
    def display_prediction(self, result):
        """Display prediction results in a formatted way"""
        print("\n" + "=" * 80)
        print("PREDICTION RESULTS")
        print("=" * 80)
        print(f"\nClassification: {result['label']}")
        print(f"Confidence: {result['confidence']:.2f}%")
        print(f"\nDetailed Probabilities:")
        print(f"  - Real News: {result['probability_real']:.2f}%")
        print(f"  - Fake News: {result['probability_fake']:.2f}%")
        print("=" * 80)
    
    def run_interactive(self):
        """Run interactive prediction mode"""
        print("\n" + "=" * 80)
        print("FAKE NEWS DETECTOR - Interactive Mode")
        print("=" * 80)
        print("\nEnter news text to analyze (or 'quit' to exit)")
        print("For multi-line input, end with a line containing only '###'")
        print("-" * 80)
        
        while True:
            print("\nEnter news text:")
            lines = []
            while True:
                line = input()
                if line.lower() == 'quit':
                    print("\nThank you for using Fake News Detector!")
                    return
                if line.strip() == '###':
                    break
                lines.append(line)
            
            text = ' '.join(lines).strip()
            
            if not text:
                print("Error: No text entered. Please try again.")
                continue
            
            # Make prediction
            result = self.predict(text)
            self.display_prediction(result)
    
    def predict_single(self, text):
        """Predict and display result for a single text"""
        result = self.predict(text)
        self.display_prediction(result)
        return result


def main():
    """Main function for command-line usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Fake News Detection')
    parser.add_argument('--text', type=str, help='News text to analyze')
    parser.add_argument('--model', type=str, default='fake_news_model.pkl',
                       help='Path to trained model')
    parser.add_argument('--interactive', action='store_true',
                       help='Run in interactive mode')
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = FakeNewsPredictor(model_path=args.model)
    
    if args.interactive or not args.text:
        # Interactive mode
        predictor.run_interactive()
    else:
        # Single prediction mode
        predictor.predict_single(args.text)


if __name__ == '__main__':
    main()

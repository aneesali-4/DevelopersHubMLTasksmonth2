# Run Demo Script for News Topic Classifier

import os
import sys
import subprocess

def check_requirements():
    """Check if all required packages are installed"""
    print("Checking requirements...")
    try:
        # Install requirements if not already installed
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("All requirements satisfied!")
        return True
    except subprocess.CalledProcessError:
        print("Failed to install requirements. Please check requirements.txt")
        return False

def run_classifier():
    """Run the BERT news classifier"""
    print("\nStarting News Topic Classifier...")
    try:
        # Run the main classifier script
        subprocess.check_call([sys.executable, "bert_classifier.py"])
    except subprocess.CalledProcessError:
        print("Error running the classifier. Please check bert_classifier.py")
        return False
    return True

def main():
    print("=== News Topic Classifier Demo ===")
    print("This script will check requirements and run the BERT classifier.")
    
    # Check if requirements are satisfied
    if not check_requirements():
        return
    
    # Run the classifier
    run_classifier()

if __name__ == "__main__":
    main()
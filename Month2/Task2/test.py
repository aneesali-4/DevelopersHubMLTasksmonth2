# Run Demo for Task 5: End-to-End ML Pipeline

import os
import sys
import subprocess

def check_and_install_packages():
    """Check if required packages are installed and install them if needed."""
    try:
        # Get the directory of the current script
        current_dir = os.path.dirname(os.path.abspath(__file__))
        requirements_file = os.path.join(current_dir, 'requirements.txt')
        
        print("Checking and installing required packages...")
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', requirements_file])
        print("All required packages are installed.\n")
        return True
    except Exception as e:
        print(f"Error installing packages: {e}")
        return False

def run_ml_pipeline():
    """Run the ML pipeline script."""
    try:
        # Get the directory of the current script
        current_dir = os.path.dirname(os.path.abspath(__file__))
        ml_pipeline_script = os.path.join(current_dir, 'ml_pipeline.py')
        
        print("Running ML Pipeline...\n")
        subprocess.check_call([sys.executable, ml_pipeline_script])
        print("\nML Pipeline execution completed.")
        return True
    except Exception as e:
        print(f"Error running ML Pipeline: {e}")
        return False

def main():
    print("=" * 80)
    print("Task 5: End-to-End ML Pipeline with Scikit-learn Pipeline API")
    print("=" * 80)
    
    # Check and install required packages
    if check_and_install_packages():
        # Run the ML pipeline
        run_ml_pipeline()
    
    print("\nDemo completed. Check the generated visualizations in the current directory.")

if __name__ == "__main__":
    main()
import os
import sys
import subprocess
import importlib.util

def check_dependencies():
    """Check if required packages are installed and install if necessary."""
    required_packages = [
        'numpy', 'pandas', 'matplotlib', 'seaborn', 'scikit-learn',
        'tensorflow', 'pillow'
    ]
    
    missing_packages = []
    for package in required_packages:
        spec = importlib.util.find_spec(package)
        if spec is None:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"Installing missing packages: {', '.join(missing_packages)}")
        subprocess.check_call([sys.executable, '-m', 'pip', 'install'] + missing_packages)
        print("All required packages installed successfully.")
    else:
        print("All required packages are already installed.")

def main():
    # Get the directory of the current script
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Check dependencies
    print("Checking dependencies...")
    check_dependencies()
    
    # Run the main model script
    print("\nRunning multimodal housing price prediction model...")
    model_script = os.path.join(current_dir, 'multimodal_housing_model.py')
    
    try:
        # Import and run the model script
        spec = importlib.util.spec_from_file_location("multimodal_housing_model", model_script)
        model_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(model_module)
        
        # The main function will be executed when the module is imported
        print("\nModel execution completed successfully.")
        print("\nCheck the generated plots and results in the project directory.")
    except Exception as e:
        print(f"Error running the model: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
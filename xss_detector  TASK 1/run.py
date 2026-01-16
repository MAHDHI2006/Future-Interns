import os
import sys
import subprocess
from pathlib import Path

def main():
    # Create necessary directories
    Path("models").mkdir(exist_ok=True)
    Path("data").mkdir(exist_ok=True)
    Path("templates").mkdir(exist_ok=True)
    
    # Install requirements
    print("Installing dependencies...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], check=True)
    
    # Run the Flask application
    print("Starting the web application...")
    os.environ["FLASK_APP"] = "app.py"
    os.environ["FLASK_ENV"] = "development"
    subprocess.run([sys.executable, "-m", "flask", "run"])

if __name__ == "__main__":
    main()

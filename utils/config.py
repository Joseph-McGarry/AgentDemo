import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env variables
load_dotenv()

class Settings:
    # API keys
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

    # Directories
    BASE_DIR = Path(__file__).resolve().parent.parent 
    DATA_DIR = BASE_DIR / "data"

    # Files
    PDF_FILE = DATA_DIR / "employee_handbook.pdf"
    ALIASES_FILE = DATA_DIR / "aliases.json"

settings = Settings()

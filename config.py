from pathlib import Path

# Main project directory
BASE_DIR = Path(__file__).resolve().parent

# Dataset paths
DATA_DIR = BASE_DIR / "data"
MATCHES_FILE = DATA_DIR / "ipl_matches_clean.csv"
BALLS_FILE = DATA_DIR / "ipl_ball_by_ball_clean.csv"

# Output directories
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

# Create required directories if they do not exist
for directory in (
    DATA_DIR,
    PROCESSED_DIR,
    MODELS_DIR,
    REPORTS_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)
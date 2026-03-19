import os
from dotenv import load_dotenv
load_dotenv()

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
K_SAMPLES = 8          # Monte Carlo samples per step estimate
N_PROBLEMS = 15        # problems to run (subset for speed, max 25)

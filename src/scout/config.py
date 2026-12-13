"""Central configuration. Everything tunable lives here and in .env."""
import os
from dotenv import load_dotenv

load_dotenv()

MIN_RELEVANT = int(os.getenv("MIN_RELEVANT_POSTINGS", "25"))  # below this -> broaden search
MAX_RETRIES = 2                                               # spec: broaden at most twice
MAX_CLARIFY_ROUNDS = 2                                        # then proceed with stated assumptions
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "50"))               # postings per LLM analysis call
MAX_POSTINGS = int(os.getenv("MAX_POSTINGS", "400"))          # cap sent to analysis (cost control)
APPROVE_PLAN_DEFAULT = os.getenv("APPROVE_PLAN", "false").lower() == "true"
DEFAULT_COUNTRY = os.getenv("DEFAULT_COUNTRY", "us")
MAX_TOOL_CALLS = int(os.getenv("MAX_TOOL_CALLS", "4"))
MAX_PAGES = int(os.getenv("MAX_PAGES", "4"))                                            # per fetch round

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
LLAMA_CPP_DIR = BASE_DIR / "llama.cpp"
WEB_DIR = BASE_DIR / "web"
ASSETS_DIR = BASE_DIR / "assets"

APP_HOST = "127.0.0.1"
APP_PORT = 8000

BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = 8011
BACKEND_URL = f"http://{BACKEND_HOST}:{BACKEND_PORT}"

POSSIBLE_SERVER_NAMES = [
    "server",
    "llama-server",
    "llama-server.exe",
    "server.exe",
    "main",
]

POSSIBLE_HEALTH_PATHS = ["/health", "/"]
POSSIBLE_COMPLETION_PATHS = ["/completion", "/completions"]

# Single-model product config
MODEL_NAME = "CoreLLM Small"
MODEL_PATH = str(BASE_DIR / "models" / "corellm-small.gguf")
MODEL_CONTEXT = 4096
MODEL_THREADS = 8
MODEL_GPU_LAYERS = 0
MODEL_REPEAT_PENALTY = 1.3
MODEL_REPEAT_LAST_N = 128
MODEL_TEMPLATE = "phi3"  # phi3: <|role|>content<|end|> format

DEFAULT_MAX_TOKENS = 256
DEFAULT_TEMP = 0.3
DEFAULT_TOP_P = 0.9
DEFAULT_MAX_HISTORY_TURNS = 8
DEFAULT_SYSTEM = """You are CoreLLM, an open-source local AI (MIT license). Be direct and concise. Answer the question, then stop. No sign-offs or filler."""
APP_DISPLAY_NAME = "CoreLLM"
APP_TAGLINE = "Run AI locally on your machine"

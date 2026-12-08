import os

os.environ.setdefault("RAGCORE_ENV", "test")
os.environ.setdefault("RAGCORE_SECRET_KEY", "test-secret-key-with-sufficient-length")
os.environ.setdefault("RAGCORE_API_TOKEN_PEPPER", "test-token-pepper-with-sufficient-length")

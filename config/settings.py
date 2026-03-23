"""
Configuration settings for Law-Aware AI Chatbot
"""

from pydantic_settings import BaseSettings
from pathlib import Path
from typing import Optional

class Settings(BaseSettings):
    # API Keys
    groq_api_key: str
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    google_api_key: Optional[str] = None

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str

    # ChromaDB
    chroma_host: str = "localhost"
    chroma_port: int = 8000

    # eCourts
    ecourts_url: str = "https://judgments.ecourts.gov.in/pdfsearch/"
    ecourts_api_key: Optional[str] = None
    request_timeout: int = 30
    max_retries: int = 3

    # Processing
    chunk_size: int = 1000
    chunk_overlap: int = 200
    embedding_model: str = "text-embedding-ada-002"

    # Agent
    groq_model: str = "openai/gpt-oss-120b"
    openai_model: Optional[str] = None
    max_tokens: int = 4000
    temperature: float = 0.1

    # Paths
    data_dir: str = "data"
    pdf_dir: str = "data/pdfs"
    judgments_dir: str = "data/judgments"
    processed_dir: str = "data/processed"
    vector_db_dir: str = "data/vector_db"
    graph_db_dir: str = "data/graph_db"
    logs_dir: str = "logs"

    # Logging
    log_level: str = "INFO"
    log_file: str = "logs/law_ai.log"

    class Config:
        env_file = ".env"

# Create settings instance
settings = Settings()

# Project paths (computed)
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CONFIG_DIR = PROJECT_ROOT / "config"
SRC_DIR = PROJECT_ROOT / "src"

# Data directories
JUDGMENTS_DIR = DATA_DIR / "judgments"
PROCESSED_DIR = DATA_DIR / "processed"
VECTOR_DB_DIR = DATA_DIR / "vector_db"
GRAPH_DB_DIR = DATA_DIR / "graph_db"

# Create directories if they don't exist
for dir_path in [JUDGMENTS_DIR, PROCESSED_DIR, VECTOR_DB_DIR, GRAPH_DB_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Log file
LOG_FILE = PROJECT_ROOT / "logs" / "law_ai.log"
LOG_FILE.parent.mkdir(exist_ok=True)
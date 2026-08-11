"""Central config: corpus, model names, paths, retrieval params."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR.parent / ".env")

# --- Corpus -----------------------------------------------------------------
# Exact en.wikipedia.org slugs, grouped in 5 deliberately overlapping clusters.
CLUSTERS: dict[str, list[str]] = {
    "steroidogenesis": [
        "Testosterone",
        "Androsterone",
        "Dihydrotestosterone",
        "Pregnenolone",
        "Progesterone",
        "Steroidogenesis",
    ],
    "thyroid_metabolism": [
        "Triiodothyronine",
        "Thyroid_hormones",
        "Hypothyroidism",
        "Basal_metabolic_rate",
        "Cellular_respiration",
        "Glycolysis",
    ],
    "stress_circadian": [
        "Cortisol",
        "Circadian_rhythm",
        "Hypothalamic–pituitary–adrenal_axis",
    ],
    "bioenergetics_co2": [
        "Bioenergetics",
        "Hypercapnia",
        "Bohr_effect",
    ],
    "gut_fats": [
        "Lipopolysaccharide",
        "Gut_flora",
        "Polyunsaturated_fat",
    ],
}
PAGES: list[str] = [p for pages in CLUSTERS.values() for p in pages]
CLUSTER_OF: dict[str, str] = {p: c for c, pages in CLUSTERS.items() for p in pages}

# --- Paths ------------------------------------------------------------------
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
QDRANT_PATH = DATA_DIR / "qdrant_local"
EMBED_CACHE_PATH = DATA_DIR / "embed_cache.sqlite"
GOLDEN_SET_PATH = BASE_DIR.parent / "notebooks" / "golden_set.json"

# --- Chunking ---------------------------------------------------------------
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 400))  # target chars per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 80))  # chars of sentence overlap

# --- Models -----------------------------------------------------------------
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
# Spec said text-embedding-004; that model is being retired, gemini-embedding-001
# is its supported successor. See ARCHITECTURE.md "Deviations".
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = int(os.getenv("EMBED_DIM", 768))  # MRL-truncated from 3072, keeps cache small
# Spec said gemini-2.5-flash; that model returns 404 "no longer available to new
# users" on a fresh key. gemini-3.6-flash is the current Flash. See ARCHITECTURE.md.
GEN_MODEL = os.getenv("GEN_MODEL", "gemini-3.6-flash")
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# --- Retrieval --------------------------------------------------------------
TOP_N = int(os.getenv("TOP_N", 20))  # dense candidates before reranking
TOP_K = int(os.getenv("TOP_K", 5))  # chunks fed to the generator
RERANK_METHOD = os.getenv("RERANK_METHOD", "cross_encoder")  # gemini|cross_encoder|none
COLLECTION = os.getenv("COLLECTION", "bioenergetics")

# --- Cost tracking ----------------------------------------------------------
# Published $/1M tokens, used only for the rough per-run estimate printed by the
# ingestion scripts. ponytail: hardcoded rates, update if pricing moves.
PRICE_PER_1M = {"embed": 0.15, "gen_in": 0.30, "gen_out": 2.50}

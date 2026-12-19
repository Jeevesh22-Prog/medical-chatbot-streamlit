"""Test setup: offline embeddings and a throw-away data folder (set before medbot is imported)."""

import os
import tempfile

os.environ.setdefault("MEDBOT_EMBEDDER", "hashing")
os.environ["MEDBOT_DATA_DIR"] = tempfile.mkdtemp(prefix="medbot-test-")

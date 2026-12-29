
from pathlib import Path
from typing import List, Any

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader
)


def load_all_documents(data_dir: str) -> List[Any]:
    """
    Load all supported files from the data directory
    and convert them into LangChain Document structures.

    Supported: PDF, TXT, CSV
    """

    # Use project root data folder
    data_path = Path(data_dir).resolve()

    print(f"[DEBUG] Data path: {data_path}")

    documents = []

    # PDF files
    pdf_files = list(data_path.glob("**/*.pdf"))

    print(f"[DEBUG] Found {len(pdf_files)} PDF files")

    for pdf_file in pdf_files:
        print(f"[DEBUG] Loading PDF: {pdf_file}")

        try:
            loader = PyPDFLoader(str(pdf_file))
            loaded = loader.load()

            print(f"[DEBUG] Loaded {len(loaded)} PDF docs from {pdf_file}")

            documents.extend(loaded)

        except Exception as e:
            print(f"[ERROR] Failed to load PDF {pdf_file}: {e}")

    # TXT files
    txt_files = list(data_path.glob("**/*.txt"))

    print(f"[DEBUG] Found {len(txt_files)} TXT files")

    for txt_file in txt_files:
        print(f"[DEBUG] Loading TXT: {txt_file}")

        try:
            loader = TextLoader(str(txt_file), encoding="utf-8")
            loaded = loader.load()

            print(f"[DEBUG] Loaded {len(loaded)} TXT docs from {txt_file}")

            documents.extend(loaded)

        except Exception as e:
            print(f"[ERROR] Failed to load TXT {txt_file}: {e}")

    # CSV files
    csv_files = list(data_path.glob("**/*.csv"))

    print(f"[DEBUG] Found {len(csv_files)} CSV files")

    for csv_file in csv_files:
        print(f"[DEBUG] Loading CSV: {csv_file}")

        try:
            loader = CSVLoader(str(csv_file), encoding="utf-8")
            loaded = loader.load()

            print(f"[DEBUG] Loaded {len(loaded)} CSV docs from {csv_file}")

            documents.extend(loaded)

        except Exception as e:
            print(f"[ERROR] Failed to load CSV {csv_file}: {e}")

    # Return all loaded documents
    print(f"[INFO] Total documents loaded: {len(documents)}")

    return documents

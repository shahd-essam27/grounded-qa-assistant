from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader

from src.config import DOCUMENTS_DIR


# =====================================
# 1. Load PDF documents
# =====================================

def load_documents(directory=DOCUMENTS_DIR):

    directory = Path(directory)

    documents = []

    pdf_files = sorted(directory.glob("*.pdf"))

    for pdf_file in pdf_files:

        print(f"Loading: {pdf_file.name}")

        loader = PyPDFLoader(
            str(pdf_file),
            mode="page"
        )

        pages = loader.load()

        for page in pages:

            if not page.page_content.strip():
                continue

            page.metadata = {
                "source": pdf_file.name,
                "page": page.metadata["page"] + 1
            }

            documents.append(page)

    return documents
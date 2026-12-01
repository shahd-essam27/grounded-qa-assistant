# Document Corpus

This directory contains the documents used by the Grounded Q&A Assistant.

## Documents

Place text-based PDF documents inside the `documents/` directory.

## Supported Format

- PDF documents containing extractable text.
- Multiple documents within the same knowledge base.

## Processing Pipeline

Documents will be loaded, split into chunks, converted into embeddings, and stored in a persistent vector database.

Source filenames and page numbers will be preserved to support answer citations.

## Privacy

Local documents are excluded from version control to prevent publishing private or copyrighted material.

Users should provide documents they have permission to process.
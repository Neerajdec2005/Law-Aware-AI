# PDF Documents Directory

This folder is for storing legal PDF documents that will be processed by the Law-Aware AI system.

## Supported Formats
- Court judgments in PDF format
- Legal acts and statutes
- Case law documents
- Legal research papers

## Usage
Place your PDF files here and use the processing commands:

```bash
# Process a single PDF
python main.py process --pdf-file data/pdfs/your_document.pdf

# Process all PDFs in this directory
python main.py process --pdf-dir data/pdfs/
```

## Organization
You can organize PDFs into subfolders if needed:
- `data/pdfs/court_judgments/`
- `data/pdfs/legal_acts/`
- `data/pdfs/case_law/`

The system will recursively process all PDFs in subdirectories.
"""
PDF Processing Module

Extracts text from legal PDF documents using PyMuPDF and pdfplumber.
Handles various PDF formats and performs advanced text cleaning and entity extraction.
"""

import logging
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import fitz  # PyMuPDF
import pdfplumber
import re
from dataclasses import dataclass, field
import spacy
from spacy.lang.en import English
import nltk
from nltk.tokenize import sent_tokenize
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class PDFMetadata:
    """Metadata extracted from PDF."""
    title: Optional[str] = None
    author: Optional[str] = None
    subject: Optional[str] = None
    creator: Optional[str] = None
    producer: Optional[str] = None
    creation_date: Optional[str] = None
    pages: int = 0
    file_size: int = 0

@dataclass
class LegalEntities:
    """Legal entities extracted from text."""
    case_numbers: List[str] = field(default_factory=list)
    act_references: List[str] = field(default_factory=list)
    section_references: List[str] = field(default_factory=list)
    judge_names: List[str] = field(default_factory=list)
    court_names: List[str] = field(default_factory=list)
    party_names: List[str] = field(default_factory=list)
    citation_references: List[str] = field(default_factory=list)

@dataclass
class ProcessedPDF:
    """Processed PDF content."""
    text: str
    metadata: PDFMetadata
    sections: List[Dict[str, str]]
    entities: LegalEntities = field(default_factory=LegalEntities)
    summary: Optional[str] = None

class PDFProcessor:
    """Processes legal PDF documents."""

    def __init__(self):
        # Download required NLTK data
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)

        # Initialize spaCy
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("spaCy model 'en_core_web_sm' not found. NLP features will be limited.")
            self.nlp = None

        # Legal document patterns
        self.section_patterns = [
            r'^(\d+\.?\s*[A-Z][^.\n]*)$',  # Numbered sections
            r'^(CHAPTER\s+\d+.*)$',  # Chapters
            r'^(PART\s+[A-Z].*)$',  # Parts
            r'^(SECTION\s+\d+.*)$',  # Sections
            r'^(ARTICLE\s+\d+.*)$',  # Articles
        ]

        # Legal entity patterns
        self.legal_patterns = {
            'case_number': [
                r'\b[A-Z]{2,4}\s*\.\s*[A-Z]?\s*\d+/\d{4}\b',  # CRL.A. 123/2023
                r'\b[A-Z]{3,4}\s+\d+/\d{4}\b',  # W.P. 123/2023
                r'\b\d{4}\s+[A-Z]{2,4}\s+\d+\b',  # 2023 SC 123
            ],
            'act_reference': [
                r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s+Act\s*,?\s*\d{4}\b',  # Indian Penal Code, 1860
                r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s+Act\b',  # Constitution Act
            ],
            'section_reference': [
                r'\bSection\s+\d+[A-Z]?\b',  # Section 302
                r'\bS\.\s*\d+[A-Z]?\b',  # S. 302
                r'\bs\.\s*\d+[A-Z]?\b',  # s. 302
            ],
            'citation': [
                r'\b\d{4}\s+[A-Z]{2,4}\s+\d+\b',  # 2023 SC 123
                r'\b[A-Z]{2,4}\s*\.\s*\d+/\d{4}\b',  # AIR 2023 SC 123
            ]
        }

    def process_pdf(self, pdf_path: str) -> ProcessedPDF:
        """Process a single PDF file."""
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        logger.info(f"Processing PDF: {pdf_path}")

        # Extract text using PyMuPDF
        text_fitz = self._extract_with_fitz(pdf_path)

        # Extract text using pdfplumber for comparison/validation
        text_plumber = self._extract_with_plumber(pdf_path)

        # Use the better extraction
        text = text_fitz if len(text_fitz) > len(text_plumber) else text_plumber

        # Extract metadata
        metadata = self._extract_metadata(pdf_path)

        # Clean text
        text = self._clean_text(text)

        # Split into sections
        sections = self._split_into_sections(text)

        # Extract legal entities
        entities = self._extract_legal_entities(text)

        # Generate summary
        summary = self._generate_summary(text)

        return ProcessedPDF(
            text=text,
            metadata=metadata,
            sections=sections,
            entities=entities,
            summary=summary
        )

    def _extract_with_fitz(self, pdf_path: Path) -> str:
        """Extract text using PyMuPDF."""
        text = ""
        with fitz.open(pdf_path) as doc:
            for page in doc:
                text += page.get_text() + "\n"
        return text

    def _extract_with_plumber(self, pdf_path: Path) -> str:
        """Extract text using pdfplumber."""
        text = ""
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text

    def _extract_metadata(self, pdf_path: Path) -> PDFMetadata:
        """Extract PDF metadata."""
        with fitz.open(pdf_path) as doc:
            info = doc.metadata
            return PDFMetadata(
                title=info.get('title'),
                author=info.get('author'),
                subject=info.get('subject'),
                creator=info.get('creator'),
                producer=info.get('producer'),
                creation_date=info.get('creationDate'),
                pages=len(doc),
                file_size=pdf_path.stat().st_size
            )

    def _clean_text(self, text: str) -> str:
        """Clean extracted text."""
        # Remove excessive whitespace
        text = re.sub(r'\n\s*\n', '\n\n', text)
        text = re.sub(r'[ \t]+', ' ', text)

        # Remove page numbers (common in legal docs)
        text = re.sub(r'\n\d+\n', '\n', text)

        # Remove headers/footers (basic)
        lines = text.split('\n')
        cleaned_lines = []
        for line in lines:
            # Skip very short lines that might be headers
            if len(line.strip()) < 10 and not line.strip().isdigit():
                continue
            cleaned_lines.append(line)

        return '\n'.join(cleaned_lines).strip()

    def _split_into_sections(self, text: str) -> List[Dict[str, str]]:
        """Split text into sections based on legal document structure."""
        sections = []
        lines = text.split('\n')
        current_section = {"title": "Introduction", "content": ""}

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Check if line matches section pattern
            is_section_header = False
            for pattern in self.section_patterns:
                if re.match(pattern, line, re.IGNORECASE):
                    # Save previous section
                    if current_section["content"].strip():
                        sections.append(current_section)

                    # Start new section
                    current_section = {"title": line, "content": ""}
                    is_section_header = True
                    break

            if not is_section_header:
                current_section["content"] += line + " "

        # Add final section
        if current_section["content"].strip():
            sections.append(current_section)

        return sections

    def _extract_legal_entities(self, text: str) -> LegalEntities:
        """Extract legal entities from text using regex and NLP."""
        entities = LegalEntities()

        # Extract using regex patterns
        for entity_type, patterns in self.legal_patterns.items():
            for pattern in patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                if entity_type == 'case_number':
                    entities.case_numbers.extend(matches)
                elif entity_type == 'act_reference':
                    entities.act_references.extend(matches)
                elif entity_type == 'section_reference':
                    entities.section_references.extend(matches)
                elif entity_type == 'citation':
                    entities.citation_references.extend(matches)

        # Remove duplicates
        entities.case_numbers = list(set(entities.case_numbers))
        entities.act_references = list(set(entities.act_references))
        entities.section_references = list(set(entities.section_references))
        entities.citation_references = list(set(entities.citation_references))

        # Use spaCy for named entity recognition
        if self.nlp:
            doc = self.nlp(text[:10000])  # Limit text length for performance

            for ent in doc.ents:
                if ent.label_ == 'PERSON':
                    # Check if it might be a judge name (common in legal contexts)
                    if any(keyword in text[max(0, ent.start_char-100):ent.end_char+100].lower()
                          for keyword in ['justice', 'judge', 'j.', 'hon\'ble']):
                        entities.judge_names.append(ent.text)
                    else:
                        entities.party_names.append(ent.text)
                elif ent.label_ == 'ORG':
                    # Check for court names
                    if any(keyword in ent.text.lower() for keyword in
                          ['court', 'high court', 'supreme court', 'tribunal']):
                        entities.court_names.append(ent.text)
        else:
            logger.warning("spaCy model not available. Skipping advanced NER.")

        # Remove duplicates from NLP extraction
        entities.judge_names = list(set(entities.judge_names))
        entities.party_names = list(set(entities.party_names))
        entities.court_names = list(set(entities.court_names))

        return entities

    def _generate_summary(self, text: str, max_length: int = 500) -> str:
        """Generate a summary of the legal document."""
        try:
            # Simple extractive summarization
            sentences = sent_tokenize(text)

            # Score sentences based on legal keywords
            legal_keywords = [
                'held', 'ruled', 'decided', 'judgment', 'order', 'appeal',
                'petitioner', 'respondent', 'court', 'justice', 'section',
                'act', 'code', 'constitution'
            ]

            sentence_scores = []
            for sentence in sentences:
                score = sum(1 for keyword in legal_keywords
                          if keyword.lower() in sentence.lower())
                sentence_scores.append((sentence, score))

            # Sort by score and select top sentences
            sentence_scores.sort(key=lambda x: x[1], reverse=True)
            top_sentences = [s[0] for s in sentence_scores[:5] if s[1] > 0]

            # Combine and truncate
            summary = ' '.join(top_sentences)
            if len(summary) > max_length:
                summary = summary[:max_length].rsplit(' ', 1)[0] + '...'

            return summary if summary else "Summary not available"

        except Exception as e:
            logger.warning(f"Summary generation failed: {e}")
            return "Summary not available"

    def batch_process(self, pdf_dir: str, output_dir: str = "data/processed"):
        """Process multiple PDFs in a directory."""
        pdf_dir = Path(pdf_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        processed_data = []

        for pdf_file in pdf_dir.glob("*.pdf"):
            try:
                processed = self.process_pdf(str(pdf_file))

                # Save processed data
                output_file = output_dir / f"{pdf_file.stem}_processed.json"
                with open(output_file, 'w', encoding='utf-8') as f:
                    # Convert to dict for JSON serialization
                    data = {
                        'text': processed.text,
                        'metadata': {
                            'title': processed.metadata.title,
                            'author': processed.metadata.author,
                            'subject': processed.metadata.subject,
                            'creator': processed.metadata.creator,
                            'producer': processed.metadata.producer,
                            'creation_date': processed.metadata.creation_date,
                            'pages': processed.metadata.pages,
                            'file_size': processed.metadata.file_size
                        },
                        'sections': processed.sections,
                        'entities': {
                            'case_numbers': processed.entities.case_numbers,
                            'act_references': processed.entities.act_references,
                            'section_references': processed.entities.section_references,
                            'judge_names': processed.entities.judge_names,
                            'court_names': processed.entities.court_names,
                            'party_names': processed.entities.party_names,
                            'citation_references': processed.entities.citation_references
                        },
                        'summary': processed.summary
                    }
                    json.dump(data, f, ensure_ascii=False, indent=2)

                processed_data.append(processed)
                logger.info(f"Processed: {pdf_file.name}")

            except Exception as e:
                logger.error(f"Failed to process {pdf_file}: {e}")

        return processed_data

if __name__ == "__main__":
    processor = PDFProcessor()
    # Example usage
    result = processor.process_pdf("data/judgments/sample.pdf")
    print(f"Extracted {len(result.text)} characters")
    print(f"Found {len(result.sections)} sections")
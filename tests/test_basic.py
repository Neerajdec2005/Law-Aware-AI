"""
Basic tests for Law-Aware AI components
"""

import pytest
from pathlib import Path
from src.data_processing.pdf_processor import PDFProcessor, ProcessedPDF

def test_pdf_processor_initialization():
    """Test PDF processor can be initialized."""
    processor = PDFProcessor()
    assert processor is not None
    assert len(processor.section_patterns) > 0

def test_pdf_processor_clean_text():
    """Test text cleaning functionality."""
    processor = PDFProcessor()

    dirty_text = "This  is   a    test\n\n\nwith\n\nextra\n\nwhitespace."
    clean_text = processor._clean_text(dirty_text)

    assert "This is a test" in clean_text
    assert "\n\n\n" not in clean_text

def test_settings_import():
    """Test settings can be imported."""
    from config.settings import settings
    assert settings is not None
    assert hasattr(settings, 'log_level')

if __name__ == "__main__":
    pytest.main([__file__])
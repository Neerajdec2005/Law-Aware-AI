"""
Tests for vector storage and retrieval components
"""

import pytest
from pathlib import Path
from src.vector_store.chroma_store import LegalTextSplitter, ChromaVectorStore, DocumentIngestionPipeline
from langchain_core.documents import Document

def test_legal_text_splitter():
    """Test legal text splitter functionality."""
    splitter = LegalTextSplitter(chunk_size=200, chunk_overlap=50)

    test_text = """
    This is a legal judgment. The court held that Section 302 of IPC is applicable.

    Facts of the case: The petitioner filed this appeal against the order.

    Judgment: The appeal is dismissed.
    """

    metadata = {'document_id': 'test_doc', 'court': 'Supreme Court'}

    chunks = splitter.split_text_with_metadata(test_text, metadata)

    assert len(chunks) > 0
    assert all(isinstance(chunk, Document) for chunk in chunks)
    assert all('chunk_id' in chunk.metadata for chunk in chunks)

def test_chroma_vector_store():
    """Test ChromaDB vector store operations."""
    # Use a test collection
    store = ChromaVectorStore(collection_name="test_collection")

    # Clean up any existing data
    store.reset_collection()

    # Create test documents
    docs = [
        Document(page_content="This is a test legal document about constitutional rights.",
                metadata={'document_id': 'doc1', 'court': 'Supreme Court'}),
        Document(page_content="Another document discussing criminal procedure code.",
                metadata={'document_id': 'doc2', 'court': 'High Court'})
    ]

    # Add documents
    ids = store.add_documents(docs)
    assert len(ids) == 2

    # Search
    results = store.search_similar("constitutional rights", n_results=2)
    assert results['total_results'] > 0
    assert 'constitutional' in results['results'][0]['content'].lower()

    # Clean up
    store.reset_collection()

def test_document_ingestion_pipeline():
    """Test the complete ingestion pipeline."""
    pipeline = DocumentIngestionPipeline()

    # Create mock processed PDF data
    mock_data = {
        'text': "This is a test judgment about Section 302 IPC. The Supreme Court held that...",
        'metadata': {
            'title': 'Test Judgment',
            'pages': 5,
            'creation_date': '2023-01-01'
        },
        'entities': {
            'case_numbers': ['CRL.A. 123/2023'],
            'act_references': ['Indian Penal Code'],
            'section_references': ['Section 302'],
            'judge_names': ['Justice Kumar'],
            'court_names': ['Supreme Court']
        },
        'summary': 'Test summary of the judgment'
    }

    result = pipeline.process_and_store(mock_data)

    assert result['success'] == True
    assert result['chunks_created'] > 0
    assert 'document_id' in result

if __name__ == "__main__":
    pytest.main([__file__])
"""
Text Chunking and Vector Storage Module

Implements semantic chunking strategies for legal documents and ChromaDB integration
for vector storage and retrieval.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import json
import uuid
from datetime import datetime

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import chromadb
from chromadb.config import Settings

from config.settings import settings, VECTOR_DB_DIR

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LegalTextSplitter:
    """Advanced text splitter for legal documents."""

    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap

        # Legal document separators
        self.separators = [
            "\n\n",  # Paragraph breaks
            "\n",    # Line breaks
            ". ",    # Sentences
            " ",     # Words
            "",      # Characters
        ]

        # Initialize LangChain splitter
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,
            is_separator_regex=False
        )

    def split_text_with_metadata(self, text: str, metadata: Dict[str, Any]) -> List[Document]:
        """Split text into chunks with enriched metadata."""
        # Create base document
        base_doc = Document(page_content=text, metadata=metadata)

        # Split into chunks
        chunks = self.splitter.split_documents([base_doc])

        # Enhance metadata for each chunk
        enhanced_chunks = []
        for i, chunk in enumerate(chunks):
            chunk_metadata = chunk.metadata.copy()

            # Add chunk-specific metadata
            chunk_metadata.update({
                'chunk_id': str(uuid.uuid4()),
                'chunk_index': i,
                'total_chunks': len(chunks),
                'chunk_type': self._classify_chunk_type(chunk.page_content),
                'relevance_score': self._calculate_relevance_score(chunk.page_content),
                'embedding_model': settings.embedding_model,
                'created_at': datetime.now().isoformat()
            })

            # Add legal entity information if available
            if 'entities' in metadata:
                # Flatten entities for ChromaDB compatibility
                entities = metadata['entities']
                chunk_metadata['case_numbers'] = entities.get('case_numbers', [])
                chunk_metadata['act_references'] = entities.get('act_references', [])
                chunk_metadata['section_references'] = entities.get('section_references', [])
                chunk_metadata['judge_names'] = entities.get('judge_names', [])
                chunk_metadata['court_names'] = entities.get('court_names', [])
                chunk_metadata['party_names'] = entities.get('party_names', [])
                chunk_metadata['citation_references'] = entities.get('citation_references', [])

            enhanced_chunk = Document(
                page_content=chunk.page_content,
                metadata=chunk_metadata
            )
            enhanced_chunks.append(enhanced_chunk)

        return enhanced_chunks

    def _classify_chunk_type(self, text: str) -> str:
        """Classify the type of chunk based on content."""
        text_lower = text.lower()

        # Legal document section classification
        if any(keyword in text_lower for keyword in ['facts', 'background', 'case facts']):
            return 'facts'
        elif any(keyword in text_lower for keyword in ['arguments', 'contentions', 'submissions']):
            return 'arguments'
        elif any(keyword in text_lower for keyword in ['judgment', 'decision', 'order', 'held']):
            return 'judgment'
        elif any(keyword in text_lower for keyword in ['precedent', 'cited', 'referred']):
            return 'precedent'
        else:
            return 'general'

    def _calculate_relevance_score(self, text: str) -> float:
        """Calculate relevance score based on legal keywords."""
        legal_keywords = [
            'court', 'judge', 'justice', 'act', 'section', 'code', 'constitution',
            'petitioner', 'respondent', 'appeal', 'revision', 'held', 'ruled',
            'decided', 'judgment', 'order', 'citation', 'precedent'
        ]

        text_lower = text.lower()
        keyword_count = sum(1 for keyword in legal_keywords if keyword in text_lower)

        # Normalize score (0-1)
        max_keywords = len(legal_keywords)
        score = min(keyword_count / max_keywords, 1.0)

        return round(score, 3)

    def _extract_chunk_entities(self, chunk_text: str, document_entities: Dict[str, List[str]]) -> Dict[str, List[str]]:
        """Extract entities present in this specific chunk."""
        chunk_entities = {}

        for entity_type, entities in document_entities.items():
            present_entities = []
            chunk_lower = chunk_text.lower()

            for entity in entities:
                if entity.lower() in chunk_lower:
                    present_entities.append(entity)

            if present_entities:
                chunk_entities[entity_type] = present_entities

        return chunk_entities

class ChromaVectorStore:
    """ChromaDB integration for vector storage and retrieval."""

    def __init__(self, collection_name: str = "legal_documents"):
        self.collection_name = collection_name

        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=str(VECTOR_DB_DIR),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )

        # Get or create collection
        try:
            self.collection = self.client.get_collection(name=collection_name)
            logger.info(f"Loaded existing collection: {collection_name}")
        except Exception:  # ChromaDB can throw different exceptions
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"description": "Legal document chunks with embeddings"}
            )
            logger.info(f"Created new collection: {collection_name}")

    def add_documents(self, documents: List[Document], embeddings: Optional[List[List[float]]] = None) -> List[str]:
        """Add documents to the vector store."""
        if not documents:
            return []

        # Prepare data for ChromaDB
        ids = []
        texts = []
        metadatas = []

        for doc in documents:
            doc_id = doc.metadata.get('chunk_id', str(uuid.uuid4()))
            ids.append(doc_id)
            texts.append(doc.page_content)
            metadatas.append(doc.metadata)

        # Add to collection
        self.collection.add(
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )

        logger.info(f"Added {len(documents)} documents to vector store")
        return ids

    def search_similar(self, query: str, n_results: int = 5,
                      where: Optional[Dict[str, Any]] = None,
                      where_document: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Search for similar documents."""
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
                where=where,
                where_document=where_document
            )

            # Format results
            formatted_results = []
            for i, (doc_id, document, metadata, distance) in enumerate(zip(
                results['ids'][0],
                results['documents'][0],
                results['metadatas'][0],
                results.get('distances', [[]])[0] if results.get('distances') else [0] * len(results['ids'][0])
            )):
                formatted_results.append({
                    'id': doc_id,
                    'content': document,
                    'metadata': metadata,
                    'score': 1 - distance if distance else 0,  # Convert distance to similarity
                    'rank': i + 1
                })

            return {
                'query': query,
                'results': formatted_results,
                'total_results': len(formatted_results)
            }

        except Exception as e:
            logger.error(f"Search failed: {e}")
            return {'query': query, 'results': [], 'total_results': 0}

    def get_document_count(self) -> int:
        """Get total number of documents in the collection."""
        return self.collection.count()

    def delete_documents(self, ids: List[str]):
        """Delete documents by IDs."""
        self.collection.delete(ids=ids)
        logger.info(f"Deleted {len(ids)} documents")

    def reset_collection(self):
        """Reset the entire collection."""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"description": "Legal document chunks with embeddings"}
        )
        logger.info(f"Reset collection: {self.collection_name}")

class DocumentIngestionPipeline:
    """Complete pipeline for processing documents and storing in vector database."""

    def __init__(self):
        self.text_splitter = LegalTextSplitter()
        self.vector_store = ChromaVectorStore()

    def process_and_store(self, processed_pdf_data: Dict[str, Any]) -> Dict[str, Any]:
        """Process PDF data and store chunks in vector database."""
        try:
            # Extract data
            text = processed_pdf_data['text']
            metadata = processed_pdf_data['metadata']
            entities = processed_pdf_data.get('entities', {})
            summary = processed_pdf_data.get('summary', '')

            # Prepare base metadata
            base_metadata = {
                'document_id': metadata.get('title', 'unknown'),
                'case_id': entities.get('case_numbers', [''])[0] if entities.get('case_numbers') else '',
                'court': entities.get('court_names', [''])[0] if entities.get('court_names') else '',
                'judgment_date': metadata.get('creation_date', ''),
                'bench_type': 'unknown',  # Would need to be determined from text
                'acts_referenced': entities.get('act_references', []),
                'sections_referenced': entities.get('section_references', []),
                'judges': entities.get('judge_names', []),
                'case_type': 'unknown',  # Would need classification
                'jurisdiction': 'unknown',  # Would need to be determined
                'summary': summary
            }

            # Split text into chunks
            chunks = self.text_splitter.split_text_with_metadata(text, base_metadata)

            # Store in vector database (embeddings will be generated by ChromaDB)
            chunk_ids = self.vector_store.add_documents(chunks)

            result = {
                'success': True,
                'document_id': base_metadata['document_id'],
                'chunks_created': len(chunks),
                'chunk_ids': chunk_ids,
                'metadata': base_metadata
            }

            logger.info(f"Successfully processed document: {base_metadata['document_id']}")
            return result

        except Exception as e:
            logger.error(f"Document processing failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'document_id': processed_pdf_data.get('metadata', {}).get('title', 'unknown')
            }

    def batch_process_directory(self, processed_dir: str) -> List[Dict[str, Any]]:
        """Process all JSON files in a directory."""
        processed_dir = Path(processed_dir)
        results = []

        for json_file in processed_dir.glob("*.json"):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    pdf_data = json.load(f)

                result = self.process_and_store(pdf_data)
                results.append(result)

                logger.info(f"Processed {json_file.name}: {result['chunks_created']} chunks")

            except Exception as e:
                logger.error(f"Failed to process {json_file}: {e}")
                results.append({
                    'success': False,
                    'error': str(e),
                    'file': str(json_file)
                })

        return results

if __name__ == "__main__":
    # Example usage
    pipeline = DocumentIngestionPipeline()

    # Test search
    results = pipeline.vector_store.search_similar("constitutional rights", n_results=3)
    print(f"Search results: {len(results['results'])} found")
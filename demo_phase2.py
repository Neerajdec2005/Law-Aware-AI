"""
Demo script for Law-Aware AI Phase 2: Data Processing and Vector Storage

This script demonstrates the complete pipeline from PDF processing to vector storage.
"""

import json
from pathlib import Path
from src.data_processing.pdf_processor import PDFProcessor
from src.vector_store.chroma_store import DocumentIngestionPipeline

def create_sample_data():
    """Create sample processed PDF data for demonstration."""
    sample_data = {
        'text': """
        IN THE SUPREME COURT OF INDIA
        CRIMINAL APPELLATE JURISDICTION

        CRIMINAL APPEAL NO. 123 OF 2023

        State of Maharashtra ... Appellant
        Vs.
        Rajesh Kumar ... Respondent

        JUDGMENT

        Justice A.K. Singh

        This appeal arises from the judgment dated 15.02.2022 passed by the High Court of Bombay.

        Facts of the Case:
        The respondent was charged under Section 302 of the Indian Penal Code, 1860 for the murder of his wife.

        Arguments:
        The appellant contended that the evidence was insufficient to prove guilt beyond reasonable doubt.

        Judgment:
        After careful consideration of the evidence and precedents, we find that the conviction is sustainable.

        The appeal is dismissed.
        """,
        'metadata': {
            'title': 'State of Maharashtra v. Rajesh Kumar',
            'pages': 25,
            'creation_date': '2023-06-15'
        },
        'entities': {
            'case_numbers': ['CRIMINAL APPEAL NO. 123 OF 2023'],
            'act_references': ['Indian Penal Code, 1860'],
            'section_references': ['Section 302'],
            'judge_names': ['Justice A.K. Singh'],
            'court_names': ['Supreme Court of India', 'High Court of Bombay'],
            'party_names': ['State of Maharashtra', 'Rajesh Kumar']
        },
        'summary': 'Supreme Court upholds conviction under Section 302 IPC, dismissing the appeal against the High Court judgment.'
    }

    # Save to file
    sample_file = Path("data/processed/sample_judgment.json")
    sample_file.parent.mkdir(parents=True, exist_ok=True)

    with open(sample_file, 'w', encoding='utf-8') as f:
        json.dump(sample_data, f, ensure_ascii=False, indent=2)

    print(f"Sample data created at: {sample_file}")
    return sample_file

def demo_pipeline():
    """Demonstrate the complete processing and storage pipeline."""
    print("🚀 Law-Aware AI Phase 2 Demo")
    print("=" * 50)

    # Create sample data
    print("\n1. Creating sample legal document data...")
    sample_file = create_sample_data()

    # Load and process
    print("\n2. Loading processed document data...")
    with open(sample_file, 'r', encoding='utf-8') as f:
        pdf_data = json.load(f)

    print(f"Document: {pdf_data['metadata']['title']}")
    print(f"Entities found: {len(pdf_data['entities']['case_numbers'])} case numbers, "
          f"{len(pdf_data['entities']['act_references'])} acts, "
          f"{len(pdf_data['entities']['judge_names'])} judges")

    # Initialize pipeline
    print("\n3. Initializing document ingestion pipeline...")
    pipeline = DocumentIngestionPipeline()

    # Process and store
    print("4. Processing and storing document in vector database...")
    result = pipeline.process_and_store(pdf_data)

    if result['success']:
        print("✅ Document successfully processed and stored!")
        print(f"   - Document ID: {result['document_id']}")
        print(f"   - Chunks created: {result['chunks_created']}")
        print(f"   - Chunk IDs: {len(result['chunk_ids'])}")

        # Demonstrate search
        print("\n5. Testing semantic search...")
        search_results = pipeline.vector_store.search_similar(
            "murder conviction under IPC",
            n_results=3
        )

        print(f"Search results: {len(search_results['results'])} found")
        for i, res in enumerate(search_results['results'][:2], 1):
            print(f"   {i}. Score: {res['score']:.3f}")
            print(f"      Text: {res['content'][:100]}...")

    else:
        print(f"❌ Processing failed: {result['error']}")

    # Show collection stats
    print("\n6. Vector database statistics...")
    doc_count = pipeline.vector_store.get_document_count()
    print(f"   Total documents in collection: {doc_count}")

    print("\n🎉 Demo completed successfully!")

if __name__ == "__main__":
    demo_pipeline()
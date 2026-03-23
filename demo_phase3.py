"""
Demo script for Phase 3: Knowledge Graph Construction

This script demonstrates the Neo4j knowledge graph functionality
for storing and querying legal relationships.
"""

import json
import logging
from pathlib import Path
from config.settings import settings

# Add src to path
import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))

from graph_store.graph_pipeline import GraphPopulationPipeline

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_sample_data():
    """Create sample processed legal document data for testing."""
    sample_data = {
        'case_id': 'SC_2023_001',
        'title': 'State of Maharashtra vs. Rajesh Kumar - Criminal Appeal',
        'court': 'Supreme Court of India',
        'judgment_date': '2023-06-15',
        'text': '''
        This is a landmark judgment under Section 302 of the Indian Penal Code.
        The bench consisted of Justice A.K. Singh and Justice B.V. Nagarathna.
        The court referred to Section 300 of IPC and cited the case of Bachan Singh vs. State of Punjab (1980).
        The appellant was represented by Senior Advocate R.K. Jain.
        ''',
        'entities': {
            'judge_names': ['Justice A.K. Singh', 'Justice B.V. Nagarathna'],
            'act_references': ['Indian Penal Code', 'Section 302 IPC', 'Section 300 IPC'],
            'party_names': ['State of Maharashtra', 'Rajesh Kumar'],
            'citation_references': ['Bachan Singh vs. State of Punjab (1980)'],
            'lawyer_names': ['R.K. Jain']
        },
        'sections': [
            {'title': 'Facts of the Case', 'content': 'The appellant was convicted...'},
            {'title': 'Legal Issues', 'content': 'Whether the conviction under Section 302...'},
            {'title': 'Judgment', 'content': 'The Supreme Court held that...'}
        ]
    }

    return sample_data

def demo_graph_operations():
    """Demonstrate graph population and querying."""
    print("🚀 Phase 3 Demo: Knowledge Graph Construction")
    print("=" * 50)

    try:
        # Initialize the pipeline
        print("📊 Initializing Graph Population Pipeline...")
        pipeline = GraphPopulationPipeline()

        # Create sample data
        print("📄 Creating sample legal document data...")
        sample_data = create_sample_data()

        # Process and store in graph
        print("🔄 Processing document and populating knowledge graph...")
        result = pipeline.process_document(sample_data)

        if result['success']:
            print("✅ Successfully populated graph!"            print(f"   📍 Nodes created: {result['nodes_created']}")
            print(f"   🔗 Relationships created: {result['relationships_created']}")
        else:
            print(f"❌ Failed to populate graph: {result['error']}")
            return

        # Get graph statistics
        print("\n📈 Graph Statistics:")
        stats = pipeline.get_graph_stats()
        print(f"   Cases: {stats['nodes'].get('case', 0)}")
        print(f"   Judges: {stats['nodes'].get('judge', 0)}")
        print(f"   Acts: {stats['nodes'].get('act', 0)}")
        print(f"   Total Relationships: {stats['total_relationships']}")

        # Demonstrate queries
        print("\n🔍 Demonstrating Graph Queries:")

        # Query cases by judge
        print("   👨‍⚖️ Cases by Justice A.K. Singh:")
        judge_cases = pipeline.query_graph("cases by judge Justice A.K. Singh")
        for case in judge_cases[:3]:  # Show first 3
            print(f"      - {case.get('title', 'Unknown')}")

        # Query cases under an act
        print("   📜 Cases under Indian Penal Code:")
        act_cases = pipeline.query_graph("cases under act Indian Penal Code")
        for case in act_cases[:3]:  # Show first 3
            print(f"      - {case.get('title', 'Unknown')}")

        # Query cited cases
        print("   📚 Cases cited by this judgment:")
        cited_cases = pipeline.query_graph("cases cited by SC_2023_001")
        for case in cited_cases[:3]:  # Show first 3
            print(f"      - {case.get('title', 'Unknown')}")

        print("\n🎯 Phase 3 Demo Complete!")
        print("The knowledge graph now contains structured legal relationships")
        print("that can be queried for complex legal analysis and case synthesis.")

    except Exception as e:
        logger.error(f"Demo failed: {e}")
        print(f"❌ Demo failed: {e}")
        print("Note: This demo requires Neo4j to be running and properly configured.")
        print("Make sure NEO4J_PASSWORD is set in your .env file.")

    finally:
        # Close the pipeline
        try:
            pipeline.close()
        except:
            pass

if __name__ == "__main__":
    demo_graph_operations()
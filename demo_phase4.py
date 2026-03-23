"""
Demo script for Phase 4: Agentic RAG Pipeline

This script demonstrates the intelligent legal research agent that can:
- Route queries to appropriate data sources (vector/graph/both)
- Perform multi-step reasoning for complex legal questions
- Synthesize information from multiple sources
- Provide comprehensive legal analysis
"""

import logging
from config.settings import settings

# Add src to path
import sys
sys.path.insert(0, str(__file__).parent / "src")

from agent.legal_agent import LegalAgent

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def demo_agent_queries():
    """Demonstrate various types of legal queries the agent can handle."""

    print("🚀 Phase 4 Demo: Agentic RAG Pipeline")
    print("=" * 50)
    print("Intelligent Legal Research Agent")
    print("Capable of routing queries and multi-step reasoning\n")

    try:
        agent = LegalAgent()

        # Demo queries showcasing different capabilities
        demo_queries = [
            {
                'query': 'What is the legal meaning of Section 302 of the Indian Penal Code?',
                'description': 'Semantic search query - focuses on understanding legal concepts'
            },
            {
                'query': 'Show me cases decided by Justice D.Y. Chandrachud',
                'description': 'Relational query - focuses on legal relationships and precedents'
            },
            {
                'query': 'Explain the interpretation of Section 302 IPC in murder cases decided by the Supreme Court',
                'description': 'Hybrid query - combines semantic understanding with relational data'
            },
            {
                'query': 'Compare the approaches in Bachan Singh vs State of Punjab and other death penalty cases regarding rarest of rare doctrine',
                'description': 'Complex reasoning query - requires multi-step analysis and synthesis'
            },
            {
                'query': 'What legal strategies should be considered for a Section 302 IPC case in Delhi High Court?',
                'description': 'Advisory query - requires synthesis of legal knowledge for practical advice'
            }
        ]

        for i, demo in enumerate(demo_queries, 1):
            print(f"\n{'='*60}")
            print(f"🔍 DEMO QUERY {i}: {demo['description']}")
            print(f"{'='*60}")
            print(f"Query: {demo['query']}\n")

            try:
                result = agent.research(demo['query'])

                print(f"📊 Analysis:")
                print(f"   Query Type: {result['query_type']}")
                print(f"   Confidence: {result.get('confidence', 'N/A'):.2f}")
                print(f"   Sources Used: {result.get('sources', {}).get('vector_results', 0)} vector, {result.get('sources', {}).get('graph_results', 0)} graph")

                print(f"\n🧠 Reasoning Process:")
                for j, step in enumerate(result.get('reasoning_steps', []), 1):
                    print(f"   {j}. {step}")

                print(f"\n💡 Agent Response:")
                # Truncate long responses for demo
                answer = result['answer']
                if len(answer) > 500:
                    answer = answer[:500] + "...\n   [Response truncated for demo]"
                print(answer)

            except Exception as e:
                print(f"❌ Query failed: {e}")
                print("Note: This may be due to missing API keys or database connections")

            print()  # Empty line between demos

        print(f"{'='*60}")
        print("🎯 Phase 4 Demo Complete!")
        print(f"{'='*60}")
        print("\nKey Capabilities Demonstrated:")
        print("✅ Intelligent Query Routing - Automatically chooses vector, graph, or hybrid search")
        print("✅ Multi-Step Reasoning - Complex legal analysis with step-by-step thinking")
        print("✅ Source Integration - Combines semantic and relational data sources")
        print("✅ Legal Synthesis - Provides comprehensive answers with proper citations")
        print("✅ Confidence Scoring - Indicates reliability of analysis")
        print("\nThe agent can handle:")
        print("• Semantic queries (what/how/why questions)")
        print("• Relational queries (cases by judge, precedents, citations)")
        print("• Hybrid queries (combining understanding + relationships)")
        print("• Complex reasoning (comparisons, strategies, advice)")
        print("\nReady for Phase 5: User Interface & Production Deployment! 🎉")

    except Exception as e:
        logger.error(f"Demo failed: {e}")
        print(f"❌ Demo failed: {e}")
        print("\nTroubleshooting:")
        print("1. Ensure GROQ_API_KEY is set in .env file (get free key from https://console.groq.com/)")
        print("2. Make sure ChromaDB is running (if using local instance)")
        print("3. Ensure Neo4j is running and configured (if using graph features)")
        print("4. Check that processed legal documents exist in the system")

    finally:
        # Clean up
        try:
            agent.close()
        except:
            pass

def demo_query_routing():
    """Demonstrate the query routing logic without full agent execution."""

    print("\n🔀 Query Routing Examples:")
    print("-" * 30)

    from agent.query_router import QueryRouter

    router = QueryRouter()

    test_queries = [
        "What does Section 302 IPC mean?",
        "Cases decided by Justice Chandrachud",
        "Explain Section 302 in Supreme Court cases",
        "Compare death penalty judgments"
    ]

    for query in test_queries:
        query_type, routing_info = router.route_query(query)
        entities = router.extract_entities(query)

        print(f"\nQuery: {query}")
        print(f"Type: {query_type.value}")
        print(f"Reason: {routing_info.get('reason', 'N/A')}")
        print(f"Entities found: {sum(len(v) for v in entities.values())}")

if __name__ == "__main__":
    demo_query_routing()
    demo_agent_queries()
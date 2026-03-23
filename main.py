"""
Law-Aware AI Chatbot - Main Entry Point

Command-line interface for running different components of the system.
"""

import argparse
import logging
from pathlib import Path
import sys
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from config.settings import settings
from data_processing.ecourts_scraper import ECourtsAPIClient
from data_processing.pdf_processor import PDFProcessor
from vector_store.chroma_store import DocumentIngestionPipeline
from graph_store.graph_pipeline import GraphPopulationPipeline
from agent.legal_agent import LegalAgent, MarsChatbot

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(settings.log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def scrape_command(args):
    """Run the eCourts scraper."""
    logger.info("Starting eCourts scraper")

    scraper = ECourtsAPIClient()
    search_params = {
        'case_number': args.case_number,
        'court': args.court
    }

    judgments = scraper.scrape_judgments(search_params, max_pages=args.max_pages)

    logger.info(f"Scraped {len(judgments)} judgments")
    for judgment in judgments:
        print(f"- {judgment['title']} ({judgment['case_id']})")

def process_command(args):
    """Process PDF documents."""
    logger.info("Starting PDF processing")

    processor = PDFProcessor()

    if args.pdf_file:
        # Process single file
        result = processor.process_pdf(args.pdf_file)
        print(f"Processed PDF: {args.pdf_file}")
        print(f"Text length: {len(result.text)} characters")
        print(f"Sections: {len(result.sections)}")
    elif args.pdf_dir:
        # Process directory
        results = processor.batch_process(args.pdf_dir)
        print(f"Processed {len(results)} PDFs")

def graph_command(args):
    """Populate and query the knowledge graph."""
    logger.info("Starting graph operations")

    try:
        pipeline = GraphPopulationPipeline()
    except Exception as e:
        logger.error(f"Failed to initialize graph pipeline: {e}")
        print(f"Error: Cannot perform graph operations. Neo4j database not available: {e}")
        return

    if args.populate:
        if args.processed_dir:
            # Populate from directory
            results = pipeline.batch_populate_from_directory(args.processed_dir)

            successful = sum(1 for r in results if r['success'])
            total_nodes = sum(r.get('nodes_created', 0) for r in results if r['success'])
            total_relationships = sum(r.get('relationships_created', 0) for r in results if r['success'])

            print(f"Processed {len(results)} files")
            print(f"Successful: {successful}")
            print(f"Total nodes created: {total_nodes}")
            print(f"Total relationships created: {total_relationships}")
        else:
            print("Error: --processed-dir required for --populate")
            return

    elif args.query:
        # Query the graph
        try:
            results = pipeline.query_graph(args.query)
            print(f"Query results: {len(results)} items")
            for result in results[:10]:  # Show first 10 results
                print(f"- {result}")
            if len(results) > 10:
                print(f"... and {len(results) - 10} more results")
        except Exception as e:
            logger.error(f"Query failed: {e}")
            print(f"Query failed: {e}")

    else:
        print("Error: Specify --populate or --query")

def agent_command(args):
    """Run the legal research agent."""
    logger.info("Starting legal research agent")

    try:
        agent = LegalAgent()
        result = agent.research(args.query)

        print(f"\n🔍 Query: {result['query']}")
        print(f"📊 Query Type: {result['query_type']}")
        print(f"🎯 Confidence: {result.get('confidence', 'N/A'):.2f}")

        if args.verbose and 'reasoning_steps' in result:
            print(f"\n🧠 Reasoning Steps:")
            for i, step in enumerate(result['reasoning_steps'], 1):
                print(f"   {i}. {step}")

        print(f"\n💡 Answer:")
        print(result['answer'])

        if 'sources' in result:
            print(f"\n📚 Sources: {result['sources']['vector_results']} vector, {result['sources']['graph_results']} graph")

    except Exception as e:
        logger.error(f"Agent research failed: {e}")
        print(f"❌ Research failed: {e}")
        print("Make sure GROQ_API_KEY is set in your .env file (get free key from https://console.groq.com/)")

    finally:
        # Clean up
        try:
            agent.close()
        except:
            pass

def chat_command(args):
    """Start the interactive Mars chatbot."""
    logger.info("Starting Mars legal chatbot")

    try:
        chatbot = MarsChatbot()
        chatbot.start_chat()

    except KeyboardInterrupt:
        print("\n\n🤖 Mars: Session ended.")
    except Exception as e:
        logger.error(f"Chatbot failed: {e}")
        print(f"❌ Chatbot failed to start: {e}")
        print("Make sure GROQ_API_KEY is set in your .env file (get free key from https://console.groq.com/)")

    finally:
        # Clean up
        try:
            chatbot.agent.close()
        except:
            pass

def store_command(args):
    """Store processed documents in vector database."""
    logger.info("Starting document storage pipeline")

    pipeline = DocumentIngestionPipeline()

    if args.json_file:
        # Store single file
        try:
            with open(args.json_file, 'r', encoding='utf-8') as f:
                pdf_data = json.load(f)

            result = pipeline.process_and_store(pdf_data)
            if result['success']:
                print(f"Successfully stored document: {result['document_id']}")
                print(f"Created {result['chunks_created']} chunks")
            else:
                print(f"Failed to store document: {result['error']}")

        except Exception as e:
            logger.error(f"Failed to process {args.json_file}: {e}")

    elif args.processed_dir:
        # Store directory
        results = pipeline.batch_process_directory(args.processed_dir)

        successful = sum(1 for r in results if r['success'])
        total_chunks = sum(r.get('chunks_created', 0) for r in results if r['success'])

        print(f"Processed {len(results)} files")
        print(f"Successful: {successful}")
        print(f"Total chunks created: {total_chunks}")

def main():
    parser = argparse.ArgumentParser(description="Law-Aware AI Chatbot")
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Scrape command
    scrape_parser = subparsers.add_parser('scrape', help='Scrape judgments from eCourts')
    scrape_parser.add_argument('--case-number', required=True, help='Case number to search')
    scrape_parser.add_argument('--court', help='Court name')
    scrape_parser.add_argument('--max-pages', type=int, default=5, help='Maximum pages to scrape')

    # Process command
    process_parser = subparsers.add_parser('process', help='Process PDF documents')
    process_parser.add_argument('--pdf-file', help='Single PDF file to process')
    process_parser.add_argument('--pdf-dir', default=settings.pdf_dir, help='Directory containing PDFs to process')

    # Store command
    store_parser = subparsers.add_parser('store', help='Store processed documents in vector database')
    store_parser.add_argument('--processed-dir', default=settings.processed_dir, help='Directory containing processed JSON files')
    store_parser.add_argument('--json-file', help='Single processed JSON file to store')

    # Graph command
    graph_parser = subparsers.add_parser('graph', help='Populate and query knowledge graph')
    graph_parser.add_argument('--populate', action='store_true', help='Populate graph from processed documents')
    graph_parser.add_argument('--processed-dir', default=settings.processed_dir, help='Directory containing processed JSON files for graph population')
    graph_parser.add_argument('--query', help='Query the knowledge graph (e.g., "cases cited by case_id")')

    # Agent command
    agent_parser = subparsers.add_parser('agent', help='Run legal research agent')
    agent_parser.add_argument('--query', required=True, help='Legal research query')
    agent_parser.add_argument('--verbose', action='store_true', help='Show detailed reasoning steps')

    # Chat command
    chat_parser = subparsers.add_parser('chat', help='Start interactive Mars chatbot')
    chat_parser.add_argument('--no-welcome', action='store_true', help='Skip welcome message')

    # Web command
    web_parser = subparsers.add_parser('web', help='Start web interface with Mars chatbot')
    web_parser.add_argument('--host', default='0.0.0.0', help='Host to bind to')
    web_parser.add_argument('--port', type=int, default=5000, help='Port to bind to')
    web_parser.add_argument('--debug', action='store_true', help='Run in debug mode')

    args = parser.parse_args()

    if args.command == 'scrape':
        scrape_command(args)
    elif args.command == 'process':
        process_command(args)
    elif args.command == 'store':
        store_command(args)
    elif args.command == 'graph':
        graph_command(args)
    elif args.command == 'agent':
        agent_command(args)
    elif args.command == 'chat':
        chat_command(args)
    elif args.command == 'web':
        web_command(args)
    else:
        parser.print_help()

def chat_command(args):
    """Start the interactive Mars chatbot."""
    logger.info("Starting Mars legal chatbot")

    try:
        chatbot = MarsChatbot()
        chatbot.start_chat()
    except KeyboardInterrupt:
        logger.info("Chatbot stopped by user")
    except Exception as e:
        logger.error(f"Chatbot failed to start: {e}")
        print(f"Error: {e}")

def web_command(args):
    """Start the web interface."""
    logger.info(f"Starting web interface on {args.host}:{args.port}")

    try:
        # Import Flask app
        sys.path.insert(0, str(Path(__file__).parent / "web"))
        from app import app

        # Override settings if provided
        if args.debug:
            app.debug = True

        # Run the app
        app.run(
            host=args.host,
            port=args.port,
            debug=args.debug
        )
    except Exception as e:
        logger.error(f"Web interface failed to start: {e}")
        print(f"Error: {e}")

if __name__ == "__main__":
    main()

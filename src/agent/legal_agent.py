"""
Legal Agent - Main Orchestration Class

Uses LangGraph to create an agentic RAG pipeline for legal research,
capable of multi-step reasoning, case synthesis, and complex legal analysis.
"""

import logging
from typing import Dict, List, Any, Optional, TypedDict, Annotated
from pathlib import Path
from datetime import datetime

from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

from config.settings import settings
from .query_router import QueryRouter, QueryType
from vector_store.chroma_store import ChromaVectorStore
from graph_store.graph_pipeline import GraphPopulationPipeline
from data_processing.ecourts_scraper import ECourtsAPIClient

logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    """State for the legal agent graph."""
    query: str
    query_type: QueryType
    routing_info: Dict[str, Any]
    extracted_entities: Dict[str, List[str]]
    vector_results: List[Dict[str, Any]]
    graph_results: List[Dict[str, Any]]
    synthesized_answer: str
    reasoning_steps: List[str]
    final_answer: str


class LegalAgent:
    """Main legal research agent using LangGraph orchestration."""

    def __init__(self):
        self.router = QueryRouter()
        self.vector_store = ChromaVectorStore()
        
        # Initialize graph store (optional)
        try:
            self.graph_store = GraphPopulationPipeline()
            self.graph_available = True
        except Exception as e:
            logger.warning(f"Graph store not available: {e}. Running without graph functionality.")
            self.graph_store = None
            self.graph_available = False

        # Initialize web scraper for automation
        self.scraper = ECourtsAPIClient()

        # Initialize LLM
        self.llm = ChatGroq(
            model=settings.groq_model,
            temperature=settings.temperature,
            api_key=settings.groq_api_key
        )

        # Create the agent graph
        self.graph = self._create_agent_graph()

    def _create_agent_graph(self) -> StateGraph:
        """Create the LangGraph workflow for legal research."""

        def route_query(state: AgentState) -> AgentState:
            """Route the query to appropriate data sources."""
            query = state['query']
            query_type, routing_info = self.router.route_query(query)
            entities = self.router.extract_entities(query)

            logger.info(f"Query routed as {query_type.value}: {routing_info.get('reason', '')}")

            return {
                **state,
                'query_type': query_type,
                'routing_info': routing_info,
                'extracted_entities': entities,
                'reasoning_steps': [f"Query classified as {query_type.value}: {routing_info.get('reason', '')}"]
            }

        def vector_search(state: AgentState) -> AgentState:
            """Perform vector search for semantic similarity."""
            query = state['query']
            entities = state['extracted_entities']

            # Create enriched query for better semantic search
            enriched_query = self._enrich_query_for_vector_search(query, entities)

            try:
                search_results = self.vector_store.search_similar(
                    query=enriched_query,
                    n_results=5,
                    where=self._create_vector_filter(entities)
                )

                vector_results = []
                for result in search_results['results']:
                    vector_results.append({
                        'content': result['content'],
                        'metadata': result['metadata'],
                        'score': result['score']
                    })

                logger.info(f"Vector search returned {len(vector_results)} results")

                # Create new state with updated values
                new_state = AgentState(
                    query=state['query'],
                    query_type=state['query_type'],
                    routing_info=state['routing_info'],
                    extracted_entities=state['extracted_entities'],
                    vector_results=vector_results,
                    graph_results=state['graph_results'],
                    synthesized_answer=state['synthesized_answer'],
                    reasoning_steps=state['reasoning_steps'] + [f"Vector search found {len(vector_results)} relevant documents"],
                    final_answer=state['final_answer']
                )

                return new_state

            except Exception as e:
                logger.error(f"Vector search failed: {e}")
                new_state = AgentState(
                    query=state['query'],
                    query_type=state['query_type'],
                    routing_info=state['routing_info'],
                    extracted_entities=state['extracted_entities'],
                    vector_results=[],
                    graph_results=state['graph_results'],
                    synthesized_answer=state['synthesized_answer'],
                    reasoning_steps=state['reasoning_steps'] + [f"Vector search failed: {str(e)}"],
                    final_answer=state['final_answer']
                )
                return new_state

        def graph_search(state: AgentState) -> AgentState:
            """Perform graph queries for relational information."""
            query = state['query']
            entities = state['extracted_entities']

            try:
                # Try natural language graph query first
                graph_results = self.graph_store.query_graph(query)

                if not graph_results:
                    # Fallback to entity-based queries
                    graph_results = self._entity_based_graph_search(entities)

                logger.info(f"Graph search returned {len(graph_results)} results")

                new_state = AgentState(
                    query=state['query'],
                    query_type=state['query_type'],
                    routing_info=state['routing_info'],
                    extracted_entities=state['extracted_entities'],
                    vector_results=state['vector_results'],
                    graph_results=graph_results,
                    synthesized_answer=state['synthesized_answer'],
                    reasoning_steps=state['reasoning_steps'] + [f"Graph search found {len(graph_results)} relational results"],
                    final_answer=state['final_answer']
                )

                return new_state

            except Exception as e:
                logger.error(f"Graph search failed: {e}")
                new_state = AgentState(
                    query=state['query'],
                    query_type=state['query_type'],
                    routing_info=state['routing_info'],
                    extracted_entities=state['extracted_entities'],
                    vector_results=state['vector_results'],
                    graph_results=[],
                    synthesized_answer=state['synthesized_answer'],
                    reasoning_steps=state['reasoning_steps'] + [f"Graph search failed: {str(e)}"],
                    final_answer=state['final_answer']
                )
                return new_state

        def synthesize_answer(state: AgentState) -> AgentState:
            """Synthesize results from vector and graph searches."""
            query = state['query']
            query_type = state['query_type']
            vector_results = state['vector_results']
            graph_results = state['graph_results']
            routing_info = state['routing_info']

            # Create synthesis prompt based on query type
            if query_type == QueryType.VECTOR_ONLY:
                synthesis = self._synthesize_vector_only(query, vector_results)
            elif query_type == QueryType.GRAPH_ONLY:
                synthesis = self._synthesize_graph_only(query, graph_results)
            elif query_type == QueryType.HYBRID:
                synthesis = self._synthesize_hybrid(query, vector_results, graph_results, routing_info)
            else:  # COMPLEX
                synthesis = self._synthesize_complex(query, vector_results, graph_results)

            return {
                **state,
                'synthesized_answer': synthesis,
                'reasoning_steps': state['reasoning_steps'] + ["Synthesized answer from available data sources"]
            }

        def web_scraping(state: AgentState) -> AgentState:
            """Perform web scraping for additional information when knowledge base is insufficient."""
            query = state['query']
            entities = state['extracted_entities']
            current_synthesis = state['synthesized_answer']

            logger.info(f"Performing web scraping for query: {query}")

            try:
                # Use the scraper to fetch relevant legal information
                scraped_data = self.scraper.search_and_scrape(query, entities)

                if scraped_data:
                    # Process and integrate scraped data
                    processed_data = self._process_scraped_data(scraped_data)

                    # Update synthesis with scraped data
                    updated_synthesis = self._integrate_scraped_data(current_synthesis, processed_data)

                    return {
                        **state,
                        'scraped_data': processed_data,
                        'synthesized_answer': updated_synthesis,
                        'reasoning_steps': state['reasoning_steps'] + [f"Scraped {len(scraped_data)} sources for additional information"]
                    }
                else:
                    return {
                        **state,
                        'scraped_data': [],
                        'reasoning_steps': state['reasoning_steps'] + ["No additional data found through web scraping"]
                    }

            except Exception as e:
                logger.error(f"Web scraping failed: {e}")
                return {
                    **state,
                    'scraped_data': [],
                    'reasoning_steps': state['reasoning_steps'] + [f"Web scraping failed: {str(e)}"]
                }

        def generate_final_answer(state: AgentState) -> AgentState:
            """Generate the final answer for the user."""
            query = state['query']
            synthesized_answer = state['synthesized_answer']
            reasoning_steps = state['reasoning_steps']

            # Create a comprehensive final answer
            final_answer = f"**Legal Research Results for: \"{query}\"**\n\n"

            # Add reasoning summary
            if reasoning_steps:
                final_answer += "**Analysis Process:**\n"
                for i, step in enumerate(reasoning_steps[-3:], 1):  # Show last 3 steps
                    final_answer += f"{i}. {step}\n"
                final_answer += "\n"

            # Add the main answer
            final_answer += "**Findings:**\n"
            final_answer += synthesized_answer

            # Add confidence note
            routing_info = state.get('routing_info', {})
            confidence = routing_info.get('confidence', 0.5)
            if confidence > 0.8:
                final_answer += "\n\n**High Confidence** - Results based on comprehensive legal database analysis."
            elif confidence > 0.6:
                final_answer += "\n\n**Moderate Confidence** - Results may benefit from additional verification."
            else:
                final_answer += "\n\n**Limited Confidence** - Consider consulting additional legal sources."

            return {
                **state,
                'final_answer': final_answer
            }

        # Create the graph
        workflow = StateGraph(AgentState)

        # Add nodes
        workflow.add_node("route_query", route_query)
        workflow.add_node("vector_search", vector_search)
        workflow.add_node("graph_search", graph_search)
        workflow.add_node("synthesize_answer", synthesize_answer)
        workflow.add_node("web_scraping", web_scraping)
        workflow.add_node("generate_final_answer", generate_final_answer)

        # Add edges
        workflow.set_entry_point("route_query")

        # Route based on query type
        def route_based_on_type(state: AgentState):
            query_type = state['query_type']
            if query_type == QueryType.VECTOR_ONLY:
                return "vector_search"
            elif query_type == QueryType.GRAPH_ONLY:
                return "graph_search"
            else:  # HYBRID or COMPLEX - do vector first, then graph
                return "vector_search"

        workflow.add_conditional_edges(
            "route_query",
            route_based_on_type
        )

        # After vector search, conditionally go to graph search or synthesize
        def after_vector_search(state: AgentState):
            query_type = state['query_type']
            if query_type in [QueryType.HYBRID, QueryType.COMPLEX]:
                return "graph_search"
            else:
                return "synthesize_answer"

        workflow.add_conditional_edges(
            "vector_search",
            after_vector_search
        )

        # After graph search, synthesize
        workflow.add_edge("graph_search", "synthesize_answer")

        # After synthesis, check if automation is needed
        def should_automate(state: AgentState) -> str:
            """Determine if web scraping automation is needed."""
            synthesis = state.get('synthesized_answer', '')
            query = state['query']

            # Check if synthesis is sufficient (basic heuristic)
            if len(synthesis.strip()) < 100:  # Very short answer
                return "web_scraping"
            if "insufficient" in synthesis.lower() or "not found" in synthesis.lower():
                return "web_scraping"
            if not any(keyword in synthesis.lower() for keyword in ['case', 'judgment', 'court', 'act', 'section']):
                return "web_scraping"

            return "generate_final_answer"

        workflow.add_conditional_edges(
            "synthesize_answer",
            should_automate,
            {
                "web_scraping": "web_scraping",
                "generate_final_answer": "generate_final_answer"
            }
        )

        # After web scraping, re-synthesize or go to final answer
        workflow.add_edge("web_scraping", "generate_final_answer")

        return workflow.compile()

    def _enrich_query_for_vector_search(self, query: str, entities: Dict[str, List[str]]) -> str:
        """Enrich query with legal context for better vector search."""
        enriched = query

        # Add legal context keywords
        legal_context = []
        if entities['act_names']:
            legal_context.extend(entities['act_names'])
        if entities['court_names']:
            legal_context.extend(entities['court_names'])

        if legal_context:
            enriched += f" Legal context: {' '.join(legal_context)}"
 
        return enriched

    def _create_vector_filter(self, entities: Dict[str, List[str]]) -> Optional[Dict[str, Any]]:
        """Create metadata filter for vector search."""
        filters = {}

        if entities['court_names']:
            filters['court'] = {'$in': entities['court_names']}

        if entities['act_names']:
            # Create a filter that matches any of the acts
            act_filters = []
            for act in entities['act_names']:
                act_filters.append({'acts': {'$regex': act, '$options': 'i'}})
            if act_filters:
                filters['$or'] = act_filters

        return filters if filters else None

    def _entity_based_graph_search(self, entities: Dict[str, List[str]]) -> List[Dict[str, Any]]:
        """Perform graph search based on extracted entities."""
        results = []

        # Search by judge names
        for judge in entities['judge_names']:
            judge_results = self.graph_store.query_graph(f"cases by judge {judge}")
            results.extend(judge_results)

        # Search by act names
        for act in entities['act_names']:
            act_results = self.graph_store.query_graph(f"cases under act {act}")
            results.extend(act_results)

        # Search by case IDs
        for case_id in entities['case_ids']:
            cited_results = self.graph_store.query_graph(f"cases cited by {case_id}")
            citing_results = self.graph_store.query_graph(f"cases citing {case_id}")
            results.extend(cited_results)
            results.extend(citing_results)

        return results

    def _synthesize_vector_only(self, query: str, vector_results: List[Dict[str, Any]]) -> str:
        """Synthesize answer from vector search results only."""
        if not vector_results:
            return "No relevant legal information found in the knowledge base for this query."

        # Prepare context from vector results
        context_parts = []
        for result in vector_results[:5]:  # Use top 5 results
            content = result['content'][:800]  # Limit content length
            context_parts.append(f"Document: {content}")

        context = "\n\n".join(context_parts)

        # Use LLM to synthesize coherent answer
        synthesis_prompt = f"""
        Based on the following legal documents, provide a clear, comprehensive answer to the query: "{query}"

        Legal Documents:
        {context}

        Instructions:
        - Provide a direct, helpful answer in clear paragraphs
        - Use proper legal terminology but explain complex concepts
        - Structure the response logically with introduction, main points, and conclusion if applicable
        - Be concise but comprehensive
        - If the documents don't fully answer the query, note the limitations
        - Do not mention the source documents in the answer itself

        Answer:
        """

        try:
            response = self.llm.invoke(synthesis_prompt)
            return response.content.strip()
        except Exception as e:
            logger.error(f"LLM synthesis failed: {e}")
            # Fallback to basic synthesis
            return f"Based on available legal information: {vector_results[0]['content'][:500]}..."

    def _synthesize_graph_only(self, query: str, graph_results: List[Dict[str, Any]]) -> str:
        """Synthesize answer from graph search results only."""
        if not graph_results:
            return "No relevant legal relationships or precedents found in the knowledge graph."

        # Prepare context from graph results
        context_parts = []
        for result in graph_results[:5]:
            if 'title' in result:
                context_parts.append(f"Case: {result['title']}")
            if 'case_id' in result:
                context_parts.append(f"Case ID: {result['case_id']}")
            if 'citation_type' in result:
                context_parts.append(f"Relationship: {result['citation_type']}")

        context = "\n".join(context_parts)

        # Use LLM to synthesize coherent answer
        synthesis_prompt = f"""
        Based on the following legal case relationships and precedents, provide a clear answer to the query: "{query}"

        Legal Relationships Found:
        {context}

        Instructions:
        - Explain the legal relationships and precedents clearly
        - Structure the response in coherent paragraphs
        - Focus on how these cases relate to the query
        - Be concise but informative
        - If relationships are not directly relevant, explain why

        Answer:
        """

        try:
            response = self.llm.invoke(synthesis_prompt)
            return response.content.strip()
        except Exception as e:
            logger.error(f"LLM synthesis failed: {e}")
            return f"Found {len(graph_results)} related legal cases and relationships in the knowledge graph."

    def _synthesize_hybrid(self, query: str, vector_results: List[Dict[str, Any]],
                          graph_results: List[Dict[str, Any]], routing_info: Dict[str, Any]) -> str:
        """Synthesize answer from both vector and graph results."""
        # Prepare combined context
        context_parts = []

        # Add vector results
        if vector_results:
            context_parts.append("SEMANTIC SEARCH RESULTS:")
            for result in vector_results[:3]:
                context_parts.append(f"Document: {result['content'][:600]}")

        # Add graph results
        if graph_results:
            context_parts.append("\nLEGAL RELATIONSHIPS:")
            for result in graph_results[:3]:
                if 'title' in result:
                    context_parts.append(f"Related Case: {result['title']}")
                if 'case_id' in result:
                    context_parts.append(f"Case ID: {result['case_id']}")
                if 'citation_type' in result:
                    context_parts.append(f"Relationship: {result['citation_type']}")

        context = "\n\n".join(context_parts)

        # Use LLM to synthesize coherent answer
        synthesis_prompt = f"""
        Based on the following combined legal information from documents and case relationships, provide a clear, comprehensive answer to the query: "{query}"

        Legal Information:
        {context}

        Instructions:
        - Provide a direct, helpful answer in clear paragraphs and sentences
        - Integrate information from both semantic search and legal relationships
        - Structure the response logically with proper legal reasoning
        - Be concise but comprehensive
        - Use proper legal terminology with explanations
        - Focus on practical advice and legal principles
        - End with appropriate caveats or next steps if applicable

        Answer:
        """

        try:
            response = self.llm.invoke(synthesis_prompt)
            return response.content.strip()
        except Exception as e:
            logger.error(f"LLM synthesis failed: {e}")
            # Fallback to basic synthesis
            synthesis = "Based on available legal information:\n\n"
            if vector_results:
                synthesis += f"Found {len(vector_results)} relevant documents.\n"
            if graph_results:
                synthesis += f"Found {len(graph_results)} related legal cases.\n"
            return synthesis

    def _synthesize_complex(self, query: str, vector_results: List[Dict[str, Any]],
                           graph_results: List[Dict[str, Any]]) -> str:
        """Synthesize complex multi-step legal reasoning using LLM."""
        try:
            # Prepare context from results
            vector_context = ""
            if vector_results:
                vector_context = "\n".join([
                    f"Document {i+1}: {r.get('content', '')[:500]}..."
                    for i, r in enumerate(vector_results[:3])
                ])

            graph_context = ""
            if graph_results:
                graph_context = "\n".join([
                    f"Case {i+1}: {str(r)[:300]}..."
                    for i, r in enumerate(graph_results[:3])
                ])

            # Create LLM prompt for complex synthesis
            prompt = f"""You are a legal expert synthesizing complex legal information. Provide a comprehensive, coherent analysis in proper paragraphs.

Query: {query}

Vector Search Results:
{vector_context}

Graph Search Results:
{graph_context}

Instructions:
- Provide a clear, comprehensive legal analysis in proper paragraphs
- Synthesize information from both vector and graph results
- Focus on legal principles, precedents, and implications
- Structure your response with clear sections if needed
- Be professional and authoritative
- Include relevant legal citations or references where applicable
- Explain complex legal concepts clearly

Analysis:"""

            # Generate synthesis using LLM
            response = self.llm.invoke(prompt)
            synthesis = response.content.strip()

            # Add status information
            status = f"Analysis based on {len(vector_results)} documents and {len(graph_results)} related cases."
            return f"{status}\n\n{synthesis}"

        except Exception as e:
            logger.error(f"Error in complex synthesis: {e}")
            # Fallback to basic synthesis
            synthesis = f"Complex legal analysis for: {query}\n"
            if vector_results:
                synthesis += f"Found {len(vector_results)} relevant documents.\n"
            if graph_results:
                synthesis += f"Found {len(graph_results)} related legal cases.\n"
            return synthesis

    def _extract_legal_themes(self, content_list: List[str]) -> List[str]:
        """Extract common legal themes from content (simplified implementation)."""
        themes = []
        common_terms = ['precedent', 'jurisdiction', 'interpretation', 'constitutional', 'statutory']

        for term in common_terms:
            if any(term.lower() in content.lower() for content in content_list):
                themes.append(f"Discusses {term} principles")

        return themes if themes else ["General legal analysis"]

    def research(self, query: str) -> Dict[str, Any]:
        """
        Perform legal research using the agentic RAG pipeline.

        Args:
            query: The legal research query

        Returns:
            Dictionary containing the answer and reasoning steps
        """
        logger.info(f"Starting legal research for query: {query}")

        # Initialize state
        initial_state = {
            'query': query,
            'query_type': QueryType.HYBRID,  # Default
            'routing_info': {},
            'extracted_entities': {},
            'vector_results': [],
            'graph_results': [],
            'synthesized_answer': '',
            'reasoning_steps': [],
            'final_answer': ''
        }

        try:
            # Run the agent graph
            result = self.graph.invoke(initial_state)

            return {
                'query': query,
                'answer': result['final_answer'],
                'reasoning_steps': result['reasoning_steps'],
                'query_type': result['query_type'].value,
                'sources': {
                    'vector_results': len(result['vector_results']),
                    'graph_results': len(result['graph_results'])
                },
                'confidence': result['routing_info'].get('confidence', 0.5)
            }

        except Exception as e:
            logger.error(f"Research failed: {e}")
            return {
                'query': query,
                'answer': f"Error during research: {str(e)}",
                'reasoning_steps': ['Research failed due to error'],
                'error': str(e)
            }

    def _process_scraped_data(self, scraped_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Process and structure scraped data for integration."""
        processed = []

        for item in scraped_data:
            processed_item = {
                'title': item.get('title', 'Unknown Title'),
                'content': item.get('content', ''),
                'url': item.get('url', ''),
                'source': item.get('source', 'Web Scraping'),
                'timestamp': item.get('timestamp', datetime.now().isoformat()),
                'relevance_score': item.get('relevance_score', 0.5)
            }
            processed.append(processed_item)

        return processed

    def _integrate_scraped_data(self, current_synthesis: str, scraped_data: List[Dict[str, Any]]) -> str:
        """Integrate scraped data with existing synthesis."""
        if not scraped_data:
            return current_synthesis

        integrated = current_synthesis + "\n\nADDITIONAL INFORMATION FROM WEB SOURCES:\n\n"

        for i, item in enumerate(scraped_data[:3], 1):  # Top 3 scraped results
            integrated += f"{i}. {item['title']}\n"
            integrated += f"   Content: {item['content'][:400]}...\n"
            integrated += f"   Source: {item['url']}\n"
            integrated += f"   Relevance: {item['relevance_score']:.2f}\n\n"

        return integrated

    def close(self):
        """Clean up resources."""
        try:
            self.graph_store.close()
        except:
            pass


class MarsChatbot:
    """Interactive legal research chatbot named Mars."""

    def __init__(self):
        self.agent = LegalAgent()
        self.conversation_history = []
        self.session_start_time = datetime.now()

        # Welcome message
        self.welcome_message = """
Hello! I'm Mars, your AI legal research assistant.

I can help you with:
• Legal case research and analysis
• Understanding court judgments and precedents
• Finding relevant acts, sections, and legal principles
• Analyzing legal relationships and citations

Type your legal question or 'quit' to exit.
Type 'help' for more information.
Type 'clear' to start a new conversation.
"""

        # Help message
        self.help_message = """
Mars Legal Assistant - Help

COMMANDS:
• quit/exit - End the conversation
• clear - Start a new conversation
• help - Show this help message
• history - Show conversation history

LEGAL RESEARCH:
• Ask questions about specific cases, acts, or legal principles
• Mention court names, case numbers, or legal topics
• I can search through legal databases and provide analysis

EXAMPLES:
• "What are the key principles in breach of contract cases?"
• "Explain section 73 of the Indian Contract Act"
• "Find cases related to constitutional law in the Supreme Court"
• "What precedents exist for freedom of speech under Article 19?"

I'm powered by advanced AI and comprehensive legal databases.
"""

    def start_chat(self):
        """Start the interactive chat session."""
        print(self.welcome_message)

        while True:
            try:
                # Get user input
                user_input = input("\nYou: ").strip()

                if not user_input:
                    continue

                # Handle commands
                if user_input.lower() in ['quit', 'exit', 'bye']:
                    print("\nMars: Goodbye! Thanks for using legal research assistance.")
                    break

                elif user_input.lower() == 'help':
                    print(self.help_message)
                    continue

                elif user_input.lower() == 'clear':
                    self.conversation_history = []
                    self.session_start_time = datetime.now()
                    print("\nMars: Conversation history cleared. Starting fresh!")
                    continue

                elif user_input.lower() == 'history':
                    self.show_history()
                    continue

                # Process legal query
                print("Mars: Let me research that for you...")
                response = self.process_query(user_input)

                # Add to conversation history
                self.conversation_history.append({
                    'timestamp': datetime.now(),
                    'user': user_input,
                    'mars': response
                })

                # Display response
                print(f"\n{response}")

            except KeyboardInterrupt:
                print("\n\nMars: Session interrupted. Goodbye!")
                break
            except Exception as e:
                print(f"\nError: {str(e)}")
                logger.error(f"Chat error: {e}")

    def process_query(self, query: str) -> str:
        """Process a legal research query and return formatted response."""
        # First check if this is a law-related query
        if not self._is_law_related_query(query):
            return "I'm Mars, your legal research assistant. I can only help with questions related to law, legal cases, court judgments, acts, sections, and legal principles.\n\nPlease ask me something about:\n• Legal cases and precedents\n• Court judgments and decisions\n• Indian laws, acts, and sections\n• Legal principles and interpretations\n\nFor example: \"What are the key principles in breach of contract cases?\" or \"Explain section 73 of the Indian Contract Act\""

        try:
            # Use the legal agent to research
            result = self.agent.research(query)

            # Format the response
            response = f"Query: {result['query']}\n"
            response += f"Analysis Type: {result['query_type']}\n\n"

            # Add reasoning if available and not too verbose
            if 'reasoning_steps' in result and len(result['reasoning_steps']) > 0:
                response += "Analysis Steps:\n"
                for i, step in enumerate(result['reasoning_steps'][:3], 1):  # Show first 3 steps
                    response += f"   {i}. {step}\n"
                if len(result['reasoning_steps']) > 3:
                    response += f"   ... and {len(result['reasoning_steps']) - 3} more steps\n"
                response += "\n"

            # Main answer
            response += f"Answer:\n{result['answer']}\n"

            # Sources summary
            if 'sources' in result:
                sources = result['sources']
                response += f"\nSources: {sources['vector_results']} documents, {sources['graph_results']} relationships"

            # Confidence if available
            if 'confidence' in result and result['confidence'] > 0:
                confidence_pct = int(result['confidence'] * 100)
                response += f" | Confidence: {confidence_pct}%"

            return response

        except Exception as e:
            logger.error(f"Query processing failed: {e}")
            return f"Sorry, I encountered an error while researching: {str(e)}\n\nPlease try rephrasing your question or check if all required API keys are configured."

    def _is_law_related_query(self, query: str) -> bool:
        """Check if the query is related to law/legal topics."""
        query_lower = query.lower().strip()
        
        # Remove common punctuation and extra spaces
        import re
        query_lower = re.sub(r'[^\w\s]', '', query_lower)
        
        # Very short queries (like "hi", "hello", "thanks") are not law-related
        if len(query_lower.split()) <= 2:
            short_non_law = ['hi', 'hello', 'hey', 'thanks', 'thank you', 'bye', 'goodbye', 'yes', 'no', 'ok', 'okay']
            if any(word in query_lower for word in short_non_law):
                return False
        
        # Law-related keywords
        law_keywords = [
            'law', 'legal', 'court', 'judge', 'justice', 'case', 'act', 'section', 'constitution',
            'contract', 'breach', 'tort', 'criminal', 'civil', 'supreme', 'high court', 'delhi',
            'bombay', 'madras', 'calcutta', 'article', 'ipc', 'crpc', 'cpc', 'evidence', 'property',
            'family', 'divorce', 'marriage', 'adoption', 'succession', 'company', 'corporate',
            'tax', 'income tax', 'gst', 'environmental', 'labor', 'employment', 'arbitration',
            'mediation', 'litigation', 'appeal', 'revision', 'writ', 'petition', 'suit', 'plaint',
            'defendant', 'plaintiff', 'petitioner', 'respondent', 'advocate', 'lawyer', 'attorney',
            'jurisdiction', 'venue', 'limitation', 'prescription', 'precedent', 'stare decisis',
            'ratio decidendi', 'obiter dicta', 'judgment', 'decree', 'order', 'sentence', 'bail',
            'arrest', 'warrant', 'summons', 'notice', 'citation', 'reference', 'statute', 'code',
            'ordinance', 'regulation', 'rule', 'bye-law', 'notification', 'circular', 'guideline'
        ]
        
        # Check if query contains any law-related keywords
        query_words = set(query_lower.split())
        law_words = set(law_keywords)
        
        # Exact matches
        if query_words & law_words:
            return True
            
        # Partial matches (word contains law keyword)
        for word in query_words:
            for law_word in law_words:
                if law_word in word or word in law_word:
                    return True
        
        # Check for legal patterns (like "section 123", "article 14", etc.)
        legal_patterns = [
            r'section\s+\d+',  # "section 123"
            r'article\s+\d+',  # "article 14"
            r'case\s+\w+',     # "case ABC"
            r'\d+\s+ipc',      # "123 IPC"
            r'\d+\s+crpc',     # "125 CrPC"
            r'\d+\s+cpc',      # "151 CPC"
        ]
        
        import re
        for pattern in legal_patterns:
            if re.search(pattern, query_lower):
                return True
        
        return False

    def show_history(self):
        """Display conversation history."""
        if not self.conversation_history:
            print("\nNo conversation history yet.")
            return

        print(f"\nConversation History ({len(self.conversation_history)} exchanges):")
        print("=" * 60)

        for i, exchange in enumerate(self.conversation_history, 1):
            timestamp = exchange['timestamp'].strftime('%H:%M:%S')
            user_msg = exchange['user'][:50] + "..." if len(exchange['user']) > 50 else exchange['user']

            print(f"{i}. [{timestamp}] You: {user_msg}")

        print(f"\nSession started: {self.session_start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    def get_stats(self) -> Dict[str, Any]:
        """Get conversation statistics."""
        return {
            'total_exchanges': len(self.conversation_history),
            'session_duration': (datetime.now() - self.session_start_time).total_seconds(),
            'session_start': self.session_start_time.isoformat()
        }
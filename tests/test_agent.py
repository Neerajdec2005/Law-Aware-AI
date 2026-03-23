"""
Tests for the agent components.
"""

import pytest
from unittest.mock import Mock, patch

from src.agent.query_router import QueryRouter, QueryType
from src.agent.legal_agent import LegalAgent


class TestQueryRouter:
    """Test the query routing functionality."""

    def test_route_vector_query(self):
        """Test routing a semantic/vector query."""
        router = QueryRouter()

        query = "What is the meaning of Section 302 IPC?"
        query_type, routing_info = router.route_query(query)

        # This query has both semantic and legal entity components
        assert query_type == QueryType.HYBRID
        assert 'reason' in routing_info
        assert routing_info['confidence'] > 0

    def test_route_graph_query(self):
        """Test routing a relational/graph query."""
        router = QueryRouter()

        query = "Show me cases decided by Justice Singh"
        query_type, routing_info = router.route_query(query)

        assert query_type in [QueryType.GRAPH_ONLY, QueryType.HYBRID]
        assert 'reason' in routing_info

    def test_route_hybrid_query(self):
        """Test routing a hybrid query."""
        router = QueryRouter()

        query = "Explain the interpretation of Section 302 IPC in cases decided by Justice Singh"
        query_type, routing_info = router.route_query(query)

        # This query focuses on legal relationships
        assert query_type == QueryType.GRAPH_ONLY
        assert 'reason' in routing_info

    def test_route_complex_query(self):
        """Test routing a complex reasoning query."""
        router = QueryRouter()

        query = "Compare the approaches in Bachan Singh vs State of Punjab and other death penalty cases"
        query_type, routing_info = router.route_query(query)

        assert query_type == QueryType.COMPLEX
        assert routing_info['confidence'] > 0.8

    def test_extract_entities(self):
        """Test entity extraction from queries."""
        router = QueryRouter()

        query = "Cases decided by Justice A.K. Singh under Indian Penal Code Section 302"
        entities = router.extract_entities(query)

        assert 'judge_names' in entities
        assert 'act_names' in entities
        assert 'Indian Penal Code' in entities['act_names']
        assert len(entities['keywords']) > 0


class TestLegalAgent:
    """Test the legal agent functionality."""

    @patch('src.agent.legal_agent.ChatGroq')
    @patch('src.agent.legal_agent.ChromaVectorStore')
    @patch('src.agent.legal_agent.GraphPopulationPipeline')
    def test_agent_initialization(self, mock_graph, mock_vector, mock_llm):
        """Test agent initialization."""
        # Mock the settings to avoid dependency issues
        with patch('src.agent.legal_agent.settings') as mock_settings:
            mock_settings.groq_model = "llama3-8b-8192"
            mock_settings.temperature = 0.1
            mock_settings.groq_api_key = "test_key"

            agent = LegalAgent()

            assert agent.router is not None
            assert agent.vector_store is not None
            assert agent.graph_store is not None
            assert agent.llm is not None
            assert agent.graph is not None

    @patch('src.agent.legal_agent.ChatGroq')
    @patch('src.agent.legal_agent.ChromaVectorStore')
    @patch('src.agent.legal_agent.GraphPopulationPipeline')
    def test_simple_research(self, mock_graph, mock_vector, mock_llm):
        """Test basic research functionality."""
        # Mock the settings
        with patch('src.agent.legal_agent.settings') as mock_settings:
            mock_settings.groq_model = "llama3-8b-8192"
            mock_settings.temperature = 0.1
            mock_settings.openai_api_key = "test_key"

            # Mock the LLM response
            mock_llm_instance = Mock()
            mock_llm_instance.invoke.return_value = Mock(content="This is a test answer.")
            mock_llm.return_value = mock_llm_instance

            # Mock vector store
            mock_vector_instance = Mock()
            mock_vector_instance.similarity_search.return_value = []
            mock_vector.return_value = mock_vector_instance

            # Mock graph store
            mock_graph_instance = Mock()
            mock_graph_instance.query_graph.return_value = []
            mock_graph.return_value = mock_graph_instance

            agent = LegalAgent()
            result = agent.research("What is Section 302 IPC?")

            assert 'query' in result
            assert 'answer' in result
            assert 'reasoning_steps' in result
            assert result['query'] == "What is Section 302 IPC?"
            assert "test answer" in result['answer'].lower()


if __name__ == "__main__":
    pytest.main([__file__])
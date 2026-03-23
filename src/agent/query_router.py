"""
Query Router for Agentic RAG

Intelligently routes legal queries to appropriate data sources:
- Vector search (ChromaDB) for semantic similarity
- Graph queries (Neo4j) for relational information
- Combined queries for complex legal analysis
"""

import re
import logging
from typing import Dict, List, Any, Optional, Tuple
from enum import Enum

from config.settings import settings

logger = logging.getLogger(__name__)


class QueryType(Enum):
    """Types of legal queries that can be routed."""
    VECTOR_ONLY = "vector_only"  # Pure semantic search
    GRAPH_ONLY = "graph_only"   # Pure relational queries
    HYBRID = "hybrid"          # Both vector and graph
    COMPLEX = "complex"        # Multi-step reasoning required


class QueryRouter:
    """Routes legal queries to appropriate data sources based on content analysis."""

    def __init__(self):
        # Keywords that indicate graph queries
        self.graph_keywords = {
            'judge', 'justice', 'judges', 'bench', 'division', 'single',
            'act', 'section', 'article', 'code', 'law', 'statute',
            'case', 'precedent', 'citation', 'cited', 'citing', 'references',
            'party', 'plaintiff', 'defendant', 'appellant', 'respondent',
            'court', 'supreme', 'high', 'district', 'tribunal',
            'relationship', 'connected', 'related', 'similar'
        }

        # Keywords that indicate vector/semantic queries
        self.vector_keywords = {
            'meaning', 'interpretation', 'explain', 'what', 'how',
            'summary', 'overview', 'analysis', 'discuss', 'describe',
            'similar', 'like', 'comparable', 'example', 'instance'
        }

        # Keywords that indicate complex reasoning
        self.complex_keywords = {
            'synthesize', 'compare', 'contrast', 'evaluate', 'assess',
            'recommend', 'advice', 'strategy', 'approach', 'consider',
            'implications', 'consequences', 'impact', 'effect',
            'precedence', 'binding', 'persuasive', 'distinguish'
        }

        # Specific query patterns
        self.graph_patterns = [
            re.compile(r'cases?\s+(?:by|under|involving|with)\s+', re.IGNORECASE),
            re.compile(r'(?:judge|justice)\s+\w+', re.IGNORECASE),
            re.compile(r'(?:act|section|article)\s+\d+', re.IGNORECASE),
            re.compile(r'cited\s+by|citing\s+', re.IGNORECASE),
            re.compile(r'related\s+to|connected\s+to', re.IGNORECASE),
        ]

        self.vector_patterns = [
            re.compile(r'(?:what|how|why)\s+(?:is|are|does)', re.IGNORECASE),
            re.compile(r'explain|describe|summarize', re.IGNORECASE),
            re.compile(r'similar\s+to|like\s+', re.IGNORECASE),
        ]

        self.complex_patterns = [
            re.compile(r'compare|contrast|evaluate|assess', re.IGNORECASE),
            re.compile(r'(?:should|recommend|advice)', re.IGNORECASE),
            re.compile(r'(?:legal\s+)?strategy|approach', re.IGNORECASE),
        ]

    def route_query(self, query: str) -> Tuple[QueryType, Dict[str, Any]]:
        """
        Analyze a legal query and determine the best routing strategy.

        Args:
            query: The legal query to analyze

        Returns:
            Tuple of (query_type, routing_info)
        """
        query_lower = query.lower()

        # Check for complex reasoning patterns first
        if self._matches_patterns(query, self.complex_patterns):
            return QueryType.COMPLEX, {
                'reason': 'Complex legal reasoning required',
                'confidence': 0.9
            }

        # Count keyword matches
        graph_score = self._calculate_keyword_score(query_lower, self.graph_keywords)
        vector_score = self._calculate_keyword_score(query_lower, self.vector_keywords)
        complex_score = self._calculate_keyword_score(query_lower, self.complex_keywords)

        # Check for specific patterns
        graph_pattern_match = self._matches_patterns(query, self.graph_patterns)
        vector_pattern_match = self._matches_patterns(query, self.vector_patterns)

        # Determine query type based on scores and patterns
        if graph_pattern_match or graph_score > vector_score + 0.3:
            if vector_score > 0.2:
                return QueryType.HYBRID, {
                    'reason': 'Query has both relational and semantic components',
                    'graph_weight': 0.7,
                    'vector_weight': 0.3,
                    'confidence': 0.8
                }
            else:
                return QueryType.GRAPH_ONLY, {
                    'reason': 'Query focuses on legal relationships and entities',
                    'confidence': 0.9
                }

        elif vector_pattern_match or vector_score > graph_score + 0.3:
            return QueryType.VECTOR_ONLY, {
                'reason': 'Query requires semantic understanding',
                'confidence': 0.8
            }

        else:
            # Default to hybrid for balanced queries
            return QueryType.HYBRID, {
                'reason': 'Query benefits from both semantic and relational search',
                'graph_weight': 0.5,
                'vector_weight': 0.5,
                'confidence': 0.7
            }

    def _calculate_keyword_score(self, query: str, keywords: set) -> float:
        """Calculate how well a query matches a set of keywords."""
        words = set(query.split())
        matches = words.intersection(keywords)
        return len(matches) / len(words) if words else 0

    def _matches_patterns(self, query: str, patterns: List[re.Pattern]) -> bool:
        """Check if query matches any of the given patterns."""
        return any(pattern.search(query) for pattern in patterns)

    def extract_entities(self, query: str) -> Dict[str, List[str]]:
        """
        Extract legal entities mentioned in the query for targeted search.

        Args:
            query: The legal query

        Returns:
            Dictionary of extracted entities
        """
        entities = {
            'case_ids': [],
            'judge_names': [],
            'act_names': [],
            'court_names': [],
            'keywords': []
        }

        # Extract case IDs (common patterns)
        case_patterns = [
            re.compile(r'\b\w+_\d{4}_\d+\b'),  # SC_2023_001
            re.compile(r'\b\w+\.\s*\d+/\d+\b'),  # CRL.A. 123/2023
        ]
        for pattern in case_patterns:
            entities['case_ids'].extend(pattern.findall(query))

        # Extract judge names (Justice/Justice patterns)
        judge_pattern = re.compile(r'(?:Justice|Hon\'ble\s+Justice)\s+[\w\s]+?(?=\s*(?:and|,|$))', re.IGNORECASE)
        entities['judge_names'] = judge_pattern.findall(query)

        # Extract act names
        act_pattern = re.compile(r'(?:Indian\s+)?(?:Penal\s+Code|Code\s+of\s+Criminal\s+Procedure|Civil\s+Procedure\s+Code|Evidence\s+Act|Contract\s+Act)', re.IGNORECASE)
        entities['act_names'] = act_pattern.findall(query)

        # Extract court names
        court_pattern = re.compile(r'(?:Supreme\s+Court|High\s+Court|District\s+Court)\s+of\s+[\w\s]+', re.IGNORECASE)
        entities['court_names'] = court_pattern.findall(query)

        # Extract general keywords for vector search
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'shall'}
        words = [word.lower() for word in query.split() if word.lower() not in stop_words and len(word) > 2]
        entities['keywords'] = list(set(words))

        return entities
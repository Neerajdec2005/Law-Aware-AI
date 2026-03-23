"""
Graph Population Pipeline

Processes legal document data and populates the Neo4j knowledge graph
with cases, judges, acts, precedents, and their relationships.
"""

import json
import logging
from typing import Dict, List, Any, Optional
from pathlib import Path
from datetime import datetime

from .neo4j_graph import (
    LegalKnowledgeGraph, CaseNode, JudgeNode, ActNode,
    PrecedentNode, PartyNode, CitationNode
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GraphPopulationPipeline:
    """Pipeline for populating the legal knowledge graph from processed documents."""

    def __init__(self):
        self.graph = LegalKnowledgeGraph()
        self.graph.create_constraints()

    def query_graph(self, query: str) -> List[Dict[str, Any]]:
        """Query the knowledge graph using natural language."""
        # Simple keyword-based query routing
        query_lower = query.lower()
        
        # Route to appropriate query method
        if any(word in query_lower for word in ['judge', 'justice', 'judged by']):
            # Judge-related queries
            judge_name = self._extract_judge_name(query)
            if judge_name:
                return self._query_judge_cases(judge_name)
        
        elif any(word in query_lower for word in ['act', 'section', 'statute']):
            # Act-related queries
            act_name = self._extract_act_name(query)
            if act_name:
                return self._query_act_cases(act_name)
        
        elif any(word in query_lower for word in ['cited', 'citation', 'references']):
            # Citation queries
            case_id = self._extract_case_id(query)
            if case_id:
                citations = self.graph.get_case_citations(case_id)
                return self._format_citations(citations)
        
        elif any(word in query_lower for word in ['related', 'similar']):
            # Related cases
            case_id = self._extract_case_id(query)
            if case_id:
                return self.graph.find_related_cases(case_id)
        
        # Default: search by criteria
        return self._natural_language_search(query)

    def _extract_judge_name(self, query: str) -> Optional[str]:
        """Extract judge name from query."""
        # Simple extraction - look for common judge patterns
        words = query.split()
        for i, word in enumerate(words):
            if word.lower() in ['judge', 'justice', 'honorable', 'mr', 'mrs', 'ms']:
                # Get the next few words as judge name
                name_parts = []
                j = i + 1
                while j < len(words) and not words[j].lower() in ['case', 'cases', 'court', 'act']:
                    name_parts.append(words[j])
                    j += 1
                    if len(name_parts) >= 3:  # Max 3 words for name
                        break
                if name_parts:
                    return ' '.join(name_parts)
        return None

    def _extract_act_name(self, query: str) -> Optional[str]:
        """Extract act name from query."""
        # Look for "act" followed by name
        act_index = query.lower().find('act')
        if act_index != -1:
            # Get text after "act"
            after_act = query[act_index + 3:].strip()
            # Take first meaningful part
            words = after_act.split()[:4]  # Max 4 words
            return ' '.join(words)
        return None

    def _extract_case_id(self, query: str) -> Optional[str]:
        """Extract case ID from query."""
        # Look for patterns like "case ABC123" or "ABC v XYZ"
        import re
        # Simple pattern matching
        patterns = [
            r'case\s+([A-Z0-9]+)',  # "case ABC123"
            r'([A-Z0-9]+)\s+v\s+[A-Z0-9]+',  # "ABC v XYZ"
        ]
        for pattern in patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                return match.group(1)
        return None

    def _query_judge_cases(self, judge_name: str) -> List[Dict[str, Any]]:
        """Query cases by judge."""
        return self.graph.search_cases_by_criteria({'judge': judge_name})

    def _query_act_cases(self, act_name: str) -> List[Dict[str, Any]]:
        """Query cases by act."""
        return self.graph.search_cases_by_criteria({'act': act_name})

    def _format_citations(self, citations: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Format citation data."""
        results = []
        for case_id in citations.get('cited_cases', []):
            results.append({
                'type': 'cited_case',
                'case_id': case_id,
                'relationship': 'cited by this case'
            })
        for case_id in citations.get('citing_cases', []):
            results.append({
                'type': 'citing_case', 
                'case_id': case_id,
                'relationship': 'cites this case'
            })
        return results

    def _natural_language_search(self, query: str) -> List[Dict[str, Any]]:
        """Fallback natural language search."""
        # Try to extract keywords and search
        keywords = query.lower().split()
        
        # Look for court names
        courts = ['supreme', 'high court', 'delhi', 'bombay', 'madras', 'calcutta']
        for court in courts:
            if court in ' '.join(keywords):
                return self.graph.search_cases_by_criteria({'court': court.title() + ' Court'})
        
        # Look for years
        for word in keywords:
            if word.isdigit() and len(word) == 4 and 1950 <= int(word) <= 2025:
                return self.graph.search_cases_by_criteria({'year': int(word)})
        
        # Default empty result
        return []

    def process_document(self, processed_data: Dict[str, Any]) -> Dict[str, Any]:
        """Process a single document and add to graph."""
        try:
            metadata = processed_data['metadata']
            entities = processed_data.get('entities', {})
            sections = processed_data.get('sections', [])
            summary = processed_data.get('summary', '')

            # Create case node
            case_id = self._generate_case_id(metadata, entities)
            case_node = self._create_case_node(metadata, entities, summary)
            self.graph.create_case(case_node)

            # Create related nodes and relationships
            self._create_related_nodes(case_id, entities, sections)

            # Extract and create relationships from text
            relationships = self._extract_relationships_from_text(
                processed_data['text'], entities
            )
            self.graph.create_relationships(case_id, entities, relationships)

            result = {
                'success': True,
                'case_id': case_id,
                'nodes_created': self._count_entities(entities),
                'relationships_created': len(relationships)
            }

            logger.info(f"Successfully processed document: {case_id}")
            return result

        except Exception as e:
            logger.error(f"Document processing failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'document_title': processed_data.get('metadata', {}).get('title', 'unknown')
            }

    def _generate_case_id(self, metadata: Dict[str, Any], entities: Dict[str, List[str]]) -> str:
        """Generate a unique case ID."""
        # Try to use case number from entities
        case_numbers = entities.get('case_numbers', [])
        if case_numbers:
            return case_numbers[0].replace(' ', '_').replace('.', '').lower()

        # Fallback to title-based ID
        title = metadata.get('title', 'unknown_case')
        return title.replace(' ', '_').replace('.', '').lower()[:50]

    def _create_case_node(self, metadata: Dict[str, Any], entities: Dict[str, List[str]],
                         summary: str) -> CaseNode:
        """Create a CaseNode from document data."""
        case_id = self._generate_case_id(metadata, entities)

        # Determine case type from title/entities
        case_type = self._classify_case_type(metadata.get('title', ''), entities)

        # Determine jurisdiction
        jurisdiction = self._determine_jurisdiction(entities.get('court_names', []))

        return CaseNode(
            case_id=case_id,
            title=metadata.get('title', 'Unknown Case'),
            court_name=entities.get('court_names', ['Unknown'])[0],
            bench_type=self._determine_bench_type(entities.get('judge_names', [])),
            judgment_date=metadata.get('creation_date'),
            citation=entities.get('citation_references', [''])[0] if entities.get('citation_references') else None,
            summary=summary,
            case_type=case_type,
            jurisdiction=jurisdiction
        )

    def _classify_case_type(self, title: str, entities: Dict[str, List[str]]) -> str:
        """Classify the type of legal case."""
        title_lower = title.lower()
        acts = entities.get('act_references', [])

        # Criminal cases
        if any(keyword in title_lower for keyword in ['criminal', 'murder', 'theft', 'rape', 'assault']):
            return 'criminal'
        if any('penal code' in act.lower() for act in acts):
            return 'criminal'
        if any('ipc' in act.lower() for act in acts):
            return 'criminal'

        # Civil cases
        if any(keyword in title_lower for keyword in ['civil', 'contract', 'property', 'suit']):
            return 'civil'

        # Constitutional cases
        if any(keyword in title_lower for keyword in ['constitution', 'fundamental rights', 'article']):
            return 'constitutional'

        # Administrative cases
        if any(keyword in title_lower for keyword in ['writ', 'mandamus', 'certiorari', 'prohibition']):
            return 'administrative'

        return 'unknown'

    def _determine_jurisdiction(self, court_names: List[str]) -> str:
        """Determine the jurisdiction level."""
        for court in court_names:
            court_lower = court.lower()
            if 'supreme' in court_lower:
                return 'supreme_court'
            if 'high court' in court_lower:
                return 'high_court'
            if 'district' in court_lower or 'sessions' in court_lower:
                return 'district_court'
            if 'tribunal' in court_lower:
                return 'tribunal'

        return 'unknown'

    def _determine_bench_type(self, judge_names: List[str]) -> str:
        """Determine if it's a single bench or division bench."""
        if len(judge_names) > 1:
            return 'division_bench'
        elif len(judge_names) == 1:
            return 'single_bench'
        else:
            return 'unknown'

    def _create_related_nodes(self, case_id: str, entities: Dict[str, List[str]],
                            sections: List[Dict[str, str]]):
        """Create related nodes (judges, acts, parties) and their relationships."""

        # Create judge nodes
        for judge_name in entities.get('judge_names', []):
            judge_id = f"judge_{judge_name.replace(' ', '_').lower()}"
            judge_node = JudgeNode(
                judge_id=judge_id,
                name=judge_name,
                court=entities.get('court_names', ['Unknown'])[0]
            )
            self.graph.create_judge(judge_node)

        # Create act nodes
        for act_ref in entities.get('act_references', []):
            act_id = f"act_{act_ref.replace(' ', '_').replace(',', '').lower()}"
            act_node = ActNode(
                act_id=act_id,
                name=act_ref
            )
            self.graph.create_act(act_node)

        # Create party nodes
        for party_name in entities.get('party_names', []):
            party_id = f"party_{party_name.replace(' ', '_').lower()}"
            party_node = PartyNode(
                party_id=party_id,
                name=party_name
            )
            self.graph.create_party(party_node)

    def _extract_relationships_from_text(self, text: str, entities: Dict[str, List[str]]) -> Dict[str, Any]:
        """Extract relationships from the document text."""
        relationships = {
            'act_context': {},
            'cited_cases': [],
            'precedents': []
        }

        # Extract act-section relationships
        lines = text.split('\n')
        current_act = None

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Check for act references
            for act in entities.get('act_references', []):
                if act.lower() in line.lower():
                    current_act = act
                    break

            # Check for section references
            for section in entities.get('section_references', []):
                if section in line and current_act:
                    relationships['act_context'][section] = current_act

        # Extract cited cases (simplified)
        for citation in entities.get('citation_references', []):
            if citation not in entities.get('case_numbers', []):
                relationships['cited_cases'].append(citation)

        return relationships

    def _count_entities(self, entities: Dict[str, List[str]]) -> int:
        """Count total entities found."""
        return sum(len(entity_list) for entity_list in entities.values())

    def batch_process_directory(self, processed_dir: str) -> List[Dict[str, Any]]:
        """Process all JSON files in a directory."""
        processed_dir = Path(processed_dir)
        results = []

        for json_file in processed_dir.glob("*.json"):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    pdf_data = json.load(f)

                result = self.process_document(pdf_data)
                results.append(result)

                if result['success']:
                    logger.info(f"Processed {json_file.name}: {result['nodes_created']} nodes, "
                              f"{result['relationships_created']} relationships")
                else:
                    logger.error(f"Failed to process {json_file.name}: {result['error']}")

            except Exception as e:
                logger.error(f"Failed to process {json_file}: {e}")
                results.append({
                    'success': False,
                    'error': str(e),
                    'file': str(json_file)
                })

        return results

    def batch_populate_from_directory(self, processed_dir: str) -> List[Dict[str, Any]]:
        """
        Populate the graph from all processed JSON files in a directory.

        Args:
            processed_dir: Directory containing processed JSON files

        Returns:
            List of processing results
        """
        processed_path = Path(processed_dir)
        if not processed_path.exists():
            logger.error(f"Directory not found: {processed_dir}")
            return []

        results = []
        json_files = list(processed_path.glob("*.json"))

        logger.info(f"Found {len(json_files)} JSON files to process for graph population")

        for json_file in json_files:
            try:
                logger.info(f"Processing {json_file.name} for graph population")
                with open(json_file, 'r', encoding='utf-8') as f:
                    pdf_data = json.load(f)

                result = self.process_document(pdf_data)
                result['file'] = json_file.name
                results.append(result)

            except Exception as e:
                logger.error(f"Failed to process {json_file}: {e}")
                results.append({
                    'success': False,
                    'error': str(e),
                    'file': json_file.name
                })

        return results

    def query_graph(self, query: str) -> List[Dict[str, Any]]:
        """
        Query the knowledge graph using natural language or Cypher-like queries.

        Args:
            query: Natural language query or Cypher query

        Returns:
            List of query results
        """
        try:
            # Simple query parsing for common patterns
            if "cases cited by" in query.lower():
                case_id = query.split("cited by")[-1].strip()
                return self._query_cited_cases(case_id)
            elif "cases citing" in query.lower():
                case_id = query.split("citing")[-1].strip()
                return self._query_citing_cases(case_id)
            elif "judge" in query.lower() and "cases" in query.lower():
                judge_name = query.replace("cases by judge", "").replace("judge", "").strip()
                return self._query_judge_cases(judge_name)
            elif "act" in query.lower() and "cases" in query.lower():
                act_name = query.replace("cases under act", "").replace("act", "").strip()
                return self._query_act_cases(act_name)
            else:
                # Fallback to Cypher query
                return self._execute_cypher_query(query)

        except Exception as e:
            logger.error(f"Graph query failed: {e}")
            return []

    def _query_cited_cases(self, case_id: str) -> List[Dict[str, Any]]:
        """Find cases cited by a given case."""
        query = """
        MATCH (c1:Case {case_id: $case_id})-[r:CITES]->(c2:Case)
        RETURN c2.case_id as case_id, c2.title as title, r.citation_type as citation_type
        """
        return self._execute_cypher_query(query, {"case_id": case_id})

    def _query_citing_cases(self, case_id: str) -> List[Dict[str, Any]]:
        """Find cases that cite a given case."""
        query = """
        MATCH (c1:Case)-[r:CITES]->(c2:Case {case_id: $case_id})
        RETURN c1.case_id as case_id, c1.title as title, r.citation_type as citation_type
        """
        return self._execute_cypher_query(query, {"case_id": case_id})

    def _query_judge_cases(self, judge_name: str) -> List[Dict[str, Any]]:
        """Find cases judged by a specific judge."""
        query = """
        MATCH (c:Case)-[:JUDGED_BY]->(j:Judge)
        WHERE j.name CONTAINS $judge_name
        RETURN c.case_id as case_id, c.title as title, c.judgment_date as date
        """
        return self._execute_cypher_query(query, {"judge_name": judge_name})

    def _query_act_cases(self, act_name: str) -> List[Dict[str, Any]]:
        """Find cases related to a specific act."""
        query = """
        MATCH (c:Case)-[:APPLIES]->(a:Act)
        WHERE a.name CONTAINS $act_name
        RETURN c.case_id as case_id, c.title as title, a.section as section
        """
        return self._execute_cypher_query(query, {"act_name": act_name})

    def _execute_cypher_query(self, query: str, parameters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Execute a raw Cypher query."""
        try:
            with self.driver.session() as session:
                result = session.run(query, parameters or {})
                return [dict(record) for record in result]
        except Exception as e:
            logger.error(f"Cypher query execution failed: {e}")
            return []

    def get_graph_stats(self) -> Dict[str, int]:
        """Get statistics about the knowledge graph."""
        try:
            with self.driver.session() as session:
                # Count nodes by type
                node_counts = {}
                for label in ["Case", "Judge", "Act", "Lawyer", "Court"]:
                    result = session.run(f"MATCH (n:{label}) RETURN count(n) as count")
                    count = result.single()["count"]
                    node_counts[label.lower()] = count

                # Count relationships by type
                rel_counts = {}
                for rel_type in ["JUDGED_BY", "CITES", "APPLIES", "REPRESENTS"]:
                    result = session.run(f"MATCH ()-[r:{rel_type}]->() RETURN count(r) as count")
                    count = result.single()["count"]
                    rel_counts[rel_type.lower()] = count

                return {
                    "nodes": node_counts,
                    "relationships": rel_counts,
                    "total_nodes": sum(node_counts.values()),
                    "total_relationships": sum(rel_counts.values())
                }
        except Exception as e:
            logger.error(f"Failed to get graph stats: {e}")
            return {}

    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive statistics about the populated graph."""
        graph_stats = self.graph.get_graph_statistics()

        # Add processing statistics
        stats = {
            'graph_statistics': graph_stats,
            'total_nodes': sum(graph_stats.get(key, 0) for key in
                             ['cases', 'judges', 'acts', 'precedents', 'parties']),
            'total_relationships': sum(graph_stats.get(key, 0) for key in
                                     ['judged_by_relationships', 'applies_relationships', 'cites_relationships'])
        }

        return stats
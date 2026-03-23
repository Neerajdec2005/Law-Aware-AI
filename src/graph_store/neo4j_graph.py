"""
Neo4j Knowledge Graph Models and Operations

Defines the data models and operations for the legal knowledge graph
storing relationships between cases, judges, acts, and precedents.
"""

from typing import List, Dict, Any, Optional, Set
from dataclasses import dataclass, field
from neo4j import GraphDatabase
from neo4j.exceptions import ServiceUnavailable
import logging
from config.settings import settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class CaseNode:
    """Represents a legal case/judgment node."""
    case_id: str
    title: str
    court_name: str
    bench_type: str = "unknown"
    judgment_date: Optional[str] = None
    citation: Optional[str] = None
    summary: Optional[str] = None
    case_type: str = "unknown"
    jurisdiction: str = "unknown"

    def to_dict(self) -> Dict[str, Any]:
        return {
            'case_id': self.case_id,
            'title': self.title,
            'court_name': self.court_name,
            'bench_type': self.bench_type,
            'judgment_date': self.judgment_date,
            'citation': self.citation,
            'summary': self.summary,
            'case_type': self.case_type,
            'jurisdiction': self.jurisdiction
        }

@dataclass
class JudgeNode:
    """Represents a judicial officer node."""
    judge_id: str
    name: str
    designation: str = "Justice"
    court: str = "unknown"
    experience_years: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            'judge_id': self.judge_id,
            'name': self.name,
            'designation': self.designation,
            'court': self.court,
            'experience_years': self.experience_years
        }

@dataclass
class ActNode:
    """Represents a legal statute/act node."""
    act_id: str
    name: str
    section: Optional[str] = None
    year: Optional[int] = None
    jurisdiction: str = "India"

    def to_dict(self) -> Dict[str, Any]:
        return {
            'act_id': self.act_id,
            'name': self.name,
            'section': self.section,
            'year': self.year,
            'jurisdiction': self.jurisdiction
        }

@dataclass
class PrecedentNode:
    """Represents a legal precedent/principle node."""
    precedent_id: str
    principle: str
    category: str = "general"
    strength_level: str = "medium"  # high, medium, low

    def to_dict(self) -> Dict[str, Any]:
        return {
            'precedent_id': self.precedent_id,
            'principle': self.principle,
            'category': self.category,
            'strength_level': self.strength_level
        }

@dataclass
class PartyNode:
    """Represents a party/litigant in a case."""
    party_id: str
    name: str
    type: str = "unknown"  # petitioner, respondent, appellant, etc.
    representation: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            'party_id': self.party_id,
            'name': self.name,
            'type': self.type,
            'representation': self.representation
        }

@dataclass
class CitationNode:
    """Represents an external citation/reference."""
    citation_id: str
    source: str
    reference_type: str = "case_law"
    relevance_score: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            'citation_id': self.citation_id,
            'source': self.source,
            'reference_type': self.reference_type,
            'relevance_score': self.relevance_score
        }

class LegalKnowledgeGraph:
    """Neo4j-based knowledge graph for legal relationships."""

    def __init__(self):
        try:
            self.driver = GraphDatabase.driver(
                settings.neo4j_uri,
                auth=(settings.neo4j_user, settings.neo4j_password)
            )
            # Test connection
            self.driver.verify_connectivity()
            logger.info("Connected to Neo4j database")
        except ServiceUnavailable as e:
            logger.error(f"Failed to connect to Neo4j: {e}")
            raise

    def close(self):
        """Close the database connection."""
        self.driver.close()

    def create_constraints(self):
        """Create database constraints and indexes."""
        with self.driver.session() as session:
            # Unique constraints
            constraints = [
                "CREATE CONSTRAINT case_id_unique IF NOT EXISTS FOR (c:Case) REQUIRE c.case_id IS UNIQUE",
                "CREATE CONSTRAINT judge_id_unique IF NOT EXISTS FOR (j:Judge) REQUIRE j.judge_id IS UNIQUE",
                "CREATE CONSTRAINT act_id_unique IF NOT EXISTS FOR (a:Act) REQUIRE a.act_id IS UNIQUE",
                "CREATE CONSTRAINT precedent_id_unique IF NOT EXISTS FOR (p:Precedent) REQUIRE p.precedent_id IS UNIQUE",
                "CREATE CONSTRAINT party_id_unique IF NOT EXISTS FOR (p:Party) REQUIRE p.party_id IS UNIQUE",
                "CREATE CONSTRAINT citation_id_unique IF NOT EXISTS FOR (c:Citation) REQUIRE c.citation_id IS UNIQUE",
            ]

            for constraint in constraints:
                try:
                    session.run(constraint)
                    logger.info(f"Created constraint: {constraint.split('FOR')[1].strip()}")
                except Exception as e:
                    logger.warning(f"Constraint creation failed: {e}")

            # Indexes for performance
            indexes = [
                "CREATE INDEX case_title_index IF NOT EXISTS FOR (c:Case) ON (c.title)",
                "CREATE INDEX case_court_index IF NOT EXISTS FOR (c:Case) ON (c.court_name)",
                "CREATE INDEX case_date_index IF NOT EXISTS FOR (c:Case) ON (c.judgment_date)",
                "CREATE INDEX judge_name_index IF NOT EXISTS FOR (j:Judge) ON (j.name)",
                "CREATE INDEX act_name_index IF NOT EXISTS FOR (a:Act) ON (a.name)",
            ]

            for index in indexes:
                try:
                    session.run(index)
                    logger.info(f"Created index: {index.split('ON')[1].strip()}")
                except Exception as e:
                    logger.warning(f"Index creation failed: {e}")

    def create_case(self, case: CaseNode) -> str:
        """Create a case node."""
        with self.driver.session() as session:
            result = session.run("""
                MERGE (c:Case {case_id: $case_id})
                SET c.title = $title,
                    c.court_name = $court_name,
                    c.bench_type = $bench_type,
                    c.judgment_date = $judgment_date,
                    c.citation = $citation,
                    c.summary = $summary,
                    c.case_type = $case_type,
                    c.jurisdiction = $jurisdiction
                RETURN c.case_id
            """, **case.to_dict())
            return result.single()[0]

    def create_judge(self, judge: JudgeNode) -> str:
        """Create a judge node."""
        with self.driver.session() as session:
            result = session.run("""
                MERGE (j:Judge {judge_id: $judge_id})
                SET j.name = $name,
                    j.designation = $designation,
                    j.court = $court,
                    j.experience_years = $experience_years
                RETURN j.judge_id
            """, **judge.to_dict())
            return result.single()[0]

    def create_act(self, act: ActNode) -> str:
        """Create an act node."""
        with self.driver.session() as session:
            result = session.run("""
                MERGE (a:Act {act_id: $act_id})
                SET a.name = $name,
                    a.section = $section,
                    a.year = $year,
                    a.jurisdiction = $jurisdiction
                RETURN a.act_id
            """, **act.to_dict())
            return result.single()[0]

    def create_precedent(self, precedent: PrecedentNode) -> str:
        """Create a precedent node."""
        with self.driver.session() as session:
            result = session.run("""
                MERGE (p:Precedent {precedent_id: $precedent_id})
                SET p.principle = $principle,
                    p.category = $category,
                    p.strength_level = $strength_level
                RETURN p.precedent_id
            """, **precedent.to_dict())
            return result.single()[0]

    def create_party(self, party: PartyNode) -> str:
        """Create a party node."""
        with self.driver.session() as session:
            result = session.run("""
                MERGE (p:Party {party_id: $party_id})
                SET p.name = $name,
                    p.type = $type,
                    p.representation = $representation
                RETURN p.party_id
            """, **party.to_dict())
            return result.single()[0]

    def create_relationships(self, case_id: str, entities: Dict[str, List[str]],
                           relationships: Dict[str, Any]):
        """Create relationships between nodes."""
        with self.driver.session() as session:
            # JUDGED_BY relationships
            for judge_name in entities.get('judge_names', []):
                judge_id = f"judge_{judge_name.replace(' ', '_').lower()}"
                session.run("""
                    MATCH (c:Case {case_id: $case_id})
                    MERGE (j:Judge {judge_id: $judge_id})
                    SET j.name = $judge_name
                    MERGE (c)-[:JUDGED_BY {role: 'judge'}]->(j)
                """, case_id=case_id, judge_id=judge_id, judge_name=judge_name)

            # APPLIES relationships
            for act_ref in entities.get('act_references', []):
                act_id = f"act_{act_ref.replace(' ', '_').replace(',', '').lower()}"
                session.run("""
                    MATCH (c:Case {case_id: $case_id})
                    MERGE (a:Act {act_id: $act_id})
                    SET a.name = $act_ref
                    MERGE (c)-[:APPLIES {act_name: $act_ref}]->(a)
                """, case_id=case_id, act_id=act_id, act_ref=act_ref)

            # Section-specific relationships
            for section in entities.get('section_references', []):
                act_name = relationships.get('act_context', {}).get(section, 'Unknown Act')
                act_id = f"act_{act_name.replace(' ', '_').replace(',', '').lower()}"
                session.run("""
                    MATCH (c:Case {case_id: $case_id})
                    MERGE (a:Act {act_id: $act_id})
                    SET a.name = $act_name
                    MERGE (c)-[:APPLIES {section: $section}]->(a)
                """, case_id=case_id, act_id=act_id, act_name=act_name, section=section)

    def find_related_cases(self, case_id: str, max_depth: int = 2) -> List[Dict[str, Any]]:
        """Find related cases through various relationships."""
        with self.driver.session() as session:
            result = session.run("""
                MATCH (c:Case {case_id: $case_id})
                CALL {
                    WITH c
                    MATCH path = (c)-[*1..2]-(related:Case)
                    WHERE related <> c
                    RETURN related, length(path) as depth
                    ORDER BY depth
                    LIMIT 10
                }
                RETURN DISTINCT related.case_id as case_id,
                               related.title as title,
                               related.court_name as court,
                               depth
                ORDER BY depth
            """, case_id=case_id)

            return [dict(record) for record in result]

    def find_precedents_by_topic(self, topic: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Find precedents related to a topic."""
        with self.driver.session() as session:
            result = session.run("""
                MATCH (p:Precedent)
                WHERE toLower(p.principle) CONTAINS toLower($topic)
                   OR toLower(p.category) CONTAINS toLower($topic)
                RETURN p.precedent_id as precedent_id,
                       p.principle as principle,
                       p.category as category,
                       p.strength_level as strength
                ORDER BY CASE p.strength_level
                           WHEN 'high' THEN 3
                           WHEN 'medium' THEN 2
                           WHEN 'low' THEN 1
                           ELSE 0
                         END DESC
                LIMIT $limit
            """, topic=topic, limit=limit)

            return [dict(record) for record in result]

    def get_case_citations(self, case_id: str) -> List[Dict[str, Any]]:
        """Get all citations and references for a case."""
        with self.driver.session() as session:
            result = session.run("""
                MATCH (c:Case {case_id: $case_id})
                OPTIONAL MATCH (c)-[:CITES]->(cited:Case)
                OPTIONAL MATCH (citing:Case)-[:CITES]->(c)
                OPTIONAL MATCH (c)-[:APPLIES]->(act:Act)
                OPTIONAL MATCH (c)-[:JUDGED_BY]->(judge:Judge)
                RETURN collect(DISTINCT cited.case_id) as cited_cases,
                       collect(DISTINCT citing.case_id) as citing_cases,
                       collect(DISTINCT act.name) as applied_acts,
                       collect(DISTINCT judge.name) as judges
            """, case_id=case_id)

            record = result.single()
            return {
                'cited_cases': record['cited_cases'] if record else [],
                'citing_cases': record['citing_cases'] if record else [],
                'applied_acts': record['applied_acts'] if record else [],
                'judges': record['judges'] if record else []
            }

    def search_cases_by_criteria(self, criteria: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Search cases by various criteria."""
        query_parts = []
        params = {}

        if 'court' in criteria:
            query_parts.append("c.court_name = $court")
            params['court'] = criteria['court']

        if 'judge' in criteria:
            query_parts.append("EXISTS { MATCH (c)-[:JUDGED_BY]->(j:Judge) WHERE j.name = $judge }")
            params['judge'] = criteria['judge']

        if 'act' in criteria:
            query_parts.append("EXISTS { MATCH (c)-[:APPLIES]->(a:Act) WHERE a.name = $act }")
            params['act'] = criteria['act']

        if 'year' in criteria:
            query_parts.append("c.judgment_date CONTAINS $year")
            params['year'] = str(criteria['year'])

        where_clause = " AND ".join(query_parts) if query_parts else "true"

        with self.driver.session() as session:
            result = session.run(f"""
                MATCH (c:Case)
                WHERE {where_clause}
                RETURN c.case_id as case_id,
                       c.title as title,
                       c.court_name as court,
                       c.judgment_date as date,
                       c.case_type as type
                ORDER BY c.judgment_date DESC
                LIMIT 50
            """, **params)

            return [dict(record) for record in result]

    def get_graph_statistics(self) -> Dict[str, int]:
        """Get statistics about the knowledge graph."""
        with self.driver.session() as session:
            stats = {}

            # Node counts
            node_queries = {
                'cases': "MATCH (c:Case) RETURN count(c) as count",
                'judges': "MATCH (j:Judge) RETURN count(j) as count",
                'acts': "MATCH (a:Act) RETURN count(a) as count",
                'precedents': "MATCH (p:Precedent) RETURN count(p) as count",
                'parties': "MATCH (p:Party) RETURN count(p) as count"
            }

            for key, query in node_queries.items():
                result = session.run(query)
                stats[key] = result.single()['count']

            # Relationship counts
            rel_queries = {
                'judged_by': "MATCH ()-[:JUDGED_BY]->() RETURN count(*) as count",
                'applies': "MATCH ()-[:APPLIES]->() RETURN count(*) as count",
                'cites': "MATCH ()-[:CITES]->() RETURN count(*) as count"
            }

            for key, query in rel_queries.items():
                result = session.run(query)
                stats[f'{key}_relationships'] = result.single()['count']

            return stats
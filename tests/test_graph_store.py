"""
Tests for the graph store components.
"""

import pytest
from unittest.mock import Mock, patch

from src.graph_store.neo4j_graph import CaseNode, JudgeNode, ActNode


class TestGraphNodes:
    """Test graph node data structures."""

    def test_case_node_creation(self):
        """Test creating a case node."""
        case = CaseNode(
            case_id="test_case_001",
            title="Test Case Title",
            court_name="High Court",
            judgment_date="2023-01-01"
        )

        assert case.case_id == "test_case_001"
        assert case.title == "Test Case Title"
        assert case.court_name == "High Court"
        assert case.judgment_date == "2023-01-01"

        # Test to_dict method
        data = case.to_dict()
        assert data['case_id'] == "test_case_001"
        assert data['title'] == "Test Case Title"

    def test_judge_node_creation(self):
        """Test creating a judge node."""
        judge = JudgeNode(
            judge_id="judge_test",
            name="Justice Test",
            court="High Court"
        )

        assert judge.judge_id == "judge_test"
        assert judge.name == "Justice Test"
        assert judge.court == "High Court"

        # Test to_dict method
        data = judge.to_dict()
        assert data['judge_id'] == "judge_test"
        assert data['name'] == "Justice Test"

    def test_act_node_creation(self):
        """Test creating an act node."""
        act = ActNode(
            act_id="act_test",
            name="Test Act",
            section="Section 123"
        )

        assert act.act_id == "act_test"
        assert act.name == "Test Act"
        assert act.section == "Section 123"

        # Test to_dict method
        data = act.to_dict()
        assert data['act_id'] == "act_test"
        assert data['name'] == "Test Act"


if __name__ == "__main__":
    pytest.main([__file__])
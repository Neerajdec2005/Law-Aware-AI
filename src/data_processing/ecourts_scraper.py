"""
eCourtsIndia API Client

Official REST API client for eCourtsIndia legal database.
Provides access to case search, details, and AI-powered analysis.
"""

import time
import logging
from typing import List, Dict, Optional, Any
import requests
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ECourtsAPIClient:
    """Official eCourtsIndia API client for legal research."""

    def __init__(self, api_key: str = None, download_dir: str = "data/judgments"):
        from config.settings import settings
        
        self.base_url = "https://webapi.ecourtsindia.com"
        self.api_key = api_key or settings.ecourts_api_key or "eci_live_your_token_here"
        self.download_dir = Path(download_dir)
        self.download_dir.mkdir(parents=True, exist_ok=True)

        # Setup session with auth
        self.session = requests.Session()
        self.session.headers.update({
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json'
        })

        # Rate limiting
        self.last_request_time = 0
        self.min_request_interval = 0.1  # 100ms between requests

    def _make_request(self, method: str, endpoint: str, **kwargs) -> Optional[Dict]:
        """Make authenticated API request with rate limiting."""
        # Rate limiting
        elapsed = time.time() - self.last_request_time
        if elapsed < self.min_request_interval:
            time.sleep(self.min_request_interval - elapsed)

        url = f"{self.base_url}{endpoint}"
        self.last_request_time = time.time()

        try:
            response = self.session.request(method, url, **kwargs)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed: {e}")
            return None

    def search_cases(self, query: str = None, advocates: str = None, court_codes: List[str] = None,
                    filing_date_from: str = None, page_size: int = 20) -> Optional[Dict]:
        """Search cases using the API."""
        params = {
            'pageSize': page_size
        }

        if query:
            params['query'] = query
        if advocates:
            params['advocates'] = advocates
        if court_codes:
            params['courtCodes'] = ','.join(court_codes)
        if filing_date_from:
            params['filingDateFrom'] = filing_date_from

        return self._make_request('GET', '/api/partner/search', params=params)

    def get_case_details(self, cnr: str) -> Optional[Dict]:
        """Get detailed case information by CNR."""
        return self._make_request('GET', f'/api/partner/case/{cnr}')

    def get_order_ai_analysis(self, cnr: str, filename: str) -> Optional[Dict]:
        """Get AI analysis for a court order."""
        return self._make_request('GET', f'/api/partner/case/{cnr}/order-ai/{filename}')

    def get_court_structure(self) -> Optional[Dict]:
        """Get court structure (states, districts, etc.)."""
        # This endpoint doesn't require auth
        try:
            response = requests.get(f"{self.base_url}/api/CauseList/court-structure/states")
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"Court structure request failed: {e}")
            return None

    def search_and_scrape(self, query: str, entities: Dict[str, List[str]]) -> List[Dict]:
        """Search for judgments based on query and entities, then scrape relevant results."""
        logger.info(f"Searching for: {query}")

        # Build search parameters from entities
        search_params = self._build_search_params(query, entities)

        # Search for cases
        search_results = self.search_cases(**search_params)
        if not search_results or 'data' not in search_results:
            logger.warning("No search results found")
            return []

        cases = search_results['data'].get('results', [])
        logger.info(f"Found {len(cases)} cases")

        processed_data = []

        # Get detailed information for top results
        for case in cases[:5]:  # Limit to top 5 for efficiency
            cnr = case.get('cnr')
            if not cnr:
                continue

            # Get case details
            case_details = self.get_case_details(cnr)
            if not case_details or 'data' not in case_details:
                continue

            case_data = case_details['data']

            # Extract order information and get AI analysis
            orders = case_data.get('files', [])
            order_content = ""

            for order in orders:
                filename = order.get('pdfFile', '').replace(f"{cnr}-", "")
                if filename:
                    # Get AI analysis for the order
                    ai_analysis = self.get_order_ai_analysis(cnr, filename)
                    if ai_analysis and 'data' in ai_analysis:
                        ai_data = ai_analysis['data']
                        extracted_text = ai_data.get('extractedText', '')
                        ai_summary = ai_data.get('aiAnalysis', {})

                        if extracted_text:
                            order_content += f"\n--- Order: {filename} ---\n{extracted_text}"

                        # Add AI insights
                        if ai_summary:
                            executive_summary = ai_summary.get('intelligent_insights_analytics', {}).get('order_significance_and_impact_assessment', {}).get('ai_generated_executive_summary', '')
                            if executive_summary:
                                order_content += f"\nAI Summary: {executive_summary}"

            processed_item = {
                'title': f"{case.get('caseType', '')} {case.get('caseNumber', '')}",
                'content': order_content or self._extract_content_from_case(case_data),
                'url': f"https://ecourtsindia.com/case/{cnr}",
                'source': 'eCourtsIndia API',
                'relevance_score': self._calculate_relevance_score(case, query, entities),
                'timestamp': case.get('filingDate', ''),
                'metadata': {
                    'cnr': cnr,
                    'case_type': case.get('caseType', ''),
                    'court': case.get('courtCode', ''),
                    'status': case.get('caseStatus', ''),
                    'judges': case.get('judges', []),
                    'petitioners': case.get('petitioners', []),
                    'respondents': case.get('respondents', []),
                    'acts_sections': case.get('actsAndSections', [])
                }
            }

            processed_data.append(processed_item)

        return processed_data

    def _build_search_params(self, query: str, entities: Dict[str, List[str]]) -> Dict[str, Any]:
        """Build search parameters from query and extracted entities."""
        params = {}

        # Use the query as the main search term
        params['query'] = query

        # Add advocate names if found in entities
        if entities.get('advocate_names'):
            params['advocates'] = ' '.join(entities['advocate_names'])

        # Add court codes if found
        court_codes = []
        if entities.get('court_names'):
            # Map court names to codes (simplified mapping)
            court_mapping = {
                'supreme court': 'SC',
                'delhi high court': 'DLHC01',
                'bombay high court': 'HCBM01',
                'madras high court': 'HCMA01',
                'calcutta high court': 'HCCA01'
            }
            for court_name in entities['court_names']:
                court_code = court_mapping.get(court_name.lower())
                if court_code:
                    court_codes.append(court_code)

        if court_codes:
            params['court_codes'] = court_codes

        # Set reasonable defaults
        params['page_size'] = 10

        return params

    def _extract_content_from_case(self, case_data: Dict) -> str:
        """Extract text content from case data."""
        content_parts = []

        # Add case summary
        case_ai = case_data.get('caseAiAnalysis', {})
        if case_ai.get('caseSummary'):
            content_parts.append(f"Case Summary: {case_ai['caseSummary']}")

        # Add key issues
        if case_ai.get('keyIssues'):
            content_parts.append(f"Key Issues: {', '.join(case_ai['keyIssues'])}")

        # Add acts and sections
        acts_sections = case_data.get('actsAndSections', [])
        if acts_sections:
            content_parts.append(f"Acts and Sections: {', '.join(acts_sections)}")

        # Add judges
        judges = case_data.get('judges', [])
        if judges:
            content_parts.append(f"Judges: {', '.join(judges)}")

        return '\n'.join(content_parts) if content_parts else "Case details available via API"

    def _calculate_relevance_score(self, case: Dict, query: str, entities: Dict[str, List[str]]) -> float:
        """Calculate relevance score for a case."""
        score = 0.5  # Base score

        # Boost score based on entity matches
        query_lower = query.lower()

        # Check court match
        court_code = case.get('courtCode', '').lower()
        if entities.get('court_names'):
            for court_name in entities['court_names']:
                if court_name.lower() in court_code or court_code in court_name.lower():
                    score += 0.3
                    break

        # Check act/section match
        acts_sections = case.get('actsAndSections', [])
        if entities.get('act_names'):
            for act_name in entities['act_names']:
                for act_section in acts_sections:
                    if act_name.lower() in act_section.lower():
                        score += 0.2
                        break

        # Check advocate match
        petitioner_advocates = case.get('petitionerAdvocates', [])
        respondent_advocates = case.get('respondentAdvocates', [])
        all_advocates = petitioner_advocates + respondent_advocates

        if entities.get('advocate_names'):
            for advocate_name in entities['advocate_names']:
                for case_advocate in all_advocates:
                    if advocate_name.lower() in case_advocate.lower():
                        score += 0.2
                        break

        # Check keyword relevance
        case_text = f"{case.get('caseType', '')} {case.get('caseNumber', '')} {' '.join(acts_sections)}".lower()
        query_words = query_lower.split()
        matches = sum(1 for word in query_words if word in case_text)
        score += min(matches * 0.1, 0.3)  # Max 0.3 for keyword matches

        return min(score, 1.0)

    def extract_keywords_from_sentence(self, sentence: str) -> str:
        """Extract relevant keywords from a sentence for case search."""
        # Simple keyword extraction - take meaningful words
        words = sentence.lower().split()
        # Remove common stop words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'shall'}
        keywords = [word for word in words if word not in stop_words and len(word) > 2]
        return ' '.join(keywords[:5])  # Take first 5 meaningful keywords

if __name__ == "__main__":
    # Example usage with API
    client = ECourtsAPIClient(api_key="your_api_key_here")

    # Search for cases
    results = client.search_cases(query="contract law", court_codes=["DLHC01"])
    if results:
        print(f"Found {len(results['data']['results'])} cases")

        # Get details for first case
        first_case = results['data']['results'][0]
        cnr = first_case['cnr']
        details = client.get_case_details(cnr)
        if details:
            print(f"Case details: {details['data']['caseNumber']}")
    else:
        print("No results found")
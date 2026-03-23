#!/usr/bin/env python3
"""
Test script for eCourtsIndia API integration
Tests case search and case details endpoints
"""

from src.data_processing.ecourts_scraper import ECourtsAPIClient
from config.settings import settings

def test_api_endpoints():
    """Test the eCourtsIndia API endpoints"""
    print("🔑 eCourtsIndia API Test")
    print("=" * 50)

    # Check API key configuration
    print(f"API Key Configured: {bool(settings.ecourts_api_key)}")
    if settings.ecourts_api_key:
        print(f"API Key: {settings.ecourts_api_key[:15]}...")
    else:
        print("❌ No API key configured in .env file")
        print("   Please add: ECOURTS_API_KEY=eci_live_your_actual_key")
        return

    # Initialize API client
    print("\n🔧 Initializing API client...")
    client = ECourtsAPIClient()
    print("✅ API client initialized")

    # Test sentence with keywords
    test_sentence = "breach of contract under Indian Contract Act section 73"
    print(f"\n📝 Test Sentence: \"{test_sentence}\"")

    # Extract keywords
    keywords = client.extract_keywords_from_sentence(test_sentence)
    print(f"🔍 Extracted Keywords: \"{keywords}\"")

    # Step 1: Search for cases using the search endpoint
    print("\n🔍 Step 1: Searching cases...")
    try:
        search_results = client.search_cases(
            query=keywords,
            page_size=5
        )

        if search_results and 'data' in search_results:
            cases = search_results['data'].get('results', [])
            total_hits = search_results['data'].get('totalHits', 0)

            print(f"✅ Search successful! Found {len(cases)} cases (total: {total_hits})")

            if cases:
                print("\n📋 Case Search Results:")
                print("-" * 60)

                for i, case in enumerate(cases, 1):
                    cnr = case.get('cnr', 'N/A')
                    case_type = case.get('caseType', 'Unknown')
                    case_number = case.get('caseNumber', '')
                    court_code = case.get('courtCode', 'Unknown')
                    case_status = case.get('caseStatus', 'Unknown')
                    filing_date = case.get('filingDate', 'Unknown')

                    petitioners = case.get('petitioners', [])
                    respondents = case.get('respondents', [])

                    print(f"{i}. {case_type} {case_number}")
                    print(f"   Court: {court_code} | Status: {case_status}")
                    print(f"   Filed: {filing_date} | CNR: {cnr}")

                    if petitioners:
                        print(f"   Petitioner(s): {', '.join(petitioners[:2])}")
                    if respondents:
                        print(f"   Respondent(s): {', '.join(respondents[:2])}")

                    acts_sections = case.get('actsAndSections', [])
                    if acts_sections:
                        print(f"   Acts: {', '.join(acts_sections[:2])}")

                    print()

                    # Step 2: Get detailed case information for the first case
                    if i == 1 and cnr != 'N/A':
                        print("📄 Step 2: Getting detailed case information...")
                        print("-" * 60)

                        case_details = client.get_case_details(cnr)
                        if case_details and 'data' in case_details:
                            case_data = case_details['data']
                            court_case_data = case_data.get('courtCaseData', {})

                            print(f"✅ Detailed case info retrieved for: {cnr}")
                            print(f"   Case Number: {court_case_data.get('caseNumber', 'N/A')}")
                            print(f"   Court Name: {court_case_data.get('courtName', 'N/A')}")
                            print(f"   State: {court_case_data.get('state', 'N/A')}")
                            print(f"   Filing Date: {court_case_data.get('filingDate', 'N/A')}")
                            print(f"   Status: {court_case_data.get('caseStatus', 'N/A')}")

                            judges = court_case_data.get('judges', [])
                            if judges:
                                print(f"   Judge(s): {', '.join(judges)}")

                            petitioners_full = court_case_data.get('petitioners', [])
                            respondents_full = court_case_data.get('respondents', [])

                            if petitioners_full:
                                print(f"   Petitioner(s): {', '.join(petitioners_full[:3])}")
                            if respondents_full:
                                print(f"   Respondent(s): {', '.join(respondents_full[:3])}")

                            acts_sections_full = court_case_data.get('actsAndSections', [])
                            if acts_sections_full:
                                print(f"   Acts & Sections: {acts_sections_full}")

                            # Show case AI analysis if available
                            case_ai = case_data.get('caseAiAnalysis', {})
                            if case_ai:
                                print(f"   AI Case Type: {case_ai.get('caseType', 'N/A')}")
                                print(f"   Complexity: {case_ai.get('complexity', 'N/A')}")
                                key_issues = case_ai.get('keyIssues', [])
                                if key_issues:
                                    print(f"   Key Issues: {', '.join(key_issues)}")

                            # Show files/orders information
                            files = case_data.get('files', {}).get('files', [])
                            if files:
                                print(f"   Orders Available: {len(files)}")
                                for j, file_info in enumerate(files[:2], 1):
                                    print(f"     Order {j}: {file_info.get('pdfFile', 'N/A')}")
                                    ai_analysis = file_info.get('aiAnalysis', {})
                                    if ai_analysis:
                                        summary = ai_analysis.get('intelligent_insights_analytics', {}).get('order_significance_and_impact_assessment', {}).get('ai_generated_executive_summary', '')
                                        if summary:
                                            print(f"       AI Summary: {summary[:100]}...")

                            print(f"   Has Orders: {court_case_data.get('hasOrders', False)}")
                            print(f"   Has Judgments: {court_case_data.get('hasJudgments', False)}")
                            print(f"   Order Count: {court_case_data.get('orderCount', 0)}")

                        else:
                            print(f"❌ Failed to get case details for {cnr}")
                            if case_details and 'error' in case_details:
                                print(f"   Error: {case_details['error'].get('message', 'Unknown error')}")
            else:
                print("ℹ️  No cases found for this search query")

        else:
            print("❌ Search failed")
            if search_results:
                error_info = search_results.get('error', {})
                if error_info:
                    print(f"   Error: {error_info.get('message', 'Unknown error')}")
                else:
                    print(f"   Response: {search_results}")

    except Exception as e:
        print(f"❌ API Error: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_api_endpoints()
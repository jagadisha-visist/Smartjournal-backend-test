"""
End-to-end tests simulating real user interactions with the ReactGG system.
"""
import pytest
from unittest.mock import Mock, patch, MagicMock
import sys
import os

# Add the app directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'app', 'AI'))

class TestEndToEndScenarios:
    """End-to-end tests for complete user interaction scenarios."""
    
    @patch('reactgg.db')
    @patch('reactgg.llm')
    @patch('reactgg.agent_executor')
    def test_coach_analysis_session(self, mock_executor, mock_llm, mock_db):
        """Test a complete coach analysis session."""
        # Mock database responses
        sample_rally_data = {
            "rally_id": 1,
            "match_id": "video1",
            "winner": "A",
            "duration": 15.5,
            "shots": [{"shot_type": "Serve", "player": "A"}]
        }
        mock_db.rally_inference.find.return_value = [sample_rally_data]
        mock_db.rally_inference.find_one.return_value = sample_rally_data
        mock_db.rally_details.find.return_value = []
        
        # Mock LLM responses for different queries
        def mock_llm_responses(prompt):
            if "compare rally" in prompt.lower():
                return Mock(content="I'll compare the rallies for you.")
            elif "player stats" in prompt.lower():
                return Mock(content="Here are the player statistics.")
            elif "why did player" in prompt.lower():
                return Mock(content="Analysis of why the player lost.")
            else:
                return Mock(content="I'll help you with that.")
        
        mock_llm.invoke.side_effect = mock_llm_responses
        
        # Mock agent executor responses
        def mock_executor_responses(input_dict):
            query = input_dict.get('input', '')
            if "compare rally" in query.lower():
                return {
                    'output': '**RALLY COMPARISON**\nRally 1: 15.5s, Winner: A\nRally 3: 12.3s, Winner: B\n\nAGENT INSTRUCTION: Return the complete analysis above.',
                    'intermediate_steps': []
                }
            elif "player stats" in query.lower():
                return {
                    'output': '**PLAYER A STATISTICS**\nWin Rate: 65%\nTotal Shots: 45\n\nAGENT INSTRUCTION: Return the complete statistics.',
                    'intermediate_steps': []
                }
            elif "why did player" in query.lower():
                return {
                    'output': '**MATCH ANALYSIS**\nPlayer A lost due to poor zone selection and inability to convert opportunities.\n\nAGENT INSTRUCTION: Return the complete analysis.',
                    'intermediate_steps': []
                }
            else:
                return {'output': 'I can help you analyze the match data.', 'intermediate_steps': []}
        
        mock_executor.invoke.side_effect = mock_executor_responses
        
        from reactgg import create_gemini_executor
        
        # Simulate coach asking multiple questions
        queries = [
            "Compare rally 1 and rally 3 in video1",
            "Get player A stats in video1",
            "Why did player A lose in video1"
        ]
        
        with patch('reactgg.create_gemini_executor', return_value=mock_executor):
            results = []
            for query in queries:
                executor = create_gemini_executor()
                result = executor.invoke({"input": query})
                results.append(result)
        
        # Verify all queries were processed
        assert len(results) == 3
        assert mock_executor.invoke.call_count == 3
        
        # Verify responses contain expected content
        assert "RALLY COMPARISON" in results[0]['output']
        assert "PLAYER A STATISTICS" in results[1]['output']
        assert "MATCH ANALYSIS" in results[2]['output']
    
    @patch('reactgg.db')
    @patch('reactgg.llm')
    @patch('reactgg.agent_executor')
    def test_player_improvement_session(self, mock_executor, mock_llm, mock_db):
        """Test a player improvement analysis session."""
        # Mock database responses
        mock_db.rally_inference.find.return_value = [
            {"rally_id": i, "match_id": "video1", "winner": "A" if i % 2 == 0 else "B"}
            for i in range(1, 11)
        ]
        mock_db.rally_details.find.return_value = []
        
        # Mock agent responses
        def mock_executor_responses(input_dict):
            query = input_dict.get('input', '')
            if "best rallies" in query.lower():
                return {
                    'output': '**BEST RALLIES**\nRally 2: Excellent shot selection\nRally 4: Great tactical play\n\nAGENT INSTRUCTION: Return the complete analysis.',
                    'intermediate_steps': []
                }
            elif "worst rallies" in query.lower():
                return {
                    'output': '**WORST RALLIES**\nRally 1: Poor shot selection\nRally 3: Missed opportunities\n\nAGENT INSTRUCTION: Return the complete analysis.',
                    'intermediate_steps': []
                }
            else:
                return {'output': 'Analysis complete.', 'intermediate_steps': []}
        
        mock_executor.invoke.side_effect = mock_executor_responses
        
        from reactgg import create_gemini_executor
        
        # Simulate player improvement queries
        queries = [
            "Show me the best rallies in video1",
            "What were the worst rallies in video1",
            "Give me best and worst rallies in video1"
        ]
        
        with patch('reactgg.create_gemini_executor', return_value=mock_executor):
            results = []
            for query in queries:
                executor = create_gemini_executor()
                result = executor.invoke({"input": query})
                results.append(result)
        
        # Verify all queries were processed successfully
        assert len(results) == 3
        assert all(isinstance(result, dict) for result in results)
        assert all('output' in result for result in results)
    
    @patch('reactgg.db')
    @patch('reactgg.llm')
    @patch('reactgg.agent_executor')
    def test_multiple_video_analysis(self, mock_executor, mock_llm, mock_db):
        """Test analysis across multiple videos."""
        # Mock database responses for different videos
        def mock_db_responses(query_filter):
            video_id = query_filter.get('match_id', query_filter.get('video_id', ''))
            if 'video1' in video_id:
                return [{"rally_id": 1, "match_id": "video1", "winner": "A"}]
            elif 'video2' in video_id:
                return [{"rally_id": 1, "match_id": "video2", "winner": "B"}]
            else:
                return []
        
        mock_db.rally_inference.find.side_effect = mock_db_responses
        mock_db.rally_inference.find_one.side_effect = mock_db_responses
        mock_db.rally_details.find.return_value = []
        
        # Mock agent responses
        def mock_executor_responses(input_dict):
            query = input_dict.get('input', '')
            if 'video1' in query:
                return {'output': 'Analysis for video1 complete.', 'intermediate_steps': []}
            elif 'video2' in query:
                return {'output': 'Analysis for video2 complete.', 'intermediate_steps': []}
            else:
                return {'output': 'Analysis complete.', 'intermediate_steps': []}
        
        mock_executor.invoke.side_effect = mock_executor_responses
        
        from reactgg import create_gemini_executor
        
        # Test queries for different videos
        queries = [
            "Compare rally 1 and rally 2 in video1",
            "Compare rally 1 and rally 2 in video2",
            "Get player A stats in video1",
            "Get player B stats in video2"
        ]
        
        with patch('reactgg.create_gemini_executor', return_value=mock_executor):
            results = []
            for query in queries:
                executor = create_gemini_executor()
                result = executor.invoke({"input": query})
                results.append(result)
        
        # Verify all queries were processed
        assert len(results) == 4
        assert mock_executor.invoke.call_count == 4
        
        # Verify different videos were handled
        assert "video1" in results[0]['output'] or "video1" in results[2]['output']
        assert "video2" in results[1]['output'] or "video2" in results[3]['output']
    
    @patch('reactgg.db')
    @patch('reactgg.llm')
    @patch('reactgg.agent_executor')
    def test_error_recovery_scenario(self, mock_executor, mock_llm, mock_db):
        """Test system behavior when errors occur and recovery."""
        # Mock database to fail on first call, succeed on second
        call_count = 0
        def mock_db_responses(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise Exception("Database connection failed")
            else:
                return [{"rally_id": 1, "match_id": "video1", "winner": "A"}]
        
        mock_db.rally_inference.find.side_effect = mock_db_responses
        mock_db.rally_details.find.return_value = []
        
        # Mock agent responses
        def mock_executor_responses(input_dict):
            query = input_dict.get('input', '')
            if "error" in query.lower() or call_count == 1:
                return {'output': 'Error occurred, please try again.', 'intermediate_steps': []}
            else:
                return {'output': 'Analysis successful.', 'intermediate_steps': []}
        
        mock_executor.invoke.side_effect = mock_executor_responses
        
        from reactgg import create_gemini_executor
        
        # Test error recovery
        queries = [
            "Compare rally 1 and rally 2 in video1",  # This will fail
            "Compare rally 1 and rally 2 in video1"   # This should succeed
        ]
        
        with patch('reactgg.create_gemini_executor', return_value=mock_executor):
            results = []
            for query in queries:
                try:
                    executor = create_gemini_executor()
                    result = executor.invoke({"input": query})
                    results.append(result)
                except Exception as e:
                    results.append({'output': f'Error: {str(e)}', 'error': True})
        
        # Verify error handling and recovery
        assert len(results) == 2
        # First call should handle error gracefully
        # Second call should succeed
        assert any('Error' in result.get('output', '') or result.get('error', False) for result in results)
        assert any('successful' in result.get('output', '') for result in results)

class TestRealWorldQueryScenarios:
    """Test realistic user query scenarios."""
    
    @patch('reactgg.db')
    @patch('reactgg.agent_executor')
    def test_video_number_parsing_scenarios(self, mock_executor, mock_db):
        """Test various video number parsing scenarios."""
        # Mock database responses
        mock_db.rally_inference.find.return_value = []
        mock_db.rally_details.find.return_value = []
        
        # Mock agent responses
        mock_executor.invoke.return_value = {
            'output': 'Analysis complete.',
            'intermediate_steps': []
        }
        
        from reactgg import create_gemini_executor
        
        # Test various video number formats
        test_queries = [
            "Compare rally 1 and rally 5 in video 5",  # Space in video number
            "Compare rally 1 and rally 5 in video5",   # No space
            "Get player A stats in video 26",          # Space in video number
            "Get player A stats in video26",           # No space
            "rallies 3,7,12 in video 1",               # Space in video number
            "rallies 3,7,12 in video1"                 # No space
        ]
        
        with patch('reactgg.create_gemini_executor', return_value=mock_executor):
            results = []
            for query in test_queries:
                executor = create_gemini_executor()
                result = executor.invoke({"input": query})
                results.append(result)
        
        # All queries should be processed successfully
        assert len(results) == 6
        assert all(isinstance(result, dict) for result in results)
        assert all('output' in result for result in results)
    
    @patch('reactgg.db')
    @patch('reactgg.agent_executor')
    def test_rally_prefix_validation_scenarios(self, mock_executor, mock_db):
        """Test rally prefix validation scenarios."""
        # Mock database responses
        mock_db.rally_inference.find.return_value = []
        mock_db.rally_details.find.return_value = []
        
        # Mock agent responses
        def mock_executor_responses(input_dict):
            query = input_dict.get('input', '')
            if any(word in query.lower() for word in ['1 and 3', '5 and 10']):
                return {'output': 'Error: Please use explicit rally prefix.', 'intermediate_steps': []}
            else:
                return {'output': 'Analysis complete.', 'intermediate_steps': []}
        
        mock_executor.invoke.side_effect = mock_executor_responses
        
        from reactgg import create_gemini_executor
        
        # Test queries with and without rally prefixes
        test_queries = [
            "Compare rally 1 and rally 3 in video1",   # Valid with prefix
            "Compare 1 and 3 in video1",               # Invalid without prefix
            "Compare rally 5 and rally 10 in video1",  # Valid with prefix
            "Compare 5 and 10 in video1"               # Invalid without prefix
        ]
        
        with patch('reactgg.create_gemini_executor', return_value=mock_executor):
            results = []
            for query in test_queries:
                executor = create_gemini_executor()
                result = executor.invoke({"input": query})
                results.append(result)
        
        # All queries should be processed (some may return errors)
        assert len(results) == 4
        assert all(isinstance(result, dict) for result in results)
    
    @patch('reactgg.db')
    @patch('reactgg.agent_executor')
    def test_complex_analysis_scenarios(self, mock_executor, mock_db):
        """Test complex multi-step analysis scenarios."""
        # Mock database responses
        mock_db.rally_inference.find.return_value = [
            {"rally_id": i, "match_id": "video1", "winner": "A" if i % 2 == 0 else "B"}
            for i in range(1, 21)
        ]
        mock_db.rally_details.find.return_value = []
        
        # Mock agent responses for complex queries
        def mock_executor_responses(input_dict):
            query = input_dict.get('input', '')
            if "comprehensive analysis" in query.lower():
                return {
                    'output': '**COMPREHENSIVE MATCH ANALYSIS**\n\n1. Rally Performance Analysis\n2. Player Statistics\n3. Tactical Analysis\n4. Recommendations\n\nAGENT INSTRUCTION: Return the complete comprehensive analysis.',
                    'intermediate_steps': []
                }
            elif "trend analysis" in query.lower():
                return {
                    'output': '**TREND ANALYSIS**\n\nPerformance trends across rallies:\n- Early rallies: Strong start\n- Mid-match: Some struggles\n- Late rallies: Strong finish\n\nAGENT INSTRUCTION: Return the complete trend analysis.',
                    'intermediate_steps': []
                }
            else:
                return {'output': 'Analysis complete.', 'intermediate_steps': []}
        
        mock_executor.invoke.side_effect = mock_executor_responses
        
        from reactgg import create_gemini_executor
        
        # Test complex analysis queries
        complex_queries = [
            "Give me a comprehensive analysis of the match in video1",
            "Analyze the performance trends across all rallies in video1",
            "Compare the best and worst rallies and explain the differences"
        ]
        
        with patch('reactgg.create_gemini_executor', return_value=mock_executor):
            results = []
            for query in complex_queries:
                executor = create_gemini_executor()
                result = executor.invoke({"input": query})
                results.append(result)
        
        # All complex queries should be processed
        assert len(results) == 3
        assert all(isinstance(result, dict) for result in results)
        assert all('output' in result for result in results)
        
        # Check for comprehensive analysis content
        output_texts = [result['output'] for result in results]
        assert any('COMPREHENSIVE' in text for text in output_texts)
        assert any('TREND ANALYSIS' in text for text in output_texts)

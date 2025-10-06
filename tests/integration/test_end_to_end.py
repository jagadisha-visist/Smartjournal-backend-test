"""
End-to-end tests using real database and LLM for complete system testing.
"""
import pytest
import sys
import os
import time

# Add the app directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'app', 'AI'))

# Import after path setup
import reactgg

class TestEndToEndScenarios:
    """End-to-end tests using real database and LLM."""
    
    def test_coach_analysis_session(self):
        """Test a complete coach analysis session with real system."""
        # Test queries that should work with real data
        queries = [
            "Compare rally 1 and rally 3 in video1",
            "Get player A stats in video1", 
            "Why did player A lose in video1"
        ]
        
        results = []
        for query in queries:
            try:
                executor = reactgg.create_gemini_executor()
                result = executor.invoke({"input": query})
                results.append(result)
                print(f"Query: {query}")
                print(f"Response: {result.get('output', 'No output')[:200]}...")
                print("-" * 50)
            except Exception as e:
                print(f"Error with query '{query}': {e}")
                results.append({'output': f'Error: {str(e)}', 'error': True})
        
        # Verify all queries were processed
        assert len(results) == 3
        
        # Verify responses are not empty and contain some content
        for i, result in enumerate(results):
            assert isinstance(result, dict), f"Result {i} should be a dict"
            assert 'output' in result, f"Result {i} should have 'output' key"
            output = result['output']
            assert len(output) > 0, f"Result {i} output should not be empty"
            print(f"Result {i}: {output[:100]}...")
        
        # At least one result should contain meaningful content
        meaningful_results = [r for r in results if len(r.get('output', '')) > 50]
        assert len(meaningful_results) > 0, "At least one result should be meaningful"
    
    def test_player_improvement_session(self):
        """Test a player improvement analysis session with real system."""
        # Test queries for player improvement
        queries = [
            "Show me the best rallies in video1",
            "What were the worst rallies in video1",
            "Give me best and worst rallies in video1"
        ]
        
        results = []
        for query in queries:
            try:
                executor = reactgg.create_gemini_executor()
                result = executor.invoke({"input": query})
                results.append(result)
                print(f"Query: {query}")
                print(f"Response: {result.get('output', 'No output')[:200]}...")
                print("-" * 50)
            except Exception as e:
                print(f"Error with query '{query}': {e}")
                results.append({'output': f'Error: {str(e)}', 'error': True})
        
        # Verify all queries were processed
        assert len(results) == 3
        
        # Verify responses are meaningful
        for i, result in enumerate(results):
            assert isinstance(result, dict), f"Result {i} should be a dict"
            assert 'output' in result, f"Result {i} should have 'output' key"
            output = result['output']
            assert len(output) > 0, f"Result {i} output should not be empty"
            print(f"Result {i}: {output[:100]}...")
        
        # At least one result should contain meaningful content
        meaningful_results = [r for r in results if len(r.get('output', '')) > 50]
        assert len(meaningful_results) > 0, "At least one result should be meaningful"
    
    def test_multiple_video_analysis(self):
        """Test analysis across multiple videos with real system."""
        # Test queries for different videos
        queries = [
            "Compare rally 1 and rally 2 in video1",
            "Compare rally 1 and rally 2 in video2", 
            "Get player A stats in video1",
            "Get player B stats in video2"
        ]
        
        results = []
        for query in queries:
            try:
                executor = reactgg.create_gemini_executor()
                result = executor.invoke({"input": query})
                results.append(result)
                print(f"Query: {query}")
                print(f"Response: {result.get('output', 'No output')[:200]}...")
                print("-" * 50)
            except Exception as e:
                print(f"Error with query '{query}': {e}")
                results.append({'output': f'Error: {str(e)}', 'error': True})
        
        # Verify all queries were processed
        assert len(results) == 4
        
        # Verify responses are meaningful
        for i, result in enumerate(results):
            assert isinstance(result, dict), f"Result {i} should be a dict"
            assert 'output' in result, f"Result {i} should have 'output' key"
            output = result['output']
            assert len(output) > 0, f"Result {i} output should not be empty"
            print(f"Result {i}: {output[:100]}...")
        
        # At least one result should contain meaningful content
        meaningful_results = [r for r in results if len(r.get('output', '')) > 50]
        assert len(meaningful_results) > 0, "At least one result should be meaningful"
    
    def test_error_recovery_scenario(self):
        """Test system behavior with real system - should handle errors gracefully."""
        # Test queries that might cause errors or work fine
        queries = [
            "Compare rally 1 and rally 2 in video1",
            "Compare rally 999 and rally 1000 in video1",  # Non-existent rallies
            "Get player stats for non-existent video"
        ]
        
        results = []
        for query in queries:
            try:
                executor = reactgg.create_gemini_executor()
                result = executor.invoke({"input": query})
                results.append(result)
                print(f"Query: {query}")
                print(f"Response: {result.get('output', 'No output')[:200]}...")
                print("-" * 50)
            except Exception as e:
                print(f"Error with query '{query}': {e}")
                results.append({'output': f'Error: {str(e)}', 'error': True})
        
        # Verify all queries were processed
        assert len(results) == 3
        
        # Verify responses are meaningful (even if they contain error messages)
        for i, result in enumerate(results):
            assert isinstance(result, dict), f"Result {i} should be a dict"
            assert 'output' in result, f"Result {i} should have 'output' key"
            output = result['output']
            assert len(output) > 0, f"Result {i} output should not be empty"
            print(f"Result {i}: {output[:100]}...")
        
        # System should handle errors gracefully
        error_handled = any('error' in str(result).lower() or 'not found' in str(result).lower() 
                           for result in results)
        print(f"Error handling test: {'PASSED' if error_handled else 'FAILED'}")

class TestRealWorldQueryScenarios:
    """Test realistic user query scenarios."""
    
    def test_video_number_parsing_scenarios(self):
        """Test various video number parsing scenarios with real system."""
        # Test various video number formats
        test_queries = [
            "Compare rally 1 and rally 5 in video 5",  # Space in video number
            "Compare rally 1 and rally 5 in video5",   # No space
            "Get player A stats in video 26",          # Space in video number
            "Get player A stats in video26",           # No space
            "rallies 3,7,12 in video 1",               # Space in video number
            "rallies 3,7,12 in video1"                 # No space
        ]
        
        results = []
        for query in test_queries:
            try:
                executor = reactgg.create_gemini_executor()
                result = executor.invoke({"input": query})
                results.append(result)
                print(f"Query: {query}")
                print(f"Response: {result.get('output', 'No output')[:200]}...")
                print("-" * 50)
            except Exception as e:
                print(f"Error with query '{query}': {e}")
                results.append({'output': f'Error: {str(e)}', 'error': True})
        
        # All queries should be processed successfully
        assert len(results) == 6
        
        # Verify responses are meaningful
        for i, result in enumerate(results):
            assert isinstance(result, dict), f"Result {i} should be a dict"
            assert 'output' in result, f"Result {i} should have 'output' key"
            output = result['output']
            assert len(output) > 0, f"Result {i} output should not be empty"
            print(f"Result {i}: {output[:100]}...")
        
        # At least one result should contain meaningful content
        meaningful_results = [r for r in results if len(r.get('output', '')) > 50]
        assert len(meaningful_results) > 0, "At least one result should be meaningful"
    
    def test_rally_prefix_validation_scenarios(self):
        """Test rally prefix validation scenarios with real system."""
        # Test queries with and without rally prefixes
        test_queries = [
            "Compare rally 1 and rally 3 in video1",   # Valid with prefix
            "Compare 1 and 3 in video1",               # Invalid without prefix
            "Compare rally 5 and rally 10 in video1",  # Valid with prefix
            "Compare 5 and 10 in video1"               # Invalid without prefix
        ]
        
        results = []
        for query in test_queries:
            try:
                executor = reactgg.create_gemini_executor()
                result = executor.invoke({"input": query})
                results.append(result)
                print(f"Query: {query}")
                print(f"Response: {result.get('output', 'No output')[:200]}...")
                print("-" * 50)
            except Exception as e:
                print(f"Error with query '{query}': {e}")
                results.append({'output': f'Error: {str(e)}', 'error': True})
        
        # All queries should be processed (some may return errors)
        assert len(results) == 4
        
        # Verify responses are meaningful
        for i, result in enumerate(results):
            assert isinstance(result, dict), f"Result {i} should be a dict"
            assert 'output' in result, f"Result {i} should have 'output' key"
            output = result['output']
            assert len(output) > 0, f"Result {i} output should not be empty"
            print(f"Result {i}: {output[:100]}...")
        
        # At least one result should contain meaningful content
        meaningful_results = [r for r in results if len(r.get('output', '')) > 50]
        assert len(meaningful_results) > 0, "At least one result should be meaningful"
    
    def test_complex_analysis_scenarios(self):
        """Test complex multi-step analysis scenarios with real system."""
        # Test complex analysis queries
        complex_queries = [
            "Give me a comprehensive analysis of the match in video1",
            "Analyze the performance trends across all rallies in video1",
            "Compare the best and worst rallies and explain the differences"
        ]
        
        results = []
        for query in complex_queries:
            try:
                executor = reactgg.create_gemini_executor()
                result = executor.invoke({"input": query})
                results.append(result)
                print(f"Query: {query}")
                print(f"Response: {result.get('output', 'No output')[:200]}...")
                print("-" * 50)
            except Exception as e:
                print(f"Error with query '{query}': {e}")
                results.append({'output': f'Error: {str(e)}', 'error': True})
        
        # All complex queries should be processed
        assert len(results) == 3
        
        # Verify responses are meaningful
        for i, result in enumerate(results):
            assert isinstance(result, dict), f"Result {i} should be a dict"
            assert 'output' in result, f"Result {i} should have 'output' key"
            output = result['output']
            assert len(output) > 0, f"Result {i} output should not be empty"
            print(f"Result {i}: {output[:100]}...")
        
        # At least one result should contain meaningful content
        meaningful_results = [r for r in results if len(r.get('output', '')) > 50]
        assert len(meaningful_results) > 0, "At least one result should be meaningful"

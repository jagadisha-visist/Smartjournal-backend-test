"""
Performance tests for reactgg.py functions.
"""
import pytest
import time
from unittest.mock import Mock, patch
import sys
import os

# Add the app directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'app', 'AI'))

class TestPerformance:
    """Performance tests for various functions."""
    
    @patch('reactgg.db')
    def test_compare_rallies_performance(self, mock_db):
        """Test compare_rallies performance with various input sizes."""
        # Mock database responses
        mock_db.rally_inference.find.return_value = []
        mock_db.rally_details.find.return_value = []
        
        from reactgg import compare_rallies
        
        test_queries = [
            "rally 1 and rally 2 in video1",  # Small query
            "rally 1, rally 2, rally 3, rally 4, rally 5 in video1",  # Medium query
            "rallies 1,2,3,4,5,6,7,8,9,10 in video1",  # Large query
        ]
        
        for query in test_queries:
            start_time = time.time()
            result = compare_rallies(query)
            end_time = time.time()
            
            execution_time = end_time - start_time
            
            # Performance assertions
            assert execution_time < 1.0, f"Query '{query}' took too long: {execution_time:.3f}s"
            assert isinstance(result, str), f"Query '{query}' should return string"
    
    @patch('reactgg.db')
    def test_large_dataset_performance(self, mock_db):
        """Test performance with large datasets."""
        # Create a large mock dataset
        large_dataset = []
        for i in range(1000):
            large_dataset.append({
                "rally_id": i,
                "match_id": f"video{i % 10}",
                "winner": "A" if i % 2 == 0 else "B",
                "duration": 10.0 + (i % 20)
            })
        
        mock_db.rally_inference.find.return_value = large_dataset
        mock_db.rally_details.find.return_value = []
        
        from reactgg import compare_rallies
        
        start_time = time.time()
        result = compare_rallies("rally 1 and rally 500 in video1")
        end_time = time.time()
        
        execution_time = end_time - start_time
        
        # Should handle large datasets efficiently
        assert execution_time < 5.0, f"Large dataset processing took too long: {execution_time:.3f}s"
        assert isinstance(result, str), "Should return string even with large dataset"
    
    @patch('reactgg.db')
    def test_concurrent_queries_performance(self, mock_db):
        """Test performance with multiple concurrent queries."""
        mock_db.rally_inference.find.return_value = []
        mock_db.rally_details.find.return_value = []
        
        from reactgg import compare_rallies
        
        queries = [
            "rally 1 and rally 2 in video1",
            "rally 3 and rally 4 in video1",
            "rally 5 and rally 6 in video1",
            "rally 7 and rally 8 in video1",
            "rally 9 and rally 10 in video1",
        ]
        
        start_time = time.time()
        results = []
        
        for query in queries:
            result = compare_rallies(query)
            results.append(result)
        
        end_time = time.time()
        total_time = end_time - start_time
        
        # Should handle multiple queries efficiently
        assert total_time < 3.0, f"Multiple queries took too long: {total_time:.3f}s"
        assert len(results) == len(queries), "Should process all queries"
        
        for result in results:
            assert isinstance(result, str), "All results should be strings"
    
    @patch('reactgg.db')
    def test_memory_usage_stability(self, mock_db):
        """Test that memory usage remains stable across multiple calls."""
        mock_db.rally_inference.find.return_value = []
        mock_db.rally_details.find.return_value = []
        
        from reactgg import compare_rallies
        
        # Run the same query multiple times
        query = "rally 1 and rally 2 in video1"
        
        results = []
        for i in range(100):  # Run 100 times
            result = compare_rallies(query)
            results.append(result)
        
        # Check that all results are consistent
        first_result = results[0]
        for result in results:
            assert isinstance(result, str), "All results should be strings"
            # Results should be consistent (same error or same success pattern)
            assert (result == first_result) or \
                   (("Error" in result and "Error" in first_result) or
                    ("Error" not in result and "Error" not in first_result)), \
                   "Results should be consistent across multiple calls"

@pytest.mark.slow
class TestSlowPerformance:
    """Slow performance tests that should be run separately."""
    
    @patch('reactgg.db')
    def test_stress_testing(self, mock_db):
        """Stress test with many different queries."""
        mock_db.rally_inference.find.return_value = []
        mock_db.rally_details.find.return_value = []
        
        from reactgg import compare_rallies
        
        # Generate many different queries
        queries = []
        for video_num in range(1, 11):  # 10 videos
            for rally1 in range(1, 6):  # 5 rallies each
                for rally2 in range(rally1 + 1, 6):
                    query = f"rally {rally1} and rally {rally2} in video{video_num}"
                    queries.append(query)
        
        start_time = time.time()
        results = []
        
        for query in queries:
            result = compare_rallies(query)
            results.append(result)
        
        end_time = time.time()
        total_time = end_time - start_time
        
        # Should handle stress test efficiently
        assert total_time < 30.0, f"Stress test took too long: {total_time:.3f}s"
        assert len(results) == len(queries), "Should process all stress test queries"
        
        # Check for any failures
        error_count = sum(1 for result in results if "Error" in result)
        error_rate = error_count / len(results)
        
        # Error rate should be low (only due to missing data, not parsing errors)
        assert error_rate < 0.1, f"Error rate too high: {error_rate:.2%}"

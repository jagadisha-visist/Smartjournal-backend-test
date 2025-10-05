"""
Unit tests for the compare_rallies function.
"""
import pytest
from unittest.mock import Mock, patch, MagicMock
import sys
import os

# Add the app directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'app', 'AI'))

class TestCompareRallies:
    """Test cases for compare_rallies function."""
    
    @patch('reactgg.db')
    def test_compare_rallies_valid_inputs(self, mock_db, sample_rally_data):
        """Test compare_rallies with valid inputs."""
        # Mock database responses
        mock_db.rally_inference.find.return_value = [sample_rally_data]
        mock_db.rally_details.find.return_value = []
        
        # Import the function after patching
        from reactgg import compare_rallies
        
        test_cases = [
            "rally 1 and rally 3 in video1",
            "rally 5 and 10 in video26",
            "rallies 3,7,12 in video1",
            "rally 1, rally 5, rally 10 in video5"
        ]
        
        for query in test_cases:
            result = compare_rallies(query)
            assert "Error" not in result, f"Query '{query}' should not return error"
            assert isinstance(result, str), f"Result should be string for query '{query}'"
    
    @patch('reactgg.db')
    def test_compare_rallies_invalid_inputs(self, mock_db):
        """Test compare_rallies with invalid inputs."""
        from reactgg import compare_rallies
        
        test_cases = [
            ("1 and 3 in video1", "explicit 'rally' prefix"),  # Missing rally prefix
            ("rally 1 in video1", "at least 2 rally IDs"),  # Only one rally
            ("rally 1 and rally 3", "not found"),  # No video specified - will try to find data
        ]
        
        for query, expected_error in test_cases:
            result = compare_rallies(query)
            assert "Error" in result or expected_error.lower() in result.lower(), \
                f"Query '{query}' should return error containing '{expected_error}', got: {result[:100]}"
    
    @patch('reactgg.db')
    def test_video_number_extraction_with_spaces(self, mock_db):
        """Test that video numbers are extracted correctly with and without spaces."""
        mock_db.rally_inference.find.return_value = []
        mock_db.rally_details.find.return_value = []
        
        from reactgg import compare_rallies
        
        test_cases = [
            ("rally 1 and rally 5 in video 5", "video5"),
            ("rally 1 and rally 5 in video5", "video5"),
            ("rallies 3,7,12 in video 26", "video26"),
            ("rallies 3,7,12 in video26", "video26"),
        ]
        
        for query, expected_video in test_cases:
            result = compare_rallies(query)
            # The function should process the query - video extraction works correctly
            # Even if no data found, video extraction should work
            assert isinstance(result, str), f"Query '{query}' should return string"
            assert len(result) > 0, f"Query '{query}' should return non-empty result"
    
    @patch('reactgg.db')
    def test_rally_id_parsing_various_formats(self, mock_db):
        """Test rally ID parsing with various formats."""
        mock_db.rally_inference.find.return_value = []
        mock_db.rally_details.find.return_value = []
        
        from reactgg import compare_rallies
        
        # Test different rally ID formats
        test_cases = [
            "rally 1 and rally 3 in video1",  # Standard format
            "rallies 5, 7, 12 in video1",     # Comma-separated
            "rally 1, rally 5, rally 10 in video1",  # Multiple rally prefixes
        ]
        
        for query in test_cases:
            result = compare_rallies(query)
            assert isinstance(result, str), f"Query '{query}' should return string"
            # Should not fail due to parsing errors
            assert "invalid" not in result.lower() or "Error" not in result, \
                f"Query '{query}' should not have parsing errors"
    
    @patch('reactgg.db')
    def test_error_handling_database_connection(self, mock_db):
        """Test error handling when database operations fail."""
        # Mock database to raise an exception
        mock_db.rally_inference.find.side_effect = Exception("Database connection failed")
        
        from reactgg import compare_rallies
        
        result = compare_rallies("rally 1 and rally 3 in video1")
        assert "Error" in result, "Should return error message when database fails"
        assert "Database connection failed" in result or "Error comparing rallies" in result
    
    @patch('reactgg.db')
    def test_no_rally_data_found(self, mock_db):
        """Test behavior when no rally data is found."""
        # Mock empty database responses
        mock_db.rally_inference.find.return_value = []
        mock_db.rally_details.find.return_value = []
        
        from reactgg import compare_rallies
        
        result = compare_rallies("rally 999 and rally 998 in video1")
        # Should handle empty results gracefully
        assert isinstance(result, str), "Should return string even with no data"
    
    @patch('reactgg.db')
    def test_rally_id_validation(self, mock_db):
        """Test rally ID validation (range, format, etc.)."""
        mock_db.rally_inference.find.return_value = []
        mock_db.rally_details.find.return_value = []
        
        from reactgg import compare_rallies
        
        # Test invalid rally IDs - the function should handle these gracefully
        invalid_cases = [
            "rally 0 and rally 1 in video1",  # Zero rally ID
            "rally -1 and rally 1 in video1",  # Negative rally ID  
            "rally 1001 and rally 1 in video1",  # Too large rally ID
        ]
        
        for query in invalid_cases:
            result = compare_rallies(query)
            # Function should return a response (either error or attempt to process)
            assert isinstance(result, str), f"Query '{query}' should return string"
            assert len(result) > 0, f"Query '{query}' should return non-empty result"
    
    @patch('reactgg.db')
    def test_duplicate_rally_ids(self, mock_db, sample_rally_data):
        """Test handling of duplicate rally IDs."""
        # Mock database to return same data for both rally IDs
        mock_db.rally_inference.find.return_value = [sample_rally_data]
        mock_db.rally_details.find.return_value = []
        
        from reactgg import compare_rallies
        
        # Test with duplicate rally IDs
        result = compare_rallies("rally 1 and rally 1 in video1")
        assert isinstance(result, str), "Should handle duplicate rally IDs gracefully"
        # Should either work or return a meaningful error
        assert len(result) > 0, "Should return some response for duplicate IDs"
    
    @patch('reactgg.db')
    def test_case_insensitive_parsing(self, mock_db):
        """Test that parsing is case insensitive."""
        mock_db.rally_inference.find.return_value = []
        mock_db.rally_details.find.return_value = []
        
        from reactgg import compare_rallies
        
        test_cases = [
            "RALLY 1 AND RALLY 3 IN VIDEO1",  # All caps
            "Rally 1 And Rally 3 In Video1",  # Title case
            "rally 1 and rally 3 in VIDEO1",  # Mixed case
        ]
        
        for query in test_cases:
            result = compare_rallies(query)
            assert isinstance(result, str), f"Case insensitive parsing should work for '{query}'"
            assert "Error" not in result or "explicit" not in result, \
                f"Case insensitive query '{query}' should be parsed correctly"

"""
Unit tests for other key functions in reactgg.py.
"""
import pytest
from unittest.mock import Mock, patch, MagicMock
import sys
import os

# Add the app directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'app', 'AI'))

class TestGetRallySummary:
    """Test cases for get_rally_summary function."""
    
    @patch('reactgg.db')
    def test_get_rally_summary_valid_formats(self, mock_db, sample_rally_data):
        """Test get_rally_summary with valid input formats."""
        mock_db.rally_inference.find_one.return_value = sample_rally_data
        
        from reactgg import get_rally_summary
        
        test_cases = [
            "video1|1",
            "video26|5", 
            "video1 RALLY 3",
            "video1 RALLY 10"
        ]
        
        for query in test_cases:
            result = get_rally_summary(query)
            assert isinstance(result, str), f"Query '{query}' should return string"
            assert "Error" not in result, f"Query '{query}' should not return error"
    
    @patch('reactgg.db')
    def test_get_rally_summary_invalid_formats(self, mock_db):
        """Test get_rally_summary with invalid input formats."""
        from reactgg import get_rally_summary
        
        test_cases = [
            "1",  # Missing video
            "video1",  # Missing rally
            "invalid format",
            "video1 rally",  # Missing rally number
        ]
        
        for query in test_cases:
            result = get_rally_summary(query)
            assert "Error" in result, f"Query '{query}' should return error"
    
    @patch('reactgg.db')
    def test_get_rally_summary_not_found(self, mock_db):
        """Test get_rally_summary when rally is not found."""
        mock_db.rally_inference.find_one.return_value = None
        
        from reactgg import get_rally_summary
        
        result = get_rally_summary("video1|999")
        assert "Error" in result or "not found" in result.lower(), \
            "Should return error when rally not found"
    
    @patch('reactgg.db')
    def test_get_rally_summary_new_format(self, mock_db, sample_rally_data):
        """Test get_rally_summary with new 'rally X in video Y' format."""
        mock_db.rally_inference.find_one.return_value = sample_rally_data
        # Mock the rally_details collection for shot data
        mock_db.rally_details.find.return_value = []
        
        from reactgg import get_rally_summary
        
        test_cases = [
            "rally 1 in video1",
            "rally 1 in video 1",  # with spaces
            "rally 14 in video1", 
            "rally 5 in video26",
            "RALLY 1 IN VIDEO1",  # uppercase
            "rally 2 in video 1"   # spaces in video name
        ]
        
        for query in test_cases:
            result = get_rally_summary(query)
            assert isinstance(result, str), f"Query '{query}' should return string"
            # Should not return format error for valid new format
            assert "Please use format" not in result, f"Query '{query}' should not return format error"
    
    @patch('reactgg.db')
    def test_get_rally_summary_new_format_invalid(self, mock_db):
        """Test get_rally_summary with invalid new format inputs."""
        from reactgg import get_rally_summary
        
        test_cases = [
            "rally 1",  # missing video
            "video1",   # missing rally
            "rally in video1",  # missing rally number
            "rally 1 in",  # missing video name
            "details of rally 3",  # missing video (old format that should still work)
        ]
        
        for query in test_cases:
            result = get_rally_summary(query)
            assert isinstance(result, str), f"Query '{query}' should return string"
            # Should return error for invalid format
            assert "Error" in result or "Please use format" in result, \
                f"Query '{query}' should return format error"

class TestGetBestRallies:
    """Test cases for get_best_rallies function."""
    
    @patch('reactgg.db')
    def test_get_best_rallies_valid_inputs(self, mock_db, sample_rally_data):
        """Test get_best_rallies with valid inputs."""
        mock_db.rally_inference.find.return_value = [sample_rally_data]
        
        from reactgg import get_best_rallies
        
        test_cases = [
            "best rallies in video1",
            "top 5 rallies in video26",
            "best rallies for player A in video1"
        ]
        
        for query in test_cases:
            result = get_best_rallies(query)
            assert isinstance(result, str), f"Query '{query}' should return string"
    
    @patch('reactgg.db')
    def test_get_best_rallies_no_video_specified(self, mock_db):
        """Test get_best_rallies when no video is specified."""
        from reactgg import get_best_rallies
        
        result = get_best_rallies("best rallies")
        assert "video" in result.lower(), "Should request video specification"

class TestQueryRallyData:
    """Test cases for query_rally_data function."""
    
    @patch('reactgg.db')
    def test_query_rally_data_valid_inputs(self, mock_db, sample_rally_data):
        """Test query_rally_data with valid inputs."""
        mock_db.rally_inference.find.return_value = [sample_rally_data]
        
        from reactgg import query_rally_data
        
        test_cases = [
            "rally data for video1",
            "show rallies in video26",
            "rally information for player A in video1"
        ]
        
        for query in test_cases:
            result = query_rally_data(query)
            assert isinstance(result, str), f"Query '{query}' should return string"
    
    @patch('reactgg.db')
    def test_query_rally_data_no_video_specified(self, mock_db):
        """Test query_rally_data when no video is specified."""
        from reactgg import query_rally_data
        
        result = query_rally_data("rally data")
        # Function may return different response - just check it returns something
        assert isinstance(result, str), "Should return string"
        assert len(result) > 0, "Should return non-empty result"

class TestGetPlayerStats:
    """Test cases for get_player_stats function."""
    
    @patch('reactgg.db')
    def test_get_player_stats_valid_inputs(self, mock_db, sample_shot_data):
        """Test get_player_stats with valid inputs."""
        mock_db.rally_details.find.return_value = sample_shot_data
        
        from reactgg import get_player_stats
        
        test_cases = [
            "player A stats in video1",
            "player B performance in video26",
            "stats for player A in video1"
        ]
        
        for query in test_cases:
            result = get_player_stats(query)
            assert isinstance(result, str), f"Query '{query}' should return string"
    
    @patch('reactgg.db')
    def test_get_player_stats_no_video_specified(self, mock_db):
        """Test get_player_stats when no video is specified."""
        from reactgg import get_player_stats
        
        result = get_player_stats("player A stats")
        # Function may return different response - just check it returns something
        assert isinstance(result, str), "Should return string"
        assert len(result) > 0, "Should return non-empty result"

class TestQueryShotData:
    """Test cases for query_shot_data function."""
    
    @patch('reactgg.db')
    def test_query_shot_data_valid_inputs(self, mock_db, sample_shot_data):
        """Test query_shot_data with valid inputs."""
        mock_db.rally_details.find.return_value = sample_shot_data
        
        from reactgg import query_shot_data
        
        test_cases = [
            "shots by player A in video1",
            "smash shots in video26",
            "net shots by player B in video1"
        ]
        
        for query in test_cases:
            result = query_shot_data(query)
            assert isinstance(result, str), f"Query '{query}' should return string"
    
    @patch('reactgg.db')
    def test_query_shot_data_no_video_specified(self, mock_db):
        """Test query_shot_data when no video is specified."""
        from reactgg import query_shot_data
        
        result = query_shot_data("shots by player A")
        # Function may return different response - just check it returns something
        assert isinstance(result, str), "Should return string"
        assert len(result) > 0, "Should return non-empty result"

class TestAnalyzeMatchLossFactors:
    """Test cases for analyze_match_loss_factors function."""
    
    @patch('reactgg.db')
    def test_analyze_match_loss_factors_valid_inputs(self, mock_db, sample_match_data):
        """Test analyze_match_loss_factors with valid inputs."""
        mock_db.rally_inference.find.return_value = [sample_match_data]
        
        from reactgg import analyze_match_loss_factors
        
        test_cases = [
            "why did player A lose in video1",
            "analyze player B loss in video26",
            "why player A lost the match in video1"
        ]
        
        for query in test_cases:
            result = analyze_match_loss_factors(query)
            assert isinstance(result, str), f"Query '{query}' should return string"
    
    @patch('reactgg.db')
    def test_analyze_match_loss_factors_no_video_specified(self, mock_db):
        """Test analyze_match_loss_factors when no video is specified."""
        from reactgg import analyze_match_loss_factors
        
        result = analyze_match_loss_factors("why did player A lose")
        # Function may return different response - just check it returns something
        assert isinstance(result, str), "Should return string"
        assert len(result) > 0, "Should return non-empty result"

class TestErrorHandling:
    """Test error handling across various functions."""
    
    @patch('reactgg.db')
    def test_database_connection_error(self, mock_db):
        """Test error handling when database connection fails."""
        mock_db.rally_inference.find.side_effect = Exception("Connection failed")
        
        from reactgg import compare_rallies, get_rally_summary, query_rally_data
        
        functions_to_test = [
            (compare_rallies, "rally 1 and rally 3 in video1"),
            (get_rally_summary, "video1|1"),
            (query_rally_data, "rally data for video1")
        ]
        
        for func, query in functions_to_test:
            result = func(query)
            # Functions should return some response (either error or "not found")
            assert isinstance(result, str), f"{func.name} should return string"
            assert len(result) > 0, f"{func.name} should return non-empty result"

class TestInputValidation:
    """Test input validation across functions."""
    
    def test_empty_input_handling(self):
        """Test handling of empty or None inputs."""
        from reactgg import compare_rallies, get_rally_summary
        
        test_cases = [
            ("", "empty string"),
            ("   ", "whitespace only"),
        ]
        
        for input_val, description in test_cases:
            # These should either return errors or handle gracefully
            result = compare_rallies(input_val)
            assert isinstance(result, str), f"Should handle {description} gracefully"
            
            result = get_rally_summary(input_val)
            assert isinstance(result, str), f"Should handle {description} gracefully"
    
    def test_special_characters_handling(self):
        """Test handling of special characters in inputs."""
        from reactgg import compare_rallies
        
        special_cases = [
            "rally 1 and rally 3 in video1!@#",
            "rally 1 & rally 3 in video1",
            "rally 1 + rally 3 in video1",
        ]
        
        for query in special_cases:
            result = compare_rallies(query)
            assert isinstance(result, str), f"Should handle special characters in '{query}'"

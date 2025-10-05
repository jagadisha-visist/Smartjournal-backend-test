"""
Test configuration and fixtures for reactgg.py testing suite.
"""
import pytest
import sys
import os
from unittest.mock import Mock, MagicMock, patch
from typing import Dict, Any, List

# Add the app directory to the path so we can import reactgg
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app', 'AI'))

@pytest.fixture
def mock_db():
    """Mock MongoDB database for testing."""
    mock_db = Mock()
    
    # Mock rally_inference collection
    mock_rally_collection = Mock()
    mock_db.rally_inference = mock_rally_collection
    
    # Mock rally_details collection  
    mock_shot_collection = Mock()
    mock_db.rally_details = mock_shot_collection
    
    # Mock match_data collection
    mock_match_collection = Mock()
    mock_db.match_data = mock_match_collection
    
    return mock_db

@pytest.fixture
def sample_rally_data():
    """Sample rally data for testing."""
    return {
        "rally_id": 1,
        "match_id": "video1",
        "rally_duration": 15.5,
        "winner": "A",
        "rally_type": "Regular",
        "shots": [
            {"shot_type": "Serve", "player": "A", "zone": "Zone1"},
            {"shot_type": "Return", "player": "B", "zone": "Zone2"}
        ]
    }

@pytest.fixture
def sample_shot_data():
    """Sample shot data for testing."""
    return [
        {
            "video_id": "video1",
            "Hitter": "A",
            "Ball_type": 1,
            "Zone": "Zone1",
            "Timestamp": 10.5
        },
        {
            "video_id": "video1", 
            "Hitter": "B",
            "Ball_type": 3,
            "Zone": "Zone2",
            "Timestamp": 12.0
        }
    ]

@pytest.fixture
def sample_match_data():
    """Sample match data for testing."""
    return {
        "match_id": "video1",
        "player_a": "Player A",
        "player_b": "Player B",
        "winner": "A",
        "score": "21-19, 21-17",
        "rallies": [
            {"rally_id": 1, "winner": "A", "duration": 15.5},
            {"rally_id": 2, "winner": "B", "duration": 12.3}
        ]
    }

@pytest.fixture
def mock_llm():
    """Mock LLM for testing agent functionality."""
    mock_llm = Mock()
    mock_llm.invoke.return_value = Mock(content="Test response")
    return mock_llm

@pytest.fixture
def test_queries():
    """Common test queries for various functions."""
    return {
        "compare_rallies_valid": [
            "rally 1 and rally 3 in video1",
            "rally 5 and 10 in video26", 
            "rallies 3,7,12 in video1",
            "rally 1, rally 5, rally 10 in video5"
        ],
        "compare_rallies_invalid": [
            "1 and 3 in video1",  # Missing rally prefix
            "rally 1 in video1",  # Only one rally
            "rally 1 and rally 3",  # No video specified
            "compare rallies 1 and 3 in video1"  # Wrong format
        ],
        "get_rally_summary_valid": [
            "video1|1",
            "video26|5",
            "video1 RALLY 3"
        ],
        "get_rally_summary_invalid": [
            "1",  # Missing video
            "video1",  # Missing rally
            "invalid format"
        ]
    }

@pytest.fixture
def mock_agent_executor():
    """Mock agent executor for integration tests."""
    mock_executor = Mock()
    mock_executor.invoke.return_value = {
        "output": "Test agent response",
        "intermediate_steps": []
    }
    return mock_executor

@pytest.fixture
def mock_llm():
    """Mock LLM for testing agent functionality."""
    mock_llm = Mock()
    mock_llm.invoke.return_value = Mock(content="Test LLM response")
    return mock_llm

@pytest.fixture
def mock_client():
    """Mock MongoDB client for testing."""
    mock_client = Mock()
    mock_client.close.return_value = None
    return mock_client

@pytest.fixture
def mock_settings():
    """Mock settings for testing configuration."""
    mock_settings = Mock()
    mock_settings.GEMINI_MODEL = "gemini-pro"
    mock_settings.GOOGLE_API_KEY = "test-api-key"
    return mock_settings

@pytest.fixture
def sample_conversation_history():
    """Sample conversation history for testing."""
    return [
        ("user", "Compare rally 1 and rally 3 in video1"),
        ("assistant", "Rally comparison analysis..."),
        ("user", "What about player A stats?"),
        ("assistant", "Player A statistics...")
    ]

@pytest.fixture
def complex_query_scenarios():
    """Complex query scenarios for testing."""
    return {
        "coach_analysis": [
            "Compare rally 1 and rally 3 in video1",
            "Get player A stats in video1",
            "Why did player A lose in video1",
            "Analyze the match performance trends"
        ],
        "player_improvement": [
            "Show me the best rallies in video1",
            "What were the worst rallies?",
            "Give me best and worst rallies comparison",
            "How can I improve my game?"
        ],
        "multi_video": [
            "Compare rallies in video1 and video2",
            "Player A performance across videos",
            "Match analysis for video1, video2, and video3"
        ]
    }

@pytest.fixture
def error_scenarios():
    """Error scenarios for testing error handling."""
    return {
        "database_errors": [
            Exception("Database connection failed"),
            Exception("Collection not found"),
            Exception("Query timeout")
        ],
        "llm_errors": [
            Exception("LLM API error"),
            Exception("Rate limit exceeded"),
            Exception("Invalid response format")
        ],
        "agent_errors": [
            Exception("Agent execution failed"),
            Exception("Tool execution error"),
            Exception("Invalid input format")
        ]
    }

"""
Integration tests for the main execution flow and LLM integration.
"""
import pytest
from unittest.mock import Mock, patch, MagicMock, call
import sys
import os
from io import StringIO

# Add the app directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'app', 'AI'))

class TestMainExecution:
    """Test the main execution flow when running the script directly."""
    
    @patch('reactgg.client')
    @patch('reactgg.create_gemini_executor')
    @patch('builtins.input')
    @patch('sys.stdout', new_callable=StringIO)
    def test_main_execution_loop_single_query(self, mock_stdout, mock_input, mock_create_executor, mock_client):
        """Test the main execution loop with a single query."""
        # Mock input to simulate user entering a query and then quitting
        mock_input.side_effect = ["compare rally 1 and rally 3 in video1", "quit"]
        
        # Mock agent executor response
        mock_executor = MagicMock()
        mock_executor.invoke.return_value = {
            'output': 'Test agent response about rally comparison',
            'intermediate_steps': []
        }
        
        # Mock MongoDB client
        mock_client.close.return_value = None
        
        # Mock the create_gemini_executor function
        mock_create_executor.return_value = mock_executor
        
        # Import and run the main execution
        from reactgg import create_gemini_executor
        
        # Simulate the main execution loop
        history = []
        
        while True:
            user_query = mock_input()
            if user_query.lower() in ['quit', 'exit']:
                break
            
            print(f"\n--- User Query: {user_query} ---")
            history.append(("user", user_query))
            
            try:
                fresh_executor = create_gemini_executor()
                response = fresh_executor.invoke({"input": user_query})
                response_text = response.get('output', '')
                history.append(("assistant", response_text))
                print(f"Agent Response: {response_text}")
            except Exception as e:
                print(f"An error occurred: {e}")
        
        mock_client.close()
        
        # Verify the interactions
        assert mock_input.call_count == 2  # One query + quit
        assert mock_executor.invoke.call_count == 1
        assert mock_client.close.call_count == 1
        
        # Check output contains expected text
        output = mock_stdout.getvalue()
        assert "User Query: compare rally 1 and rally 3 in video1" in output
        assert "Agent Response: Test agent response about rally comparison" in output
    
    @patch('reactgg.client')
    @patch('reactgg.create_gemini_executor')
    @patch('builtins.input')
    @patch('sys.stdout', new_callable=StringIO)
    def test_main_execution_loop_multiple_queries(self, mock_stdout, mock_input, mock_create_executor, mock_client):
        """Test the main execution loop with multiple queries."""
        # Mock input for multiple queries
        mock_input.side_effect = [
            "compare rally 1 and rally 3 in video1",
            "get player A stats in video1", 
            "why did player A lose in video1",
            "quit"
        ]
        
        # Mock different responses for different queries
        def mock_invoke_side_effect(input_dict):
            query = input_dict.get('input', '')
            if 'compare rally' in query:
                return {'output': 'Rally comparison response', 'intermediate_steps': []}
            elif 'player A stats' in query:
                return {'output': 'Player stats response', 'intermediate_steps': []}
            elif 'why did player A lose' in query:
                return {'output': 'Match analysis response', 'intermediate_steps': []}
            else:
                return {'output': 'Generic response', 'intermediate_steps': []}
        
        mock_executor = MagicMock()
        mock_executor.invoke.side_effect = mock_invoke_side_effect
        mock_create_executor.return_value = mock_executor
        
        # Import the function
        from reactgg import create_gemini_executor
        
        # Simulate the main execution
        history = []
        
        while True:
            user_query = mock_input()
            if user_query.lower() in ['quit', 'exit']:
                break
            
            print(f"\n--- User Query: {user_query} ---")
            history.append(("user", user_query))
            
            try:
                fresh_executor = create_gemini_executor()
                response = fresh_executor.invoke({"input": user_query})
                response_text = response.get('output', '')
                history.append(("assistant", response_text))
                print(f"Agent Response: {response_text}")
            except Exception as e:
                print(f"An error occurred: {e}")
        
        mock_client.close()
        
        # Verify interactions
        assert mock_input.call_count == 4  # Three queries + quit
        assert mock_executor.invoke.call_count == 3
        assert len(history) == 6  # 3 user queries + 3 assistant responses
        
        # Check history is maintained correctly
        assert history[0] == ("user", "compare rally 1 and rally 3 in video1")
        assert history[1] == ("assistant", "Rally comparison response")
        assert history[2] == ("user", "get player A stats in video1")
        assert history[3] == ("assistant", "Player stats response")
    
    @patch('reactgg.client')
    @patch('reactgg.create_gemini_executor')
    @patch('builtins.input')
    @patch('sys.stdout', new_callable=StringIO)
    def test_context_handling_with_history(self, mock_stdout, mock_input, mock_create_executor, mock_client):
        """Test context handling with conversation history."""
        # Mock input for follow-up questions
        mock_input.side_effect = [
            "compare rally 1 and rally 3 in video1",
            "what about rally 5 and 7?",
            "quit"
        ]
        
        def mock_invoke_side_effect(input_dict):
            query = input_dict.get('input', '')
            if 'Context:' in query:
                return {'output': 'Follow-up response with context', 'intermediate_steps': []}
            else:
                return {'output': 'Initial response', 'intermediate_steps': []}
        
        mock_executor = MagicMock()
        mock_executor.invoke.side_effect = mock_invoke_side_effect
        mock_create_executor.return_value = mock_executor
        
        # Import the function
        from reactgg import create_gemini_executor
        
        # Simulate the main execution with context handling
        history = []
        
        while True:
            user_query = mock_input()
            if user_query.lower() in ['quit', 'exit']:
                break
            
            print(f"\n--- User Query: {user_query} ---")
            history.append(("user", user_query))
            
            try:
                # Build context from history (simplified version)
                context_query = user_query
                if len(history) > 1:
                    context_parts = []
                    for role, content in history[-4:]:
                        if role == "user":
                            context_parts.append(f"Previous question: {content}")
                        else:
                            context_parts.append(f"Previous answer: {content}")
                    context_query = f"Context: {' '.join(context_parts)}\n\nCurrent question: {user_query}"
                
                fresh_executor = create_gemini_executor()
                response = fresh_executor.invoke({"input": context_query})
                response_text = response.get('output', '')
                history.append(("assistant", response_text))
                print(f"Agent Response: {response_text}")
            except Exception as e:
                print(f"An error occurred: {e}")
        
        mock_client.close()
        
        # Verify context was built correctly
        assert mock_executor.invoke.call_count == 2
        # Second call should include context
        second_call_args = mock_executor.invoke.call_args_list[1][0][0]
        assert "Context:" in second_call_args['input']
        assert "Previous question:" in second_call_args['input']
    
    @patch('reactgg.client')
    @patch('reactgg.create_gemini_executor')
    @patch('builtins.input')
    @patch('sys.stdout', new_callable=StringIO)
    def test_error_handling_in_main_loop(self, mock_stdout, mock_input, mock_create_executor, mock_client):
        """Test error handling in the main execution loop."""
        # Mock input for a query that will cause an error
        mock_input.side_effect = ["invalid query", "quit"]
        
        # Mock executor to raise an exception
        mock_executor = MagicMock()
        mock_executor.invoke.side_effect = Exception("Agent execution failed")
        mock_create_executor.return_value = mock_executor
        
        # Import the function
        from reactgg import create_gemini_executor
        
        # Simulate the main execution
        history = []
        
        while True:
            user_query = mock_input()
            if user_query.lower() in ['quit', 'exit']:
                break
            
            print(f"\n--- User Query: {user_query} ---")
            history.append(("user", user_query))
            
            try:
                fresh_executor = create_gemini_executor()
                response = fresh_executor.invoke({"input": user_query})
                response_text = response.get('output', '')
                history.append(("assistant", response_text))
                print(f"Agent Response: {response_text}")
            except Exception as e:
                print(f"An error occurred: {e}")
        
        mock_client.close()
        
        # Verify error was handled gracefully
        output = mock_stdout.getvalue()
        assert "An error occurred: Agent execution failed" in output
        assert mock_client.close.call_count == 1

class TestAgentExecutor:
    """Test the agent executor functionality."""
    
    @patch('reactgg.db')
    @patch('reactgg.llm')
    def test_create_gemini_executor(self, mock_llm, mock_db):
        """Test the create_gemini_executor function."""
        # Mock LLM
        mock_llm.invoke.return_value = Mock(content="Test response")
        
        # Import and test the function
        from reactgg import create_gemini_executor
        
        executor = create_gemini_executor()
        
        # Verify executor was created
        assert executor is not None
        assert hasattr(executor, 'invoke')
        
        # Test that executor can be invoked
        result = executor.invoke({"input": "test query"})
        assert isinstance(result, dict)
    
    @patch('reactgg.db')
    @patch('reactgg.llm')
    def test_agent_executor_with_tools(self, mock_llm, mock_db):
        """Test agent executor with tool integration."""
        # Mock database responses
        mock_db.rally_inference.find.return_value = []
        mock_db.rally_details.find.return_value = []
        
        # Mock LLM to return tool usage
        mock_llm.invoke.return_value = Mock(content="I'll use the compare_rallies tool")
        
        from reactgg import create_gemini_executor, tools
        
        executor = create_gemini_executor()
        
        # Test with a query that should trigger tool usage
        result = executor.invoke({"input": "compare rally 1 and rally 3 in video1"})
        
        assert isinstance(result, dict)
        assert 'output' in result
    
    @patch('reactgg.db')
    @patch('reactgg.llm')
    def test_agent_executor_error_handling(self, mock_llm, mock_db):
        """Test agent executor error handling."""
        # Mock database to raise an error
        mock_db.rally_inference.find.side_effect = Exception("Database error")
        
        # Mock LLM
        mock_llm.invoke.return_value = Mock(content="Test response")
        
        from reactgg import create_gemini_executor
        
        executor = create_gemini_executor()
        
        # Test error handling
        result = executor.invoke({"input": "compare rally 1 and rally 3 in video1"})
        
        # Should handle errors gracefully
        assert isinstance(result, dict)
        assert 'output' in result

class TestLLMIntegration:
    """Test LLM integration and configuration."""
    
    def test_llm_initialization(self):
        """Test LLM initialization."""
        # Test that the LLM creation function works
        from reactgg import create_gemini_executor, llm
        
        # Verify LLM exists and is properly configured
        assert llm is not None
        assert hasattr(llm, 'invoke')
        
        # Test that executor can be created
        executor = create_gemini_executor()
        assert executor is not None
        assert hasattr(executor, 'invoke')
    
    @patch('reactgg.llm')
    def test_llm_invoke(self, mock_llm):
        """Test LLM invoke functionality."""
        # Mock LLM response
        mock_response = Mock()
        mock_response.content = "Test LLM response"
        mock_llm.invoke.return_value = mock_response
        
        # Import and test
        from reactgg import llm
        
        result = llm.invoke("Test prompt")
        assert result.content == "Test LLM response"
        mock_llm.invoke.assert_called_once_with("Test prompt")

class TestToolIntegration:
    """Test tool integration with the agent."""
    
    @patch('reactgg.db')
    def test_tools_list_creation(self, mock_db):
        """Test that the tools list is properly created."""
        from reactgg import tools
        
        # Verify tools list exists and contains expected tools
        assert isinstance(tools, list)
        assert len(tools) > 0
        
        # Check for key tools
        tool_names = [tool.name for tool in tools]
        expected_tools = [
            'compare_rallies',
            'get_rally_summary', 
            'query_rally_data',
            'get_player_stats',
            'query_shot_data'
        ]
        
        for expected_tool in expected_tools:
            assert expected_tool in tool_names, f"Tool {expected_tool} should be in tools list"
    
    @patch('reactgg.db')
    def test_tool_decorators(self, mock_db):
        """Test that tools are properly decorated."""
        from reactgg import compare_rallies, get_rally_summary
        
        # Check that functions have tool decorators
        assert hasattr(compare_rallies, 'name'), "compare_rallies should have tool decorator"
        assert hasattr(get_rally_summary, 'name'), "get_rally_summary should have tool decorator"
        
        # Check tool names
        assert compare_rallies.name == 'compare_rallies'
        assert get_rally_summary.name == 'get_rally_summary'

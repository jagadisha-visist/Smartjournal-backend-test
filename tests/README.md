# ReactGG Test Suite

This directory contains a comprehensive test suite for the `reactgg.py` file, covering unit tests, integration tests, and performance tests.

## Test Structure

```
tests/
├── conftest.py                    # Test configuration and fixtures
├── requirements.txt               # Test dependencies
├── run_tests.py                   # Test runner script
├── README.md                      # This file
├── unit/                          # Unit tests
│   ├── test_compare_rallies.py    # Tests for compare_rallies function
│   ├── test_other_functions.py    # Tests for other key functions
│   └── test_performance.py        # Performance tests
├── integration/                   # Integration tests
│   └── test_agent_integration.py  # Agent and tool integration tests
├── fixtures/                      # Test data fixtures
└── mocks/                         # Mock objects and utilities
```

## Setup

### 1. Install Test Dependencies

```bash
# Install test dependencies
pip install -r tests/requirements.txt

# Or use the test runner
python tests/run_tests.py --install-deps
```

### 2. Run Tests

#### Quick Start
```bash
# Run all tests
python tests/run_tests.py

# Run with verbose output
python tests/run_tests.py --verbose

# Run with coverage report
python tests/run_tests.py --coverage
```

#### Specific Test Types
```bash
# Run only unit tests
python tests/run_tests.py --type unit

# Run only integration tests
python tests/run_tests.py --type integration
```

#### Using pytest directly
```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/unit/test_compare_rallies.py

# Run with coverage
pytest tests/ --cov=app.AI.reactgg --cov-report=html

# Run with verbose output
pytest tests/ -v

# Run performance tests (marked as slow)
pytest tests/ -m slow
```

## Test Categories

### Unit Tests

#### `test_compare_rallies.py`
- Tests the `compare_rallies` function comprehensively
- Covers valid/invalid inputs, video number extraction, rally ID parsing
- Tests error handling and edge cases
- Validates the explicit "rally" prefix requirement

#### `test_other_functions.py`
- Tests other key functions: `get_rally_summary`, `get_best_rallies`, etc.
- Covers input validation and error handling
- Tests video specification requirements

#### `test_performance.py`
- Performance tests for various functions
- Load testing with large datasets
- Concurrent query testing
- Memory usage stability tests

### Integration Tests

#### `test_agent_integration.py`
- Tests the ReAct agent and tool interactions
- Tests tool chaining and data consistency
- Real-world scenario testing
- Error propagation testing

## Test Features

### Fixtures
The test suite includes comprehensive fixtures in `conftest.py`:

- `mock_db`: Mock MongoDB database
- `sample_rally_data`: Sample rally data for testing
- `sample_shot_data`: Sample shot data for testing
- `sample_match_data`: Sample match data for testing
- `mock_llm`: Mock LLM for agent testing
- `test_queries`: Common test queries

### Mocking
All tests use proper mocking to:
- Isolate functions under test
- Avoid external dependencies (MongoDB, LLM)
- Control test data and scenarios
- Test error conditions

### Coverage
The test suite aims for high code coverage:
- Unit tests cover individual function logic
- Integration tests cover system interactions
- Edge cases and error conditions are tested
- Performance characteristics are validated

## Test Data

### Sample Rally Data
```python
{
    "rally_id": 1,
    "match_id": "video1",
    "rally_duration": 15.5,
    "winner": "A",
    "rally_type": "Regular",
    "shots": [...]
}
```

### Sample Shot Data
```python
{
    "video_id": "video1",
    "Hitter": "A",
    "Ball_type": 1,
    "Zone": "Zone1",
    "Timestamp": 10.5
}
```

## Running Specific Tests

### By Function
```bash
# Test only compare_rallies function
pytest tests/unit/test_compare_rallies.py

# Test specific test method
pytest tests/unit/test_compare_rallies.py::TestCompareRallies::test_compare_rallies_valid_inputs
```

### By Marker
```bash
# Run only slow tests
pytest tests/ -m slow

# Run only unit tests
pytest tests/ -m unit

# Run only integration tests
pytest tests/ -m integration
```

### By Pattern
```bash
# Run tests matching a pattern
pytest tests/ -k "compare_rallies"

# Run tests excluding a pattern
pytest tests/ -k "not slow"
```

## Continuous Integration

The test suite is designed to work with CI/CD systems:

```yaml
# Example GitHub Actions workflow
- name: Run Tests
  run: |
    pip install -r tests/requirements.txt
    python tests/run_tests.py --coverage

- name: Upload Coverage
  uses: codecov/codecov-action@v3
```

## Debugging Tests

### Verbose Output
```bash
pytest tests/ -v -s
```

### Debug Mode
```bash
pytest tests/ --pdb
```

### Test Discovery
```bash
pytest --collect-only tests/
```

## Best Practices

1. **Isolation**: Each test is independent and can run in any order
2. **Mocking**: External dependencies are properly mocked
3. **Data**: Test data is consistent and predictable
4. **Assertions**: Clear, specific assertions with helpful error messages
5. **Coverage**: Aim for high test coverage of critical paths
6. **Performance**: Include performance tests for critical functions

## Troubleshooting

### Common Issues

1. **Import Errors**: Make sure the Python path is set correctly
2. **Mock Issues**: Verify that mocks are properly configured
3. **Database Errors**: Ensure MongoDB mocks are working
4. **Timeout Issues**: Increase timeout for slow tests

### Debug Commands
```bash
# Check test discovery
pytest --collect-only

# Run single test with debug
pytest tests/unit/test_compare_rallies.py::TestCompareRallies::test_compare_rallies_valid_inputs -v -s

# Check coverage
pytest tests/ --cov=app.AI.reactgg --cov-report=term-missing
```

## Contributing

When adding new tests:

1. Follow the existing naming conventions
2. Use appropriate fixtures from `conftest.py`
3. Add proper docstrings and comments
4. Include both positive and negative test cases
5. Update this README if adding new test categories

## Test Metrics

The test suite should maintain:
- **Coverage**: >90% code coverage
- **Performance**: Tests complete in <30 seconds
- **Reliability**: 100% pass rate in CI/CD
- **Maintainability**: Clear, readable test code


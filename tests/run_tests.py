#!/usr/bin/env python3
"""
Test runner script for the reactgg.py test suite.
"""
import sys
import os
import subprocess
import argparse
from pathlib import Path

def run_tests(test_type="all", verbose=False, coverage=False):
    """
    Run the test suite.
    
    Args:
        test_type: Type of tests to run ('unit', 'integration', 'all')
        verbose: Run tests in verbose mode
        coverage: Generate coverage report
    """
    
    # Get the project root directory
    project_root = Path(__file__).parent.parent
    test_dir = Path(__file__).parent
    
    # Build pytest command
    cmd = ["python", "-m", "pytest"]
    
    # Add test directory or specific test type
    if test_type == "unit":
        cmd.append(str(test_dir / "unit"))
    elif test_type == "integration":
        cmd.append(str(test_dir / "integration"))
    elif test_type == "main":
        cmd.append(str(test_dir / "integration" / "test_main_execution.py"))
    elif test_type == "e2e":
        cmd.append(str(test_dir / "integration" / "test_end_to_end.py"))
    elif test_type == "llm":
        cmd.append(str(test_dir / "unit" / "test_llm_agent_config.py"))
    else:  # all
        cmd.append(str(test_dir))
    
    # Add verbosity
    if verbose:
        cmd.append("-v")
    else:
        cmd.append("-q")
    
    # Add coverage if requested
    if coverage:
        cmd.extend(["--cov=app.AI.reactgg", "--cov-report=html", "--cov-report=term"])
    
    # Add other useful options
    cmd.extend([
        "--tb=short",  # Shorter traceback format
        "--strict-markers",  # Strict marker handling
        "--disable-warnings",  # Disable warnings for cleaner output
    ])
    
    print(f"Running tests: {' '.join(cmd)}")
    print(f"Project root: {project_root}")
    print(f"Test directory: {test_dir}")
    print("-" * 50)
    
    # Change to project root directory
    os.chdir(project_root)
    
    # Run the tests
    try:
        result = subprocess.run(cmd, check=False)
        return result.returncode
    except Exception as e:
        print(f"Error running tests: {e}")
        return 1

def main():
    """Main entry point for the test runner."""
    parser = argparse.ArgumentParser(description="Run tests for reactgg.py")
    parser.add_argument(
        "--type", 
        choices=["unit", "integration", "main", "e2e", "llm", "all"], 
        default="all",
        help="Type of tests to run"
    )
    parser.add_argument(
        "-v", "--verbose", 
        action="store_true",
        help="Run tests in verbose mode"
    )
    parser.add_argument(
        "--coverage", 
        action="store_true",
        help="Generate coverage report"
    )
    parser.add_argument(
        "--install-deps", 
        action="store_true",
        help="Install test dependencies"
    )
    
    args = parser.parse_args()
    
    # Install dependencies if requested
    if args.install_deps:
        print("Installing test dependencies...")
        try:
            subprocess.run([
                sys.executable, "-m", "pip", "install", 
                "pytest", "pytest-cov", "pytest-mock"
            ], check=True)
            print("Dependencies installed successfully!")
        except subprocess.CalledProcessError as e:
            print(f"Error installing dependencies: {e}")
            return 1
    
    # Run tests
    return run_tests(args.type, args.verbose, args.coverage)

if __name__ == "__main__":
    sys.exit(main())

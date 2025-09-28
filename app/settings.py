from dotenv import load_dotenv
import os

# Try to load .env.poc from the project root
dotenv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), '.env.poc')
load_dotenv(dotenv_path)

# Load environment variables from .env.poc
load_dotenv('.env.poc')

class Settings:
    # Gemini Model Configuration
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    APP_NAME: str = "Rally Analysis System"
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "poc")
    
    # Google Gemini API
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY")
    
    # LangSmith Configuration
    LANGSMITH_TRACING: str = os.getenv("LANGSMITH_TRACING", "true")
    LANGSMITH_ENDPOINT: str = os.getenv("LANGSMITH_ENDPOINT")
    LANGSMITH_API_KEY: str = os.getenv("LANGSMITH_API_KEY")
    LANGSMITH_PROJECT: str = "reactgg.py"
    
    # MongoDB Configuration
    MONGO_URL: str = os.getenv("MONGO_URL")
    MONGO_DB_NAME: str = "ViSAD"
    
    # AWS Configuration
    AWS_ACCESS_KEY_ID: str = os.getenv("AWS_ACCESS_KEY_ID")
    AWS_SECRET_ACCESS_KEY: str = os.getenv("AWS_SECRET_ACCESS_KEY")
    AWS_REGION: str = os.getenv("AWS_REGION")
    BUCKET_NAME: str = os.getenv("BUCKET_NAME")
    
    def validate(self):
        """Validate that all required environment variables are set"""
        required_vars = [
            "GOOGLE_API_KEY",
            "MONGO_URL", 
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_REGION",
            "BUCKET_NAME"
        ]
        
        missing_vars = []
        for var in required_vars:
            if not getattr(self, var):
                missing_vars.append(var)
        
        if missing_vars:
            raise ValueError(f"Missing required environment variables: {', '.join(missing_vars)}")
        
        print("✅ All environment variables loaded successfully!")

# Create settings instance
settings = Settings()

# Validate settings on import
try:
    settings.validate()
except ValueError as e:
    print(f"❌ Environment configuration error: {e}")
    print("Please check your .env.poc file contains all required variables.") 

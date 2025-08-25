# SmartJournal Backend

A comprehensive backend system for badminton match analysis using AI-powered rally data processing and intelligent query handling.

## 🏗️ Architecture

```
SmartJournalBackend/
├── app/
│   ├── routes/
│   │   └── api/
│   │       ├── bff_api.py          # Backend for Frontend API
│   │       ├── new_rallydata_api.py # Rally Data API
│   │       └── Search_llm_api.py   # Search API with Gemini AI
│   ├── AI/
│   │   └── reactgg.py              # Gemini AI Agent with custom tools
│   └── settings.py                 # Environment configuration
├── requirements.txt                # Python dependencies
├── .env.poc                       # Environment variables
└── README.md                      # This file
```

## 🚀 Features

### Core APIs
- **BFF API** (`bff_api.py`): Orchestrates requests between frontend and backend services
- **Rally Data API** (`new_rallydata_api.py`): Handles rally-specific data retrieval from AWS S3
- **Search API** (`Search_llm_api.py`): AI-powered query processing using Google Gemini

### AI Agent (`reactgg.py`)
- **Comprehensive Analysis Tools**: Match loss/win factor analysis, rally statistics, shot analysis
- **Custom MongoDB Tools**: Direct database queries for rally and shot data
- **Multi-video Support**: Analysis across multiple badminton match videos
- **Intelligent Query Processing**: Natural language understanding for badminton-specific queries

### Key Capabilities
- **Match Analysis**: Win/loss factor analysis with detailed statistics
- **Rally Statistics**: Duration, distance, hit counts, and performance metrics
- **Shot Analysis**: Shot type classification, zone performance, error analysis
- **Phase Analysis**: Match phase breakdown with win percentages
- **Comparative Analysis**: Rally comparisons and best/worst performance identification

## 🛠️ Setup

### Prerequisites
- Python 3.9+
- MongoDB Atlas cluster
- Google Gemini API key
- AWS S3 access (for rally data)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Visist-ai/SmartJournalBackend.git
   cd SmartJournalBackend
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment**
   - Copy `.env.poc` to `.env` (if needed)
   - Update environment variables in `app/settings.py`

### Environment Variables

Required environment variables (configure in `.env.poc`):
```env
MONGO_URL=mongodb+srv://username:password@cluster.mongodb.net/
GOOGLE_API_KEY=your_gemini_api_key
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com/
LANGSMITH_API_KEY=your_langsmith_key
AWS_ACCESS_KEY_ID=your_aws_access_key
AWS_SECRET_ACCESS_KEY=your_aws_secret_key
AWS_REGION=ap-south-1
BUCKET_NAME=your_s3_bucket
ENVIRONMENT=poc
```

## 🚀 Running the Services

### Start all services (recommended)
```bash
# Terminal 1: BFF API (Port 8002)
cd app/routes/api
python bff_api.py

# Terminal 2: Rally Data API (Port 8001)
cd app/routes/api
python new_rallydata_api.py

# Terminal 3: Search API (Port 8000)
cd app/routes/api
python Search_llm_api.py
```

### Individual service startup
```bash
# BFF API
python app/routes/api/bff_api.py

# Rally Data API
python app/routes/api/new_rallydata_api.py

# Search API
python app/routes/api/Search_llm_api.py
```

## 📊 API Endpoints

### BFF API (Port 8002)
- `GET /` - Health check
- `POST /analyze` - Main analysis endpoint

### Rally Data API (Port 8001)
- `GET /` - Health check
- `POST /rally` - Get rally data

### Search API (Port 8000)
- `GET /` - Health check
- `POST /search` - AI-powered search
- `POST /search-extended` - Extended search with multiple results

## 🤖 AI Agent Features

### Query Examples
- **Match Analysis**: "Why did player A lose the match in video1?"
- **Rally Statistics**: "What was the longest rally in video3?"
- **Shot Analysis**: "How many net shots were played by player B in video5?"
- **Zone Performance**: "Where did player A lose most points in video11?"
- **Phase Analysis**: "What was the win percentage in each phase in video28?"

### Analysis Tools
- `analyze_match_loss_factors` - Comprehensive loss analysis
- `analyze_match_win_factors` - Comprehensive win analysis
- `query_shot_data` - Shot type and zone analysis
- `get_match_phases_analysis` - Match phase breakdown
- `get_best_and_worst_rallies` - Performance extremes
- `get_rally_intensity_over_time` - Rally duration analysis

## 🔧 Configuration

### MongoDB Collections
- `rally_inference` - Rally-level match data
- `rally_details` - Shot-level detailed data

### Supported Video Formats
- Video files: video1, video3, video5, video11, video28
- Data format: JSON with rally and shot information

## 📝 Development

### Adding New Tools
1. Create tool function in `app/AI/reactgg.py`
2. Add to tools list
3. Update custom prompt with tool instructions
4. Test with sample queries

### API Development
- Follow FastAPI conventions
- Include proper error handling
- Add health check endpoints
- Document with docstrings

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is proprietary software developed by Visist AI.

## 🆘 Support

For support and questions:
- Create an issue in the repository
- Contact the development team
- Check the documentation

---

**SmartJournal Backend** - Intelligent badminton match analysis powered by AI 
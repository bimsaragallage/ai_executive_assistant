# AI Executive Assistant

## User Interface
![alt text](assets/Assistant_agent.png)

## miniIO buckets
![alt text](assets/miniIO_buckets.png)

## Overview
A hybrid retrieval AI assistant that intelligently orchestrates data retrieval from multiple sources (calendar, emails, tasks, notes) and generates contextual, explainable responses.  
Uses **LangGraph orchestration** with persistent **MinIO storage** for caching and logs.

## Key Features
- **Intent-based Orchestration**: Classifies user queries and generates a smart retrieval plan
- **Smart Caching**: Stores retrieved data and summarized results in MinIO to avoid redundant processing
- **Temporal Awareness**: Understands date contexts (today, next week, last month)
- **Sentiment & Context Analysis**: Derives insights from communication patterns and historical conversations
- **Multi-source RAG**: Combines structured (calendar, tasks) and unstructured (emails, notes) data
- **Explainable AI**: Shows reasoning trace, sources, and conversation context
- **Batched Logging**: Workflow logs collected and uploaded to MinIO

## Architecture

```
User Query → smart retrival plan → LangGraph Orchestrator → [Retrievers] → LLM Engine → Response

```

### Components
1. **Intent Layer**: Classifies query type (schedule, analytics, person analysis, etc.) and generates a retrieval plan
2. **Retrieval Layer**: Fetches data dynamically from multiple sources and caches raw results
3. **Filtering & Summarization Layer**: Filters irrelevant data and summarizes large datasets
4. **Reasoning Layer**: LLM-powered synthesis with reasoning trace and evidence
5. **Storage Layer**: MinIO-backed caching, conversation persistence, and log management
6. **Frontend**: Streamlit interface for interactive chat, session management, and visual insights

## Quick Start (Local Development)

### Prerequisites
- Python 3.10+
- 8GB RAM minimum
- MinIO instance credentials (local)
- API keys (Groq API key, LLM model credentials)

##  Project Structure

```
ai_executive_assistant
├── config
│   └── settings.py
├── data
│   ├── fake_data
│   ├── memory
│   └── retrieved_data
├── frontend
│   └── app.py
├── logs
├── scripts
│   ├── generate_fake_data.py
│   ├── migrate_logs_to_minio.py
│   └── migrate_to_minio.py
├── src
│   ├── core
│   │   └── orchestrator.py
│   ├── intent
│   │   └── classifier.py
│   ├── reasoning
│   │   └── llm_engine.py
│   └── storage
│       └── minio_storage.py
├── tests
│   └── test_orchestrator.py
├── .env.example
├── docker-compose.yml
├── dockerfile
├── README.md
└── requirements.txt

```

### Installation

```bash
# Clone repository
git clone <repo-url>
cd ai-executive-assistant

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Setup environment variables
cp .env.example .env
# Edit .env and add your API keys

# Initialize vector database
python scripts/migrate_to_minio.py
python scripts/migrate_logs_to_minio.py
```

### Run with Streamlit UI

```bash
streamlit run frontend/app.py
```

## Docker Deployment

```bash
# Build and run
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

## Testing

```bash
# Run specific test
pytest tests/test_orchestrator.py
```

## Configuration

Edit `config/settings.py` to adjust local system settings:

- **LLM Model Selection**: Choose between Groq, OpenAI, or local models
- **MinIO Settings**: Configure local S3-compatible storage for caching and logs
- **Cache Policies**: Define retrieval and reasoning cache expiration
- **Logging Level**: Control verbosity (info, debug, warning)
- **API Keys**: Loaded from `.env` (Groq, OpenAI, etc.)

### Environment Variables
| Variable | Description |
|-----------|-------------|
| `GROQ_API_KEY` | API key for Groq LLM processing |
| `LLM_MODEL` | Model name or endpoint (e.g. `llama-3.3-70b-versatile`) |
| `MINIO_ENDPOINT` | Local MinIO host (e.g. `localhost:9000`) |
| `MINIO_ACCESS_KEY` | MinIO access key |
| `MINIO_SECRET_KEY` | MinIO secret key |
| `MINIO_SECURE` | `True` for HTTPS, `False` for HTTP |
| `MINIO_BUCKET_CONVERSATIONS` | Bucket for storing chat conversation history |
| `MINIO_BUCKET_CACHE` | Bucket for retrieval and reasoning cache |
| `MINIO_BUCKET_DATA` | Bucket for source data (emails, notes, etc.) |
| `MINIO_BUCKET_LOGS` | Bucket for system and workflow logs |
| `ENABLE_CACHE` | Enables/disables local caching (`True`/`False`) |
| `ENVIRONMENT` | Runtime environment (`development`, `local`, `production`) |
| `LOG_LEVEL` | Logging verbosity (`INFO`, `DEBUG`, `WARNING`, etc.) |


## Current Architecture

### Local Development Architecture

```
User → Streamlit UI → LangGraph Orchestrator → Retrievers → LLM Engine → Response
```

- **Streamlit** for UI and visualization  
- **LangGraph Orchestrator** for workflow logic  
- **MinIO** for local caching, logs, and file persistence  
- **Config-driven modularity** for easy switching between local and production modes 

## Security

- **Never commit `.env` files** — they contain API keys and credentials.  
- **Use separate credentials for MinIO and LLM services** — avoid reusing passwords.  
- **Rotate API keys** regularly (e.g., `GROQ_API_KEY`, `MINIO_ACCESS_KEY`).  
- **Set `MINIO_SECURE=True`** if running over HTTPS or behind a reverse proxy.  
- **Limit access to MinIO console** — expose only to trusted local networks.  
- **DRY_RUN_MODE (future)** — will allow testing retrieval and orchestration flow without actual data writes.  

---

## Troubleshooting

### LLM Issues
- Verify that `GROQ_API_KEY` is valid and not rate-limited.  
- Check if the `LLM_MODEL` name matches available Groq or OpenAI models.  

### MinIO Issues
- Ensure MinIO is running locally (`http://localhost:9000`).  
- Verify buckets exist or let the system auto-create them:
  - `conversations`, `retrieval-cache`, `source-data`, `ai-assistant-logs`
- If uploads or cache saving fail, check network/firewall rules and bucket permissions.  
- Run the built-in MinIO health check from the orchestrator (`orch.storage.health_check()`).  

### Logs
- All run-time logs are stored in the MinIO bucket:  
  `ai-assistant-logs/orchestrator_run_<timestamp>.log`  

## Tips for Development

- Start with smaller test queries like:  

- Keep `ENABLE_CACHE=True` during testing to improve speed.  
- Use `ENABLE_CACHE=False` when developing retrieval logic to force fresh data fetches.  
- Review MinIO buckets regularly to understand how data, cache, and logs are organized.  
- Check the `retrieval-cache` bucket if responses seem outdated — clearing it resets cache.  
- Avoid large data uploads to MinIO during local runs — keep it lightweight.  

## Support & Issue Tracking

For issues or improvements:
- Open a **GitHub Issue** with detailed logs and environment details.  
- Review logs under:  
     ai-assistant-logs/
- Validate `.env` variables using:

```bash
python -m config.settings
````

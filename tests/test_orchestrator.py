import pytest
import asyncio
from src.core.orchestrator import LangGraphOrchestrator
from config.settings import settings

@pytest.mark.asyncio
async def test_orchestrator_response_structure():
    orchestrator = LangGraphOrchestrator(settings)
    
    # Run a sample query
    result = await orchestrator.process_query("What do I have today?")
    
    # Check that keys exist
    assert "response" in result, "Result should contain 'response'"
    assert "sources" in result, "Result should contain 'sources'"
    assert "reasoning" in result, "Result should contain 'reasoning'"
    
    # Optional: simple content checks
    assert isinstance(result["response"], str), "'response' should be a string"
    assert isinstance(result["sources"], list), "'sources' should be a list"
    assert isinstance(result["reasoning"], list), "'reasoning' should be a list"
    
    # Optional: make sure there is some content
    assert len(result["response"]) > 0, "'response' should not be empty"
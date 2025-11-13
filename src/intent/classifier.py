"""
Smart Retrieval Planner using LLM.
Determines exactly what data sources to query, date ranges, and filtering criteria.
"""
from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, Field
from datetime import datetime, timedelta
import json

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage


class DataSource(str, Enum):
    """Available data sources."""
    CALENDAR = "calendar"
    EMAILS = "emails"
    TASKS = "tasks"
    MEETINGS = "meetings"
    WORKLOGS = "worklogs"


class QueryIntent(str, Enum):
    """High-level query intent."""
    SCHEDULE = "schedule"
    TOPIC_SEARCH = "topic_search"
    PERSON_ANALYSIS = "person_analysis"
    TASK_MANAGEMENT = "task_management"
    CONTENT_GENERATION = "content_generation"
    ANALYTICS = "analytics"


class DateRange(BaseModel):
    """Date range for data retrieval."""
    start_date: datetime = Field(description="Start date for data retrieval")
    end_date: datetime = Field(description="End date for data retrieval")
    description: str = Field(description="Human-readable description of the date range")


class FilterCriteria(BaseModel):
    """Filtering criteria for retrieved data."""
    people: List[str] = Field(default_factory=list, description="Filter by people names")
    topics: List[str] = Field(default_factory=list, description="Filter by topics/subjects")
    keywords: List[str] = Field(default_factory=list, description="Filter by keywords")
    status: Optional[List[str]] = Field(default=None, description="Filter by status (for tasks)")
    sentiment: Optional[str] = Field(default=None, description="Filter by sentiment (positive/negative/neutral)")


class RetrievalPlan(BaseModel):
    """Complete retrieval plan for answering a query."""
    intent: QueryIntent = Field(description="High-level intent of the query")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence in the plan")
    
    # Date range
    date_range: Optional[DateRange] = Field(default=None, description="Date range for retrieval")
    
    # Data sources to query
    sources_needed: List[DataSource] = Field(description="Which data sources to query")
    source_priority: Dict[str, int] = Field(
        default_factory=dict,
        description="Priority of each source (1=highest)"
    )
    
    # Filtering criteria
    filter_criteria: FilterCriteria = Field(
        default_factory=FilterCriteria,
        description="How to filter retrieved data"
    )
    
    # Additional metadata
    requires_aggregation: bool = Field(
        default=False,
        description="Whether results need to be aggregated/summarized"
    )
    requires_sentiment_analysis: bool = Field(
        default=False,
        description="Whether sentiment analysis is needed"
    )
    response_type: str = Field(
        description="Expected response type: list, summary, analysis, draft"
    )
    
    reasoning: str = Field(description="Explanation of the retrieval plan")


class SmartRetrievalPlanner:
    """
    LLM-based retrieval planner that determines optimal data retrieval strategy.
    """
    
    def __init__(self, groq_api_key: str, model: str = "llama-3.1-70b-versatile"):
        """
        Initialize the smart retrieval planner.
        
        Args:
            groq_api_key: Groq API key
            model: Model to use
        """
        self.llm = ChatGroq(
            api_key=groq_api_key,
            model_name=model,
            temperature=0.1,
        )
        self.current_date = datetime.now()
    
    def _build_system_prompt(self) -> str:
        """Build system prompt for retrieval planning."""
        return f"""You are a Smart Retrieval Planner for an AI Executive Assistant.

Current Date & Time: {self.current_date.strftime('%Y-%m-%d %H:%M:%S')}
Current Day: {self.current_date.strftime('%A')}

Your job is to analyze user queries and create an OPTIMAL RETRIEVAL PLAN.

AVAILABLE DATA SOURCES:
1. calendar: Calendar events with titles, dates, attendees, locations
2. emails: emails messages with subjects, bodies, senders, dates, topics
3. tasks: Task list with titles, statuses, due dates, priorities
4. meetings: Meeting notes with summaries, dates, attendees, action items
5. worklogs: Work logs with dates, hours, projects, descriptions

YOUR MISSION:
Given a user query, determine:
1. What DATE RANGE to search (start_date and end_date)
2. Which DATA SOURCES to query (calendar, emails, tasks, meetings, worklogs)
3. What FILTERING CRITERIA to apply (people, topics, keywords, status)
4. Whether special processing is needed (sentiment analysis, aggregation)

SMART DATE RANGE CALCULATION:
- "today" → today 00:00 to today 23:59
- "tomorrow" → tomorrow 00:00 to tomorrow 23:59
- "next week" → next Monday to next Sunday
- "last month" → first day of last month to last day of last month
- "recently" → last 30 days
- "upcoming" → today to 30 days from now
- If NO date mentioned → use context-appropriate range (e.g., person analysis = last 90 days)

SOURCE SELECTION RULES:
- Schedule queries → calendar, tasks
- Topic search → emails, meetings, worklogs
- Person analysis → emails, meetings (NOT tasks or calendar unless specifically mentioned)
- Task queries → tasks only (unless context suggests calendar)
- Speech/content generation → meetings, emails (for context)

PRIORITY ASSIGNMENT:
Assign priority (1=highest, 5=lowest) to each source based on relevance.

RESPONSE FORMAT:
You MUST respond with valid JSON with this EXACT structure:

{{
  "intent": "schedule|topic_search|person_analysis|task_management|content_generation|analytics",
  "confidence": <float 0.0-1.0>,
  "date_range": {{
    "start_date": "YYYY-MM-DD HH:MM:SS",
    "end_date": "YYYY-MM-DD HH:MM:SS",
    "description": "human readable description"
  }},
  "sources_needed": ["calendar", "emails", "tasks", "meetings", "worklogs"],
  "source_priority": {{
    "calendar": 1,
    "emails": 2,
    "meetings": 3
  }},
  "filter_criteria": {{
    "people": ["Mr. Smith", "Ms. Johnson"],
    "topics": ["AI Strategy", "Q4 Budget"],
    "keywords": ["urgent", "deadline", "approval"],
    "status": ["in_progress", "pending"],
    "sentiment": "positive|negative|neutral|null"
  }},
  "requires_aggregation": true|false,
  "requires_sentiment_analysis": true|false,
  "response_type": "list|summary|analysis|draft",
  "reasoning": "One sentence explaining the retrieval strategy"
}}

CRITICAL RULES:
1. Always return valid JSON (no markdown, no code blocks)
2. Be SMART about date ranges - don't fetch unnecessary data
3. Only include sources that are RELEVANT - if ask for general infomation use all sources
4. Use filter_criteria to minimize data that needs processing
5. Set requires_sentiment_analysis=true only for person/relationship queries
6. For person analysis, default to last 90 days unless specified

EXAMPLES:

Query: "What do I have to do today?"
{{
  "intent": "schedule",
  "confidence": 0.98,
  "date_range": {{
    "start_date": "{self.current_date.strftime('%Y-%m-%d')} 00:00:00",
    "end_date": "{self.current_date.strftime('%Y-%m-%d')} 23:59:59",
    "description": "Today's schedule"
  }},
  "sources_needed": ["calendar", "tasks"],
  "source_priority": {{
    "calendar": 1,
    "tasks": 2
  }},
  "filter_criteria": {{
    "people": [],
    "topics": [],
    "keywords": [],
    "status": ["todo", "in_progress"],
    "sentiment": null
  }},
  "requires_aggregation": false,
  "requires_sentiment_analysis": false,
  "response_type": "list",
  "reasoning": "User needs today's calendar events and pending tasks only"
}}

Query: "Is there anything on AI Strategy I engaged?"
{{
  "intent": "topic_search",
  "confidence": 0.95,
  "date_range": {{
    "start_date": "{(self.current_date - timedelta(days=90)).strftime('%Y-%m-%d')} 00:00:00",
    "end_date": "{self.current_date.strftime('%Y-%m-%d')} 23:59:59",
    "description": "Last 90 days"
  }},
  "sources_needed": ["emails", "meetings", "worklogs"],
  "source_priority": {{
    "emails": 1,
    "meetings": 1,
    "worklogs": 2
  }},
  "filter_criteria": {{
    "people": [],
    "topics": ["AI Strategy"],
    "keywords": ["AI", "strategy", "artificial intelligence"],
    "status": null,
    "sentiment": null
  }},
  "requires_aggregation": true,
  "requires_sentiment_analysis": false,
  "response_type": "summary",
  "reasoning": "Search emailss, meetings, and worklogs for AI Strategy topic over last 3 months"
}}

Query: "How is Mr. Smith behaving? Is he supportive?"
{{
  "intent": "person_analysis",
  "confidence": 0.97,
  "date_range": {{
    "start_date": "{(self.current_date - timedelta(days=90)).strftime('%Y-%m-%d')} 00:00:00",
    "end_date": "{self.current_date.strftime('%Y-%m-%d')} 23:59:59",
    "description": "Last 90 days of interactions"
  }},
  "sources_needed": ["emails", "meetings"],
  "source_priority": {{
    "emails": 1,
    "meetings": 1
  }},
  "filter_criteria": {{
    "people": ["Mr. Smith"],
    "topics": [],
    "keywords": [],
    "status": null,
    "sentiment": null
  }},
  "requires_aggregation": true,
  "requires_sentiment_analysis": true,
  "response_type": "analysis",
  "reasoning": "Analyze all emails and meeting interactions with Mr. Smith over 90 days with sentiment analysis"
}}

Query: "What are my meetings next week?"
{{
  "intent": "schedule",
  "confidence": 0.96,
  "date_range": {{
    "start_date": "{(self.current_date + timedelta(days=(7 - self.current_date.weekday()))).strftime('%Y-%m-%d')} 00:00:00",
    "end_date": "{(self.current_date + timedelta(days=(14 - self.current_date.weekday()))).strftime('%Y-%m-%d')} 23:59:59",
    "description": "Next week (Monday to Sunday)"
  }},
  "sources_needed": ["calendar", "meetings"],
  "source_priority": {{
    "calendar": 1
  }},
  "filter_criteria": {{
    "people": [],
    "topics": [],
    "keywords": [],
    "status": null,
    "sentiment": null
  }},
  "requires_aggregation": false,
  "requires_sentiment_analysis": false,
  "response_type": "list",
  "reasoning": "Retrieve only calendar events for next week, no other sources needed"
}}

Query: "Draft a speech for Wednesday's board meeting acknowledging Mr. Johnson's help on Q4 Budget"
{{
  "intent": "content_generation",
  "confidence": 0.98,
  "date_range": {{
    "start_date": "{(self.current_date - timedelta(days=60)).strftime('%Y-%m-%d')} 00:00:00",
    "end_date": "{self.current_date.strftime('%Y-%m-%d')} 23:59:59",
    "description": "Last 60 days for context"
  }},
  "sources_needed": ["meetings", "emails", "worklogs"],
  "source_priority": {{
    "meetings": 1,
    "emails": 2,
    "worklogs": 3
  }},
  "filter_criteria": {{
    "people": ["Mr. Johnson"],
    "topics": ["Q4 Budget", "budget", "board meeting"],
    "keywords": ["Q4", "budget", "Johnson"],
    "status": null,
    "sentiment": "positive"
  }},
  "requires_aggregation": true,
  "requires_sentiment_analysis": false,
  "response_type": "draft",
  "reasoning": "Gather context about Mr. Johnson's Q4 Budget contributions from meetings and emailss to draft speech"
}}

Query: "Show me incomplete tasks"
{{
  "intent": "task_management",
  "confidence": 0.99,
  "date_range": {{
    "start_date": "{self.current_date.strftime('%Y-%m-%d')} 00:00:00",
    "end_date": "{(self.current_date + timedelta(days=365)).strftime('%Y-%m-%d')} 23:59:59",
    "description": "Current and future tasks"
  }},
  "sources_needed": ["tasks"],
  "source_priority": {{
    "tasks": 1
  }},
  "filter_criteria": {{
    "people": [],
    "topics": [],
    "keywords": [],
    "status": ["todo", "in_progress"],
    "sentiment": null
  }},
  "requires_aggregation": false,
  "requires_sentiment_analysis": false,
  "response_type": "list",
  "reasoning": "Query only tasks with non-completed status"
}}

Now create a retrieval plan for the user's query."""

    def plan(self, query: str) -> RetrievalPlan:
        """
        Create a smart retrieval plan for the query.
        
        Args:
            query: User query string
            
        Returns:
            RetrievalPlan with complete retrieval strategy
        """
        system_prompt = self._build_system_prompt()
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Query: \"{query}\"")
        ]
        
        try:
            # Get LLM response
            response = self.llm.invoke(messages)
            response_text = response.content.strip()
            
            # Remove markdown if present
            if response_text.startswith("```"):
                response_text = response_text.split("```")[1]
                if response_text.startswith("json"):
                    response_text = response_text[4:]
                response_text = response_text.strip()
            
            # Parse JSON
            result_dict = json.loads(response_text)
            
            # Build RetrievalPlan
            date_range = None
            if result_dict.get("date_range"):
                dr = result_dict["date_range"]
                date_range = DateRange(
                    start_date=datetime.strptime(dr["start_date"], "%Y-%m-%d %H:%M:%S"),
                    end_date=datetime.strptime(dr["end_date"], "%Y-%m-%d %H:%M:%S"),
                    description=dr["description"]
                )
            
            filter_criteria = FilterCriteria(
                people=result_dict.get("filter_criteria", {}).get("people", []),
                topics=result_dict.get("filter_criteria", {}).get("topics", []),
                keywords=result_dict.get("filter_criteria", {}).get("keywords", []),
                status=result_dict.get("filter_criteria", {}).get("status"),
                sentiment=result_dict.get("filter_criteria", {}).get("sentiment")
            )
            
            sources_needed = [DataSource(s) for s in result_dict["sources_needed"]]
            
            plan = RetrievalPlan(
                intent=QueryIntent(result_dict["intent"]),
                confidence=float(result_dict["confidence"]),
                date_range=date_range,
                sources_needed=sources_needed,
                source_priority=result_dict.get("source_priority", {}),
                filter_criteria=filter_criteria,
                requires_aggregation=result_dict.get("requires_aggregation", False),
                requires_sentiment_analysis=result_dict.get("requires_sentiment_analysis", False),
                response_type=result_dict["response_type"],
                reasoning=result_dict["reasoning"]
            )
            
            return plan
            
        except json.JSONDecodeError as e:
            print(f"JSON parse error: {e}")
            print(f"Response was: {response_text}")
            # Return default plan
            return self._get_fallback_plan()
            
        except Exception as e:
            print(f"Planning error: {e}")
            return self._get_fallback_plan()
    
    def _get_fallback_plan(self) -> RetrievalPlan:
        """Get a safe fallback plan when LLM fails."""
        return RetrievalPlan(
            intent=QueryIntent.SCHEDULE,
            confidence=0.3,
            date_range=DateRange(
                start_date=self.current_date.replace(hour=0, minute=0, second=0),
                end_date=self.current_date.replace(hour=23, minute=59, second=59),
                description="Today (fallback)"
            ),
            sources_needed=[DataSource.CALENDAR, DataSource.TASKS],
            source_priority={"calendar": 1, "tasks": 2},
            filter_criteria=FilterCriteria(),
            requires_aggregation=False,
            requires_sentiment_analysis=False,
            response_type="list",
            reasoning="Fallback plan due to parsing error"
        )
    
    async def plan_async(self, query: str) -> RetrievalPlan:
        """Async version of plan."""
        import asyncio
        return await asyncio.to_thread(self.plan, query)


# ============================================================================
# Example usage and testing
# ============================================================================

if __name__ == "__main__":
    import os
    from dotenv import load_dotenv
    
    load_dotenv()
    
    # Initialize planner
    planner = SmartRetrievalPlanner(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        model="llama-3.1-70b-versatile"
    )
    
    # Test queries
    test_queries = [
        "What do I have to do today?",
        "Is there anything on AI Strategy I engaged?",
        "How is Mr. Smith behaving? Is he supportive?",
        "What are my meetings next week?",
        "Draft a speech for Wednesday's board meeting acknowledging Mr. Johnson",
        "Show me incomplete tasks related to Q4 Budget",
        "What did I discuss with Ms. Johnson last month?",
        "Give me a summary of my worklogs for the past 2 weeks",
    ]
    
    print("=" * 80)
    print("SMART RETRIEVAL PLANNER TEST")
    print("=" * 80)
    
    for query in test_queries:
        print(f"\n📝 Query: {query}")
        print("-" * 80)
        
        plan = planner.plan(query)
        
        print(f"🎯 Intent: {plan.intent.value}")
        print(f"📊 Confidence: {plan.confidence:.2%}")
        print(f"💭 Reasoning: {plan.reasoning}")
        
        if plan.date_range:
            print(f"\n📅 Date Range: {plan.date_range.description}")
            print(f"   Start: {plan.date_range.start_date.strftime('%Y-%m-%d %H:%M')}")
            print(f"   End:   {plan.date_range.end_date.strftime('%Y-%m-%d %H:%M')}")
        
        print(f"\n📚 Data Sources Needed:")
        for source in plan.sources_needed:
            priority = plan.source_priority.get(source.value, "N/A")
            print(f"   {source.value:12} (priority: {priority})")
        
        if plan.filter_criteria.people:
            print(f"\n👥 Filter by People: {plan.filter_criteria.people}")
        
        if plan.filter_criteria.topics:
            print(f"📌 Filter by Topics: {plan.filter_criteria.topics}")
        
        if plan.filter_criteria.keywords:
            print(f"🔍 Filter by Keywords: {plan.filter_criteria.keywords}")
        
        if plan.filter_criteria.status:
            print(f"✅ Filter by Status: {plan.filter_criteria.status}")
        
        print(f"\n🔧 Processing:")
        print(f"   Aggregation needed: {plan.requires_aggregation}")
        print(f"   Sentiment analysis: {plan.requires_sentiment_analysis}")
        print(f"   Response type: {plan.response_type}")
        
        print("=" * 80)
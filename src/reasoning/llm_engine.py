"""
LLM Engine for generating final responses with context.
Handles different response types: lists, summaries, analysis, drafts.
"""
from typing import Dict, List, Any
from datetime import datetime
import json

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage


class LLMEngine:
    """
    LLM-powered reasoning engine for generating contextual responses.
    """
    
    def __init__(self, config):
        """
        Initialize LLM engine.
        
        Args:
            config: Settings configuration
        """
        self.llm = ChatGroq(
            api_key=config.groq_api_key,
            model_name=config.llm_model,
            temperature=0.7,  # Higher temperature for natural responses
        )
        self.current_date = datetime.now()
    
    async def generate_response(
        self,
        query: str,
        plan: Any,  # RetrievalPlan object
        context_data: Dict[str, List[Dict]],
        reasoning_trace: List[str]
    ) -> Dict[str, Any]:
        """
        Generate final response based on query, plan, and retrieved data.
        
        Args:
            query: Original user query
            plan: Retrieval plan with intent and metadata
            context_data: Filtered/summarized data from sources
            reasoning_trace: Reasoning trace for logging
            
        Returns:
            Dict with response text and source attributions
        """
        
        # Build system prompt based on response type
        system_prompt = self._build_system_prompt(plan.response_type, plan.intent.value)
        
        # Build context from data
        context_text = self._build_context(context_data, plan)
        
        # Build user prompt
        user_prompt = self._build_user_prompt(query, plan, context_text)
        
        # Generate response
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
        
        response = self.llm.invoke(messages)
        response_text = response.content.strip()
        
        # Extract sources
        sources = self._extract_sources(context_data)
        
        return {
            "response": response_text,
            "sources": sources
        }
    
    def _build_system_prompt(self, response_type: str, intent: str) -> str:
        """Build system prompt based on response type and intent."""
        
        base_prompt = f"""You are an intelligent AI Executive Assistant helping a busy professional.

Current Date: {self.current_date.strftime('%Y-%m-%d %A')}

Your role is to provide clear, concise, and actionable responses based on the user's data.

"""
        
        type_prompts = {
            "list": """RESPONSE FORMAT: List
Provide a clear, organized list of items. Use bullet points or numbered lists.
Include key details like dates, times, people, and brief descriptions.
Keep each item concise (1-2 lines).
Sort by relevance or chronological order.""",
            
            "summary": """RESPONSE FORMAT: Summary
Provide a comprehensive summary that synthesizes information across sources.
Highlight key themes, patterns, and important details.
Group related information together.
Use clear paragraphs (not just lists).""",
            
            "analysis": """RESPONSE FORMAT: Analysis
Provide thoughtful analysis with insights and patterns.
Include:
- Overview of findings
- Key patterns or trends
- Specific examples as evidence
- Clear conclusion or recommendation
Use professional yet conversational tone.""",
            
            "draft": """RESPONSE FORMAT: Draft Content
Create well-written, professional content (speech, email, etc.).
Structure with:
- Appropriate opening
- Well-organized body with key points
- Strong closing
Match the tone to the context (formal for board meetings, friendly for team).
"""
        }
        
        intent_guidance = {
            "schedule": "\nFocus on: Times, locations, attendees, and what needs to be done.",
            "person_analysis": "\nFocus on: Communication patterns, tone, frequency, and relationship indicators.",
            "topic_search": "\nFocus on: When and where the topic was discussed, key decisions, and outcomes.",
            "task_management": "\nFocus on: Status, deadlines, priorities, and next actions.",
            "content_generation": "\nFocus on: Context from past interactions and achievements to inform the content.",
        }
        
        return (
            base_prompt + 
            type_prompts.get(response_type, type_prompts["summary"]) +
            intent_guidance.get(intent, "")
        )
    
    def _build_context(self, data: Dict[str, List[Dict]], plan: Any) -> str:
        """Build formatted context string from data."""
        
        if not data or all(not items for items in data.values()):
            return "No relevant data found for the specified criteria."
        
        context_parts = []
        
        # Sort sources by priority
        sorted_sources = sorted(
            data.keys(),
            key=lambda s: plan.source_priority.get(s, 999)
        )
        
        for source in sorted_sources:
            items = data.get(source, [])
            if not items:
                continue
            
            context_parts.append(f"\n{'='*60}")
            context_parts.append(f"SOURCE: {source.upper()}")
            context_parts.append(f"{'='*60}")
            
            # Format items based on source type
            formatted_items = self._format_items(source, items)
            context_parts.append(formatted_items)
        
        return "\n".join(context_parts)
    
    def _format_items(self, source: str, items: List[Dict]) -> str:
        """Format items for display based on source type."""
        
        if source == "calendar":
            return self._format_calendar(items)
        elif source == "email":
            return self._format_emails(items)
        elif source == "tasks":
            return self._format_tasks(items)
        elif source == "meetings":
            return self._format_meetings(items)
        elif source == "worklogs":
            return self._format_worklogs(items)
        else:
            # Generic formatting
            return json.dumps(items[:10], indent=2)
    
    def _format_calendar(self, items: List[Dict]) -> str:
        """Format calendar events."""
        lines = []
        for item in items[:20]:  # Limit to 20 items
            start = item.get("start", "Unknown time")
            try:
                dt = datetime.fromisoformat(start.replace('Z', '+00:00'))
                time_str = dt.strftime("%Y-%m-%d %H:%M")
            except:
                time_str = start
            
            title = item.get("title", "No title")
            attendees = item.get("attendees", [])
            location = item.get("location", "")
            
            lines.append(f"\n📅 {time_str}")
            lines.append(f"   Title: {title}")
            if attendees:
                lines.append(f"   Attendees: {', '.join(attendees)}")
            if location:
                lines.append(f"   Location: {location}")
        
        return "\n".join(lines)
    
    def _format_emails(self, items: List[Dict]) -> str:
        """Format email messages."""
        lines = []
        for item in items[:15]:  # Limit to 15 items
            date = item.get("date", "Unknown date")
            try:
                dt = datetime.fromisoformat(date.replace('Z', '+00:00'))
                date_str = dt.strftime("%Y-%m-%d")
            except:
                date_str = date
            
            from_addr = item.get("from", "Unknown sender")
            subject = item.get("subject", "No subject")
            body = item.get("body", "")
            
            # Truncate body if too long
            if len(body) > 200:
                body = body[:200] + "..."
            
            lines.append(f"\n📧 {date_str} | From: {from_addr}")
            lines.append(f"   Subject: {subject}")
            lines.append(f"   Preview: {body}")
        
        return "\n".join(lines)
    
    def _format_tasks(self, items: List[Dict]) -> str:
        """Format tasks."""
        lines = []
        for item in items[:20]:
            title = item.get("title", "No title")
            status = item.get("status", "unknown")
            due_date = item.get("due_date", "No due date")
            
            try:
                dt = datetime.fromisoformat(due_date.replace('Z', '+00:00'))
                due_str = dt.strftime("%Y-%m-%d")
            except:
                due_str = due_date
            
            status_emoji = {
                "completed": "✅",
                "in_progress": "🔄",
                "todo": "📋"
            }.get(status, "❓")
            
            lines.append(f"\n{status_emoji} {title}")
            lines.append(f"   Status: {status} | Due: {due_str}")
        
        return "\n".join(lines)
    
    def _format_meetings(self, items: List[Dict]) -> str:
        """Format meeting notes."""
        lines = []
        for item in items[:15]:
            date = item.get("date", "Unknown date")
            try:
                dt = datetime.fromisoformat(date.replace('Z', '+00:00'))
                date_str = dt.strftime("%Y-%m-%d")
            except:
                date_str = date
            
            title = item.get("meeting_title", "No title")
            summary = item.get("summary", "")
            attendees = item.get("attendees", [])
            
            if len(summary) > 200:
                summary = summary[:200] + "..."
            
            lines.append(f"\n🤝 {date_str} | {title}")
            if attendees:
                lines.append(f"   Attendees: {', '.join(attendees)}")
            lines.append(f"   Summary: {summary}")
        
        return "\n".join(lines)
    
    def _format_worklogs(self, items: List[Dict]) -> str:
        """Format work logs."""
        lines = []
        for item in items[:20]:
            date = item.get("date", "Unknown date")
            try:
                dt = datetime.fromisoformat(date.replace('Z', '+00:00'))
                date_str = dt.strftime("%Y-%m-%d")
            except:
                date_str = date
            
            project = item.get("project", "Unknown project")
            hours = item.get("hours", 0)
            description = item.get("description", "")
            
            if len(description) > 150:
                description = description[:150] + "..."
            
            lines.append(f"\n⏱️  {date_str} | {project} ({hours}h)")
            lines.append(f"   {description}")
        
        return "\n".join(lines)
    
    def _build_user_prompt(self, query: str, plan: Any, context: str) -> str:
        """Build the user prompt with query and context."""
        
        prompt = f"""USER QUERY: "{query}"

CONTEXT FROM YOUR DATA:
{context}

INSTRUCTIONS:
1. Answer the user's question based ONLY on the context provided above
2. Be specific and cite relevant details (dates, people, titles)
3. If information is insufficient, say so clearly
4. Organize your response clearly and professionally
5. Always reference sources when making claims

IMPORTANT:
- Today's date is {self.current_date.strftime('%Y-%m-%d %A')}
- Use this for relative date calculations (e.g., "tomorrow", "last week")

Generate your response now:"""
        
        return prompt
    
    def _extract_sources(self, data: Dict[str, List[Dict]]) -> List[str]:
        """Extract source attributions from data."""
        sources = []
        
        for source, items in data.items():
            if items:
                count = len(items)
                sources.append(f"{source}: {count} item{'s' if count != 1 else ''}")
        
        return sources if sources else ["No data sources"]


# ============================================================================
# Example usage
# ============================================================================

if __name__ == "__main__":
    import asyncio
    import os
    from dotenv import load_dotenv
    from config.settings import settings
    
    load_dotenv()
    
    async def test_llm_engine():
        """Test the LLM engine."""
        
        engine = LLMEngine(settings)
        
        # Mock data
        context_data = {
            "calendar": [
                {
                    "title": "Board Meeting",
                    "start": "2025-11-11T10:00:00",
                    "attendees": ["Mr. Smith", "Ms. Johnson"],
                    "location": "Conference Room A"
                },
                {
                    "title": "Team Sync",
                    "start": "2025-11-11T14:00:00",
                    "attendees": ["Team"],
                    "location": "Zoom"
                }
            ],
            "tasks": [
                {
                    "title": "Review Q4 Budget",
                    "status": "in_progress",
                    "due_date": "2025-11-11T17:00:00"
                }
            ]
        }
        
        # Mock plan
        class MockPlan:
            response_type = "list"
            intent = type('obj', (object,), {'value': 'schedule'})
            source_priority = {"calendar": 1, "tasks": 2}
        
        result = await engine.generate_response(
            query="What do I have to do today?",
            plan=MockPlan(),
            context_data=context_data,
            reasoning_trace=[]
        )
        
        print("RESPONSE:")
        print(result["response"])
        print("\nSOURCES:")
        print(result["sources"])
    
    asyncio.run(test_llm_engine())
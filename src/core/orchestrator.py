"""
Main Orchestrator with MinIO Integration + Batched Logging
Flow: Plan → Check Cache → Retrieve → Filter → Summarize → Generate Response → Upload Logs
"""
from langgraph.graph import StateGraph
from typing import TypedDict, Dict, List, Any
from datetime import datetime
import json, hashlib, asyncio
from pathlib import Path
from loguru import logger

# Imports
from src.intent.classifier import SmartRetrievalPlanner, RetrievalPlan, DataSource
from src.reasoning.llm_engine import LLMEngine
from src.storage.minio_storage import MinIOStorageManager
from config.settings import settings


class AgentState(TypedDict):
    """Holds the evolving state across LangGraph nodes."""
    query: str
    plan: RetrievalPlan
    raw_data: Dict[str, List[Dict]]
    filtered_data: Dict[str, List[Dict]]
    summarized_data: Dict[str, List[Dict]]
    response: str
    sources: list
    reasoning_trace: List[str]
    cache_key: str
    start_time: datetime


class LangGraphOrchestrator:
    """Main orchestration engine using LangGraph + MinIO (with batched logs)."""

    def __init__(self, config=settings):
        self.config = config
        self.planner = SmartRetrievalPlanner(
            groq_api_key=config.groq_api_key,
            model=config.llm_model
        )
        self.llm_engine = LLMEngine(config)
        self.storage = MinIOStorageManager(config)

        self.summarization_threshold = 50
        self.max_context_items = 30
        self.log_buffer: List[str] = []  # collect logs for this session

        self.graph = self._build_graph()

    def _log(self, message: str):
        """Store logs in memory and print to console."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        formatted = f"{timestamp} | {message}"
        self.log_buffer.append(formatted)
        logger.info(message)

    def _upload_logs(self):
        """Upload the collected logs to MinIO."""
        if not self.log_buffer:
            return

        timestamp = datetime.utcnow().strftime("%Y-%m-%d_%H-%M-%S")
        key = f"logs/orchestrator_run_{timestamp}.log"
        content = "\n".join(self.log_buffer)
        try:
            self.storage.upload_object(key, content.encode())
            logger.info(f"📤 Logs uploaded to MinIO → {key}")
        except Exception as e:
            logger.error(f"⚠️ Failed to upload logs to MinIO: {e}")

    # ============================================================
    # LangGraph workflow
    # ============================================================

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("plan", self._plan)
        workflow.add_node("check_cache", self._check_cache)
        workflow.add_node("retrieve", self._retrieve)
        workflow.add_node("filter", self._filter)
        workflow.add_node("summarize", self._summarize)
        workflow.add_node("generate_response", self._generate_response)

        workflow.set_entry_point("plan")
        workflow.add_edge("plan", "check_cache")
        workflow.add_conditional_edges(
            "check_cache",
            self._should_retrieve,
            {"cached": "filter", "fetch": "retrieve"}
        )
        workflow.add_edge("retrieve", "filter")
        workflow.add_edge("filter", "summarize")
        workflow.add_edge("summarize", "generate_response")
        workflow.set_finish_point("generate_response")
        return workflow.compile()

    # ============================================================
    # Node Implementations
    # ============================================================

    def _plan(self, state: AgentState) -> AgentState:
        self._log("🎯 Creating smart retrieval plan...")
        plan = self.planner.plan(state["query"])
        state["plan"] = plan
        self._log(f"📋 Plan: {plan.reasoning} ({plan.confidence:.0%})")
        state["cache_key"] = self._generate_cache_key(plan)
        return state

    def _check_cache(self, state: AgentState) -> AgentState:
        self._log("🔍 Checking MinIO cache...")
        cached_data = self.storage.load_cache(state["cache_key"])
        if cached_data:
            state["raw_data"] = cached_data
            self._log("✅ Cache hit — using cached data")
        else:
            self._log("❌ Cache miss — will retrieve new data")
        return state

    def _should_retrieve(self, state: AgentState) -> str:
        return "cached" if "raw_data" in state and state["raw_data"] else "fetch"

    async def _retrieve(self, state: AgentState) -> AgentState:
        self._log("📡 Retrieving data from MinIO sources...")
        plan = state["plan"]
        raw_data = {}

        for source in plan.sources_needed:
            source_data = self.storage.load_data_source(source.value)
            raw_data[source.value] = source_data if source_data else []
            self._log(f"   ↳ Retrieved {len(raw_data[source.value])} items from {source.value}")

        state["raw_data"] = raw_data
        self.storage.save_cache(state["cache_key"], raw_data)
        self._log("💾 Cached retrieved data in MinIO")
        return state

    def _filter(self, state: AgentState) -> AgentState:
        self._log("🧹 Filtering retrieved data...")
        raw_data = state["raw_data"]
        filtered = {src: items for src, items in raw_data.items() if items}
        total = sum(len(v) for v in filtered.values())
        self._log(f"✅ Filtered down to {total} items")
        state["filtered_data"] = filtered
        return state

    async def _summarize(self, state: AgentState) -> AgentState:
        self._log("🧠 Summarizing data if needed...")
        filtered = state["filtered_data"]
        total_items = sum(len(v) for v in filtered.values())

        if total_items <= self.summarization_threshold:
            state["summarized_data"] = filtered
            self._log("✅ No summarization needed")
            return state

        summarized = {
            src: [{"summary": f"Summary of {len(items)} {src} items"}]
            for src, items in filtered.items()
        }
        state["summarized_data"] = summarized
        self._log(f"🧾 Summarized large dataset ({total_items} items)")
        return state

    async def _generate_response(self, state: AgentState) -> AgentState:
        self._log("🤖 Generating final LLM response...")
        context = state["summarized_data"]

        response = await self.llm_engine.generate_response(
            query=state["query"],
            plan=state["plan"],
            context_data=context,
            reasoning_trace=state["reasoning_trace"]
        )

        state["response"] = response["response"]
        state["sources"] = response["sources"]

        elapsed = (datetime.now() - state["start_time"]).total_seconds()
        self._log(f"⏱️ Done in {elapsed:.2f}s")
        return state

    # ============================================================
    # Utilities
    # ============================================================

    def _generate_cache_key(self, plan: RetrievalPlan) -> str:
        key_data = json.dumps({
            "sources": [s.value for s in plan.sources_needed],
            "filters": plan.filter_criteria.dict() if plan.filter_criteria else {}
        }, sort_keys=True)
        return hashlib.md5(key_data.encode()).hexdigest()

    async def process_query(self, query: str) -> Dict[str, Any]:
        self._log(f"🚀 Starting orchestration for query: '{query}'")
        initial_state: AgentState = {
            "query": query,
            "plan": None,
            "raw_data": {},
            "filtered_data": {},
            "summarized_data": {},
            "response": "",
            "sources": [],
            "reasoning_trace": [],
            "cache_key": "",
            "start_time": datetime.now(),
        }

        try:
            final_state = await self.graph.ainvoke(initial_state)
            self._log("✅ Workflow completed successfully")
            return {
                "response": final_state["response"],
                "sources": final_state["sources"],
                "reasoning": final_state["reasoning_trace"]
            }
        finally:
            self._upload_logs()

# ============================================================
# Example Run
# ============================================================

if __name__ == "__main__":
    async def main():
        orch = LangGraphOrchestrator(settings)
        health = orch.storage.health_check()
        print("MinIO Health:", health)

        result = await orch.process_query("Summarize my work logs for last week.")
        print("\n🧠 RESPONSE:", result["response"])
        print("\n🔍 REASONING:")
        for step in result["reasoning"]:
            print("  -", step)

    asyncio.run(main())

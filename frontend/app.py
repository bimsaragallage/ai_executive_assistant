"""
app.py — Streamlit interface with MinIO storage
------------------------------------------------
Runs the LangGraph Orchestrator with persistent MinIO storage.
"""
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import asyncio
import uuid
from datetime import datetime
from src.core.orchestrator import LangGraphOrchestrator
from src.storage.minio_storage import MinIOStorageManager
from config.settings import settings

# ===============================
# INITIALIZE STORAGE & ORCHESTRATOR
# ===============================
@st.cache_resource
def get_orchestrator():
    return LangGraphOrchestrator(settings)

@st.cache_resource
def get_storage():
    return MinIOStorageManager(settings)

orchestrator = get_orchestrator()
storage = get_storage()

# ===============================
# SESSION MANAGEMENT
# ===============================
def get_tab_id():
    """Get or create a unique tab ID for this session."""
    if "tab_id" not in st.session_state:
        st.session_state.tab_id = str(uuid.uuid4())
    return st.session_state.tab_id

def load_conversation():
    """Load conversation history from MinIO."""
    tab_id = get_tab_id()
    data = storage.load_conversation(tab_id)
    
    if data:
        return data.get("messages", [])
    return []

def save_conversation(messages):
    """Save conversation history to MinIO."""
    tab_id = get_tab_id()
    storage.save_conversation(tab_id, messages)

def get_context_summary(messages, num_exchanges=2):
    """Extract last N exchanges for context."""
    if len(messages) < 2:
        return ""
    
    recent_messages = messages[-(num_exchanges * 2):]
    context_parts = []
    
    for i in range(0, len(recent_messages), 2):
        if i + 1 < len(recent_messages):
            user_msg = recent_messages[i]["content"]
            assistant_msg = recent_messages[i + 1]["content"]
            context_parts.append(f"Previous Q: {user_msg}\nPrevious A: {assistant_msg}")
    
    if context_parts:
        return "\n\n---CONVERSATION CONTEXT---\n" + "\n\n".join(context_parts) + "\n---END CONTEXT---\n\n"
    return ""

# ===============================
# PAGE CONFIGURATION
# ===============================
st.set_page_config(
    page_title="AI Executive Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Executive Assistant")
st.caption("Powered by LangGraph + MinIO Object Storage")

# ===============================
# LOAD CONVERSATION HISTORY
# ===============================
if "messages" not in st.session_state:
    st.session_state.messages = load_conversation()

# ===============================
# SIDEBAR
# ===============================
with st.sidebar:
    st.header("⚙️ System Info")
    
    # MinIO Health Check
    health = storage.health_check()
    minio_status = "✅ Connected" if health["status"] == "healthy" else "❌ Error"
    st.metric("MinIO Status", minio_status)
    
    st.metric("Environment", settings.environment)
    st.metric("LLM Model", settings.llm_model)
    st.metric("Groq API", "✅ Connected" if settings.groq_api_key else "❌ Missing")
    
    st.divider()
    st.subheader("💬 Session Info")
    tab_id = get_tab_id()
    st.text(f"Tab ID: {tab_id[:8]}...")
    st.text(f"Messages: {len(st.session_state.messages)}")
    
    st.divider()
    
    # Action Buttons
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🧹 Clear Chat"):
            st.session_state.messages = []
            save_conversation([])
            st.rerun()
    
    with col2:
        if st.button("🆕 New Tab"):
            if "tab_id" in st.session_state:
                del st.session_state.tab_id
            st.session_state.messages = []
            st.rerun()
    
    # Recent Conversations from MinIO
    st.divider()
    st.subheader("📂 Recent Conversations")
    conversations = storage.list_conversations(limit=5)
    
    if conversations:
        for conv in conversations:
            tab_short = conv["tab_id"][:8]
            modified = conv["last_modified"].strftime("%m/%d %H:%M")
            
            col_info, col_action = st.columns([3, 1])
            with col_info:
                st.text(f"• {tab_short}... ({modified})")
            with col_action:
                if st.button("🗑️", key=f"del_{conv['tab_id']}"):
                    storage.delete_conversation(conv["tab_id"])
                    st.rerun()
    else:
        st.text("No saved conversations yet")
    
    # Cache Management
    st.divider()
    st.subheader("🗄️ Cache Management")
    if st.button("🧹 Clear Old Cache (7+ days)"):
        deleted = storage.clear_old_cache(days=7)
        st.success(f"Cleared {deleted} cache entries")
    
    # Data Sources
    st.divider()
    st.subheader("📊 Data Sources")
    sources = storage.list_data_sources()
    if sources:
        for src in sources[:5]:
            st.text(f"• {src}")
    else:
        st.text("No data sources found")

# ===============================
# DISPLAY CHAT HISTORY
# ===============================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 Sources", expanded=False):
                for src in msg["sources"]:
                    st.text(f"• {src}")

# ===============================
# CHAT INPUT
# ===============================
if prompt := st.chat_input("Ask me anything..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Generate AI response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Get conversation context
                context_summary = get_context_summary(
                    st.session_state.messages[:-1], 
                    num_exchanges=2
                )
                
                # Enhanced query with context
                enhanced_query = context_summary + prompt if context_summary else prompt
                
                # Process with orchestrator
                result = asyncio.run(orchestrator.process_query(enhanced_query))
                response = result["response"]
                sources = result.get("sources", [])
                reasoning = result.get("reasoning", [])
                
            except Exception as e:
                response = f"❌ Error: {e}"
                sources, reasoning = [], []
            
            # Display response
            st.markdown(response)
            
            # Expandable sections
            if reasoning:
                with st.expander("🧠 Reasoning Trace"):
                    for step in reasoning:
                        st.text(f"→ {step}")
            
            if sources:
                with st.expander("📚 Sources"):
                    for src in sources:
                        st.text(f"• {src}")
            
            if context_summary:
                with st.expander("🔗 Context Used", expanded=False):
                    st.text(context_summary)
    
    # Save assistant message
    st.session_state.messages.append({
        "role": "assistant",
        "content": response,
        "sources": sources,
        "timestamp": datetime.now().isoformat()
    })
    
    # Persist to MinIO
    save_conversation(st.session_state.messages)
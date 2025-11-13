"""
migrate_to_minio.py - One-time migration script
"""
import json
from pathlib import Path
from src.storage.minio_storage import MinIOStorageManager
from config.settings import settings

def migrate_conversations():
    """Migrate conversation files to MinIO."""
    storage = MinIOStorageManager(settings)
    local_memory = Path("./data/memory")
    
    if not local_memory.exists():
        print("No local conversations to migrate")
        return
    
    for conv_file in local_memory.glob("*.json"):
        with open(conv_file) as f:
            data = json.load(f)
        
        tab_id = data.get("tab_id", conv_file.stem)
        messages = data.get("messages", [])
        
        success = storage.save_conversation(tab_id, messages)
        if success:
            print(f"✅ Migrated: {tab_id[:8]}...")
        else:
            print(f"❌ Failed: {tab_id[:8]}...")

def migrate_data_sources():
    """Migrate data source files to MinIO."""
    storage = MinIOStorageManager(settings)
    fake_data = Path("./data/fake_data")
    
    if not fake_data.exists():
        print("No data sources to migrate")
        return
    
    for data_file in fake_data.glob("*.json"):
        source_name = data_file.stem
        success = storage.upload_data_source(source_name, data_file)
        
        if success:
            print(f"✅ Uploaded: {source_name}")
        else:
            print(f"❌ Failed: {source_name}")

if __name__ == "__main__":
    print("🚀 Starting MinIO migration...\n")
    
    print("📦 Migrating conversations...")
    migrate_conversations()
    
    print("\n📊 Migrating data sources...")
    migrate_data_sources()
    
    print("\n✅ Migration complete!")
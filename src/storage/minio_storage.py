"""
MinIO Storage Manager for AI Executive Assistant
------------------------------------------------
Handles all object storage operations with MinIO, including logs.
"""
from minio import Minio
from minio.error import S3Error
import json
import io
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class MinIOStorageManager:
    """Manages all MinIO storage operations."""
    
    def __init__(self, config):
        """Initialize MinIO client and ensure buckets exist."""
        self.client = Minio(
            config.minio_endpoint,
            access_key=config.minio_access_key,
            secret_key=config.minio_secret_key,
            secure=config.minio_secure
        )
        
        self.buckets = {
            "conversations": config.minio_bucket_conversations,
            "cache": config.minio_bucket_cache,
            "data": config.minio_bucket_data,
            "logs": config.minio_bucket_logs
        }
        
        # Create buckets if they don't exist
        self._ensure_buckets()
    
    def _ensure_buckets(self):
        """Create all required buckets if they don't exist."""
        for bucket_type, bucket_name in self.buckets.items():
            try:
                if not self.client.bucket_exists(bucket_name):
                    self.client.make_bucket(bucket_name)
                    logger.info(f"Created bucket: {bucket_name}")
            except S3Error as e:
                logger.error(f"Error creating bucket {bucket_name}: {e}")
                raise
    
    def upload_object(self, object_name: str, content: bytes, content_type: str = "text/plain") -> bool:
        """
        Upload raw bytes (e.g., in-memory logs) to the logs bucket.
        Example:
            self.upload_object("logs/run_2025-11-13.log", b"some log text")
        """
        try:
            bucket = self.buckets.get("logs", "logs")
            self.client.put_object(
                bucket_name=bucket,
                object_name=object_name,
                data=io.BytesIO(content),
                length=len(content),
                content_type=content_type
            )
            logger.info(f"✅ Uploaded object to MinIO: {object_name}")
            return True
        except S3Error as e:
            logger.error(f"⚠️ Failed to upload object to MinIO: {e}")
            return False
        
    # ============================================================
    # LOG MANAGEMENT
    # ============================================================

    def list_logs(self, limit: int = 20) -> List[Dict]:
        """List recent log files stored in MinIO."""
        try:
            objects = self.client.list_objects(
                self.buckets["logs"],
                recursive=True
            )
            logs = [
                {"name": obj.object_name, "last_modified": obj.last_modified, "size": obj.size}
                for obj in objects
            ]
            logs.sort(key=lambda x: x["last_modified"], reverse=True)
            return logs[:limit]
        except S3Error as e:
            logger.error(f"Error listing logs: {e}")
            return []

    def clear_old_logs(self, days: int = 15) -> int:
        """Delete log files older than the specified number of days."""
        try:
            objects = self.client.list_objects(
                self.buckets["logs"],
                recursive=True
            )
            cutoff_date = datetime.now() - timedelta(days=days)
            deleted_count = 0
            for obj in objects:
                if obj.last_modified < cutoff_date:
                    self.client.remove_object(self.buckets["logs"], obj.object_name)
                    deleted_count += 1
            logger.info(f"Cleared {deleted_count} old log files (>{days} days).")
            return deleted_count
        except S3Error as e:
            logger.error(f"Error clearing old logs: {e}")
            return 0
    
    # ============================================================
    # CONVERSATION MANAGEMENT
    # ============================================================
    
    def save_conversation(self, tab_id: str, messages: List[Dict]) -> bool:
        """Save conversation history to MinIO."""
        try:
            data = {
                "tab_id": tab_id,
                "last_updated": datetime.now().isoformat(),
                "messages": messages,
                "message_count": len(messages)
            }
            
            json_bytes = json.dumps(data, indent=2).encode('utf-8')
            json_stream = io.BytesIO(json_bytes)
            
            object_name = f"{tab_id}.json"
            self.client.put_object(
                self.buckets["conversations"],
                object_name,
                json_stream,
                length=len(json_bytes),
                content_type="application/json"
            )
            logger.info(f"Saved conversation: {tab_id}")
            return True
            
        except S3Error as e:
            logger.error(f"Error saving conversation: {e}")
            return False
    
    def load_conversation(self, tab_id: str) -> Optional[Dict]:
        """Load conversation history from MinIO."""
        try:
            object_name = f"{tab_id}.json"
            response = self.client.get_object(
                self.buckets["conversations"],
                object_name
            )
            data = json.loads(response.read().decode('utf-8'))
            return data
            
        except S3Error as e:
            if e.code == "NoSuchKey":
                logger.info(f"No conversation found for tab: {tab_id}")
                return None
            logger.error(f"Error loading conversation: {e}")
            return None
    
    def list_conversations(self, limit: int = 10) -> List[Dict]:
        """List recent conversations."""
        try:
            objects = self.client.list_objects(
                self.buckets["conversations"],
                recursive=True
            )
            
            conversations = []
            for obj in objects:
                conversations.append({
                    "tab_id": obj.object_name.replace('.json', ''),
                    "last_modified": obj.last_modified,
                    "size": obj.size
                })
            
            # Sort by last modified (newest first)
            conversations.sort(key=lambda x: x["last_modified"], reverse=True)
            return conversations[:limit]
            
        except S3Error as e:
            logger.error(f"Error listing conversations: {e}")
            return []
    
    def delete_conversation(self, tab_id: str) -> bool:
        """Delete a conversation."""
        try:
            object_name = f"{tab_id}.json"
            self.client.remove_object(
                self.buckets["conversations"],
                object_name
            )
            logger.info(f"Deleted conversation: {tab_id}")
            return True
            
        except S3Error as e:
            logger.error(f"Error deleting conversation: {e}")
            return False
    
    # ============================================================
    # CACHE MANAGEMENT
    # ============================================================
    
    def save_cache(self, cache_key: str, data: Dict) -> bool:
        """Save retrieval cache to MinIO."""
        try:
            cache_data = {
                "cache_key": cache_key,
                "cached_at": datetime.now().isoformat(),
                "data": data
            }
            
            json_bytes = json.dumps(cache_data, indent=2).encode('utf-8')
            json_stream = io.BytesIO(json_bytes)
            
            object_name = f"{cache_key}.json"
            self.client.put_object(
                self.buckets["cache"],
                object_name,
                json_stream,
                length=len(json_bytes),
                content_type="application/json"
            )
            logger.info(f"Saved cache: {cache_key}")
            return True
            
        except S3Error as e:
            logger.error(f"Error saving cache: {e}")
            return False
    
    def load_cache(self, cache_key: str) -> Optional[Dict]:
        """Load cache from MinIO."""
        try:
            object_name = f"{cache_key}.json"
            response = self.client.get_object(
                self.buckets["cache"],
                object_name
            )
            cache_data = json.loads(response.read().decode('utf-8'))
            
            # Check if cache is still valid (e.g., less than 24 hours old)
            cached_at = datetime.fromisoformat(cache_data["cached_at"])
            if datetime.now() - cached_at > timedelta(hours=24):
                logger.info(f"Cache expired: {cache_key}")
                return None
            
            return cache_data["data"]
            
        except S3Error as e:
            if e.code == "NoSuchKey":
                logger.info(f"No cache found: {cache_key}")
                return None
            logger.error(f"Error loading cache: {e}")
            return None
    
    def clear_old_cache(self, days: int = 7) -> int:
        """Clear cache older than specified days."""
        try:
            objects = self.client.list_objects(
                self.buckets["cache"],
                recursive=True
            )
            
            cutoff_date = datetime.now() - timedelta(days=days)
            deleted_count = 0
            
            for obj in objects:
                if obj.last_modified < cutoff_date:
                    self.client.remove_object(
                        self.buckets["cache"],
                        obj.object_name
                    )
                    deleted_count += 1
            
            logger.info(f"Cleared {deleted_count} old cache entries")
            return deleted_count
            
        except S3Error as e:
            logger.error(f"Error clearing old cache: {e}")
            return 0
    
    # ============================================================
    # DATA SOURCE MANAGEMENT
    # ============================================================
    
    def upload_data_source(self, source_name: str, file_path: Path) -> bool:
        """Upload a data source file to MinIO."""
        try:
            with open(file_path, 'rb') as f:
                file_stat = file_path.stat()
                self.client.put_object(
                    self.buckets["data"],
                    f"{source_name}.json",
                    f,
                    length=file_stat.st_size,
                    content_type="application/json"
                )
            logger.info(f"Uploaded data source: {source_name}")
            return True
            
        except S3Error as e:
            logger.error(f"Error uploading data source: {e}")
            return False
    
    def load_data_source(self, source_name: str) -> Optional[List[Dict]]:
        """Load a data source from MinIO."""
        try:
            object_name = f"{source_name}.json"
            response = self.client.get_object(
                self.buckets["data"],
                object_name
            )
            data = json.loads(response.read().decode('utf-8'))
            return data
            
        except S3Error as e:
            if e.code == "NoSuchKey":
                logger.warning(f"Data source not found: {source_name}")
                return []
            logger.error(f"Error loading data source: {e}")
            return []
    
    def list_data_sources(self) -> List[str]:
        """List all available data sources."""
        try:
            objects = self.client.list_objects(
                self.buckets["data"],
                recursive=True
            )
            return [obj.object_name.replace('.json', '') for obj in objects]
            
        except S3Error as e:
            logger.error(f"Error listing data sources: {e}")
            return []
    
    # ============================================================
    # UTILITY METHODS
    # ============================================================
    
    def health_check(self):
        try:
            self.client.list_buckets()
            bucket_status = [bucket.name for bucket in self.client.list_buckets()]
            endpoint_url = f"{'https' if self.client._base_url.secure else 'http'}://{self.client._base_url.host}"
            return {
                "status": "healthy",
                "endpoint": endpoint_url,
                "buckets": bucket_status
            }
        except Exception as e:
            return {
                "status": "error",
                "error": str(e)
            }

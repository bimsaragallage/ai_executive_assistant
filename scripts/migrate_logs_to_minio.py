# scripts/migrate_to_minio.py
from minio import Minio
from minio.error import S3Error
from config.logging_config import setup_logging
from pathlib import Path

logger = setup_logging("INFO")

def init_minio_client():
    return Minio(
        "localhost:9000",
        access_key="minioadmin",
        secret_key="minioadmin",
        secure=False
    )

def create_bucket_if_not_exists(client, bucket_name: str):
    if not client.bucket_exists(bucket_name):
        client.make_bucket(bucket_name)
        logger.info(f"Created bucket: {bucket_name}")
    else:
        logger.info(f"Bucket already exists: {bucket_name}")

def upload_logs_to_minio(client, bucket_name: str, log_dir: str = "logs"):
    log_path = Path(log_dir)
    if not log_path.exists():
        logger.warning(f"No log directory found at {log_path}")
        return
    for log_file in log_path.glob("*.log"):
        client.fput_object(bucket_name, log_file.name, str(log_file))
        logger.info(f"Uploaded log file: {log_file.name}")

if __name__ == "__main__":
    try:
        logger.info("Initializing MinIO client and log bucket setup...")
        client = init_minio_client()
        create_bucket_if_not_exists(client, "ai-assistant-logs")
        upload_logs_to_minio(client, "ai-assistant-logs")
        logger.success("✅ Log bucket initialized and logs synced successfully.")
    except S3Error as e:
        logger.error(f"MinIO error: {e}")
    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
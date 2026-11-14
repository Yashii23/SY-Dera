from typing import Optional
import logging
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from app.config import settings

logger = logging.getLogger("sy_dera.database")


class Database:
    client: Optional[AsyncIOMotorClient] = None
    db: Optional[AsyncIOMotorDatabase] = None


db_manager = Database()


async def connect_to_database() -> None:
    """Initialize Async MongoDB connection and create required indexes."""
    try:
        logger.info(f"Connecting to MongoDB at {settings.MONGODB_URL}...")
        db_manager.client = AsyncIOMotorClient(
            settings.MONGODB_URL,
            serverSelectionTimeoutMS=5000,
        )
        db_manager.db = db_manager.client[settings.DATABASE_NAME]

        # Verify connection
        await db_manager.client.admin.command("ping")
        logger.info(f"Connected to MongoDB database: {settings.DATABASE_NAME}")

        # Ensure indexes
        await _ensure_indexes()
    except Exception as exc:
        logger.warning(
            f"MongoDB connection ping failed: {exc}. "
            "Ensure MongoDB Community Server is running or check MONGODB_URL in .env."
        )


async def close_database_connection() -> None:
    """Close the MongoDB connection pool."""
    if db_manager.client:
        logger.info("Closing MongoDB connection...")
        db_manager.client.close()
        db_manager.client = None
        db_manager.db = None


async def _ensure_indexes() -> None:
    """Create indexes for performance and data uniqueness."""
    if db_manager.db is not None:
        try:
            # Users collection: unique email index
            await db_manager.db.users.create_index("email", unique=True)

            # Assessments collection: user_id and created_at indexes
            await db_manager.db.assessments.create_index("user_id")
            await db_manager.db.assessments.create_index([("user_id", 1), ("created_at", -1)])

            # Diary collection: user_id and created_at indexes
            await db_manager.db.diary_entries.create_index("user_id")
            await db_manager.db.diary_entries.create_index([("user_id", 1), ("created_at", -1)])
            logger.info("Database indexes verified.")
        except Exception as exc:
            logger.warning(f"Index creation encountered an issue: {exc}")


def get_database() -> AsyncIOMotorDatabase:
    """Get active MongoDB database instance."""
    if db_manager.db is None:
        raise RuntimeError(
            "Database connection is not initialized. Ensure connect_to_database() has executed."
        )
    return db_manager.db

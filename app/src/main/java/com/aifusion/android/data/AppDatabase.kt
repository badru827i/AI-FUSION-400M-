package com.aifusion.android.data
import androidx.room.Database
import androidx.room.RoomDatabase
@Database(
    entities = [AgentTask::class, ChatMessage::class, ProjectMemory::class],
    version = 2,
    exportSchema = false
)
abstract class AppDatabase : RoomDatabase() {
    abstract fun agentTaskDao(): AgentTaskDao
    abstract fun chatMessageDao(): ChatMessageDao
    abstract fun projectMemoryDao(): ProjectMemoryDao
}

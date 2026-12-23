package com.aifusion.android.data
import androidx.room.Database
import androidx.room.RoomDatabase
@Database(entities = [AgentTask::class], version = 1, exportSchema = false)
abstract class AppDatabase : RoomDatabase() {
    abstract fun agentTaskDao(): AgentTaskDao
}

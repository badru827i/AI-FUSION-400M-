package com.aifusion.android.data
import androidx.room.Dao
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query
import kotlinx.coroutines.flow.Flow
@Dao
interface AgentTaskDao {
    @Query("SELECT * FROM agent_tasks ORDER BY createdAt DESC")
    fun observeAll(): Flow<List<AgentTask>>
    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsert(task: AgentTask)
    @Query("UPDATE agent_tasks SET status = :status, updatedAt = :now WHERE status IN (:fromStatuses)")
    suspend fun moveStatuses(fromStatuses: List<String>, status: String, now: Long = System.currentTimeMillis())
}

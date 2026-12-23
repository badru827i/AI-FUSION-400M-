package com.aifusion.android.data
import androidx.room.Dao
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query
import kotlinx.coroutines.flow.Flow
@Dao
interface ProjectMemoryDao {
    @Query("SELECT * FROM project_memory WHERE projectId = :projectId ORDER BY updatedAt DESC")
    fun observeProject(projectId: String): Flow<List<ProjectMemory>>
    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun save(item: ProjectMemory)
    @Query("DELETE FROM project_memory WHERE projectId = :projectId")
    suspend fun clearProject(projectId: String)
}

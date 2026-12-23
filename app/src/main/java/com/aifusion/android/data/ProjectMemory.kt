package com.aifusion.android.data
import androidx.room.Entity
import androidx.room.PrimaryKey
@Entity(tableName = "project_memory")
data class ProjectMemory(
    @PrimaryKey val id: String,
    val projectId: String,
    val kind: String,
    val content: String,
    val updatedAt: Long = System.currentTimeMillis()
)

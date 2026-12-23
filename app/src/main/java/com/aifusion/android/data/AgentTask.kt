package com.aifusion.android.data
import androidx.room.Entity
import androidx.room.PrimaryKey
@Entity(tableName = "agent_tasks")
data class AgentTask(
    @PrimaryKey val id: String,
    val title: String,
    val agent: String,
    val status: String = "PAUSED",
    val checkpointJson: String = "{}",
    val createdAt: Long = System.currentTimeMillis(),
    val updatedAt: Long = System.currentTimeMillis()
)
object AgentRoles {
    val all = listOf("Research", "Planning", "Coding", "Analysis", "Testing", "Security", "Knowledge", "CAD/3D", "Optimization", "Quality Control")
}

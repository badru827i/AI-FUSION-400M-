package com.aifusion.android.agents
import com.aifusion.android.data.AgentRoles
import com.aifusion.android.data.AgentTask
import com.aifusion.android.data.AgentTaskDao
import java.util.UUID
import kotlinx.coroutines.flow.Flow
/** Persistent PAUSE-mode task coordinator; roles are workers, not ten separate LLMs. */
class AgentCoordinator(private val dao: AgentTaskDao) {
    @Volatile private var chatHostOnline = false
    val tasks: Flow<List<AgentTask>> = dao.observeAll()
    suspend fun enqueue(title: String, agent: String): AgentTask {
        require(title.isNotBlank()) { "Task title cannot be empty" }
        require(agent in AgentRoles.all) { "Unknown agent role" }
        val task = AgentTask(UUID.randomUUID().toString(), title.trim(), agent,
            status = if (chatHostOnline) "QUEUED" else "PAUSED")
        dao.upsert(task)
        return task
    }
    suspend fun setChatHostOnline(online: Boolean) {
        chatHostOnline = online
        if (online) dao.moveStatuses(listOf("PAUSED"), "QUEUED")
        else dao.moveStatuses(listOf("RUNNING", "QUEUED"), "PAUSED")
    }
    fun isPaused(): Boolean = !chatHostOnline
    suspend fun claimNext(): AgentTask? {
        if (!chatHostOnline) return null
        // Atomic claiming and worker scheduling are implemented in the next integration stage.
        return null
    }
}

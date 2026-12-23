package com.aifusion.android
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.room.Room
import com.aifusion.android.agents.AgentCoordinator
import com.aifusion.android.data.AgentRoles
import com.aifusion.android.data.AppDatabase
import kotlinx.coroutines.launch

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val db = Room.databaseBuilder(applicationContext, AppDatabase::class.java, "ai-fusion.db").build()
        val coordinator = AgentCoordinator(db.agentTaskDao())
        setContent {
            val scope = rememberCoroutineScope()
            val tasks by coordinator.tasks.collectAsState(initial = emptyList())
            var prompt by remember { mutableStateOf("") }
            var roleIndex by remember { mutableIntStateOf(0) }
            var online by remember { mutableStateOf(false) }
            MaterialTheme {
                Surface(Modifier.fillMaxSize()) {
                    Column(Modifier.fillMaxSize().padding(20.dp)) {
                        Text("AI-FUSION", style = MaterialTheme.typography.headlineMedium)
                        Text("Native Android • Local task storage • 10-Agent coordinator")
                        Spacer(Modifier.height(16.dp))
                        Card(Modifier.fillMaxWidth()) {
                            Column(Modifier.padding(16.dp)) {
                                Text(if (online) "AI host: ONLINE" else "AI host: PAUSED")
                                Text("Task queue is local. The official AI connection and worker engine are not connected yet.")
                                Button(onClick = {
                                    online = !online
                                    scope.launch { coordinator.setChatHostOnline(online) }
                                }) { Text(if (online) "Pause agents" else "Resume queue") }
                            }
                        }
                        Spacer(Modifier.height(12.dp))
                        OutlinedTextField(prompt, { prompt = it }, Modifier.fillMaxWidth(), label = { Text("New task") })
                        Spacer(Modifier.height(8.dp))
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            OutlinedButton(onClick = { roleIndex = (roleIndex + 1) % AgentRoles.all.size }) {
                                Text(AgentRoles.all[roleIndex])
                            }
                            Button(onClick = {
                                if (prompt.isNotBlank()) scope.launch {
                                    coordinator.enqueue(prompt, AgentRoles.all[roleIndex])
                                    prompt = ""
                                }
                            }) { Text("Save task") }
                        }
                        Spacer(Modifier.height(16.dp))
                        Text("Task queue (" + tasks.size + ")", style = MaterialTheme.typography.titleMedium)
                        LazyColumn(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                            items(tasks, key = { it.id }) { task ->
                                Card(Modifier.fillMaxWidth()) {
                                    Column(Modifier.padding(12.dp)) {
                                        Text(task.title)
                                        Text(task.agent + " • " + task.status)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

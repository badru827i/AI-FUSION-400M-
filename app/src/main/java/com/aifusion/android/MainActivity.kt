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
import com.aifusion.android.data.ChatMessage
import java.util.UUID
import kotlinx.coroutines.launch

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val db = Room.databaseBuilder(applicationContext, AppDatabase::class.java, "ai-fusion.db").build()
        val coordinator = AgentCoordinator(db.agentTaskDao())
        setContent {
            val scope = rememberCoroutineScope()
            val tasks by coordinator.tasks.collectAsState(initial = emptyList())
            val messages by db.chatMessageDao().observeMessages().collectAsState(initial = emptyList())
            var prompt by remember { mutableStateOf("") }
            var chatInput by remember { mutableStateOf("") }
            var roleIndex by remember { mutableIntStateOf(0) }
            var online by remember { mutableStateOf(false) }
            MaterialTheme {
                Surface(Modifier.fillMaxSize()) {
                    Column(Modifier.fillMaxSize().padding(16.dp)) {
                        Text("AI-FUSION", style = MaterialTheme.typography.headlineMedium)
                        Text("Native Android • Local-first workspace")
                        Spacer(Modifier.height(12.dp))
                        Card(Modifier.fillMaxWidth()) {
                            Column(Modifier.padding(12.dp)) {
                                Text(if (online) "Coordinator: RESUME QUEUE" else "Coordinator: PAUSE")
                                Text("This switch controls local task state only; it does not verify an AI provider session.")
                                Button(onClick = {
                                    online = !online
                                    scope.launch { coordinator.setChatHostOnline(online) }
                                }) { Text(if (online) "Pause agents" else "Resume local queue") }
                            }
                        }
                        Spacer(Modifier.height(12.dp))
                        Text("AI Chat Core", style = MaterialTheme.typography.titleLarge)
                        Text("Local message history is active. AI provider connection is not yet integrated.")
                        OutlinedTextField(chatInput, { chatInput = it }, Modifier.fillMaxWidth(),
                            label = { Text("Message") }, minLines = 1, maxLines = 3)
                        Button(onClick = {
                            if (chatInput.isNotBlank()) scope.launch {
                                db.chatMessageDao().insert(ChatMessage(UUID.randomUUID().toString(), "user", chatInput.trim()))
                                chatInput = ""
                            }
                        }) { Text("Save message locally") }
                        LazyColumn(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                            items(messages, key = { it.id }) { message ->
                                Card(Modifier.fillMaxWidth()) {
                                    Column(Modifier.padding(10.dp)) {
                                        Text(message.role.uppercase(), style = MaterialTheme.typography.labelSmall)
                                        Text(message.content)
                                    }
                                }
                            }
                            item {
                                Spacer(Modifier.height(8.dp))
                                Text("10-Agent task queue", style = MaterialTheme.typography.titleMedium)
                                OutlinedTextField(prompt, { prompt = it }, Modifier.fillMaxWidth(), label = { Text("New task") })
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
                            }
                            items(tasks, key = { it.id }) { task ->
                                Card(Modifier.fillMaxWidth()) {
                                    Column(Modifier.padding(10.dp)) {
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

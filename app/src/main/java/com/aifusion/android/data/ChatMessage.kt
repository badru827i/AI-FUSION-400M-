package com.aifusion.android.data
import androidx.room.Entity
import androidx.room.PrimaryKey
@Entity(tableName = "chat_messages")
data class ChatMessage(
    @PrimaryKey val id: String,
    val role: String,
    val content: String,
    val createdAt: Long = System.currentTimeMillis()
)

# AI-FUSION Android Native Architecture

## Current foundation
- Android application module: Kotlin, Jetpack Compose, Material 3.
- Local persistence: Room database for agent tasks.
- Coordinator: ten named worker roles and a PAUSE/RESUME task state.
- WorkManager dependency is present; durable worker execution is not wired yet.

## Planned modules before APK release
1. Chat Core: conversation UI, message persistence, streaming state and error handling.
2. AI Connection Bridge: supported official OAuth/API integration, consent, token storage and revocation. No credentials are embedded in source.
3. Agent Coordinator: ten role workers, atomic task claiming, concurrency limits, cancellation and checkpoint recovery.
4. Task Exchange: typed task/result contracts and permission-checked handoff.
5. Shared Project Memory: local project-scoped context, decisions, files and checkpoints.
6. Local Tool Engine: allowlisted tools, explicit user approval for sensitive actions, bounded execution.
7. Local Model Runtime: optional ONNX integration only after a real trained/exported model is available.
8. Settings and Connection Manager: connectivity, privacy, storage and model controls.
9. Quality and Security: unit/instrumentation tests, migration tests, dependency checks and secret scanning.
10. Accessibility and Responsive UI: phone/tablet layouts, Malay/English and screen-reader support.

## PAUSE semantics
The current Kotlin coordinator persists tasks and changes PAUSED/QUEUED state. The online toggle in this early shell is a development placeholder, not proof that ChatGPT is connected. Production must derive online state from a verified, authorized connection session. When disconnected, running work must checkpoint and stop; when reconnected, eligible tasks can resume.

## Important boundaries
Ten agents are ten task roles, not ten independent language models. A single authorized AI connection may provide reasoning to multiple worker roles subject to provider limits. The app must not claim access to a user's ChatGPT subscription or private ChatGPT history unless an officially supported integration explicitly grants it. The repository's 400M model is currently an untrained random-weight experiment and must not be presented as a usable local chatbot.

## Build policy
The project is not release-ready. CI currently checks Kotlin compilation; generate APK artifacts only after the modules above have implementation and test coverage.

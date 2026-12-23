# AI-FUSION 10-Agent Runtime: PAUSE mode

## Agent roles
1. Research: collect sources and evidence.
2. Planning: decompose and sequence tasks.
3. Coding: implement code changes.
4. Analysis: technical analysis.
5. Testing: design and run tests.
6. Security: review permissions, secrets and risky operations.
7. Knowledge: maintain project context.
8. CAD/3D: prepare structured geometry tasks.
9. Optimization: improve performance and resource use.
10. Quality Control: check consistency and final output.

## PAUSE state machine
- Startup is paused until the host confirms ChatGPT connectivity.
- Tasks created while offline are persisted with status paused.
- On disconnect, running tasks become paused and retain their latest checkpoint.
- On reconnect, paused tasks become queued.
- Tasks can only be claimed while ChatGPT is online.
- A task is not complete until its worker reports completion.

## Persistence and safety
State is stored as JSON through a temporary file and atomic replacement.
Checkpoint data must be JSON-serializable and must not contain credentials,
access tokens, private keys, or unnecessary sensitive user data.

This first implementation assumes one coordinator process per state file.
Production integration still needs process-safe locking, bounded queue
retention, schema migrations, encrypted storage where appropriate, and
interrupted-write recovery tests.

## Integration boundary
AgentCoordinator manages task lifecycle only. The host application supplies
the ChatGPT OAuth/API bridge, connectivity signal, worker implementations,
permission checks, tool sandbox and result merger. This module makes no
network calls and stores no ChatGPT credentials.

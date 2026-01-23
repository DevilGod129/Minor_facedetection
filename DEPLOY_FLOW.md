# Deployment and Integration Guide

This guide explains how to build the full flow you described: IR trigger -> recognize patient -> fetch meds from server -> command dispenser (servo or Arduino) -> log back to server -> advance to next slot. It is written to be easy to start while still detailed.

## Prerequisites

- Raspberry Pi 3B or better with camera and network access
- IR proximity sensor wired to a Pi GPIO pin (3.3V logic)
- Dispenser hardware driven by either a servo directly from the Pi or via an Arduino (recommended)
- Separate 5V supply for motors/servos (do NOT power servos from the Pi 5V pin); common ground with the Pi (and Arduino if used)
- Server reachable on the LAN/Internet that can respond with medication schedules and accept logs
- Python env ready on Pi with project files copied (see PI3B_SETUP.md for base setup)

## Step-by-step build

1. IR trigger -> start cycle

- Wire IR sensor: VCC to 3.3V, GND to GND, OUT to a free GPIO (input with pull-down).
- Code pattern: a small Python loop using RPi.GPIO or gpiozero that waits for OUT to go HIGH, then calls a function `start_cycle()`.
- Keep debounce: simple 100-200 ms debounce; ignore repeat triggers until the dispense cycle finishes.

2. Recognize patient on trigger

- On trigger, start the recognition pipeline (reuse recognize_face logic). Keep it as a function you can call once per trigger rather than a perpetual loop.
- If multiple faces are found, pick the best-confidence match; if below threshold, abort the cycle and log a “no match”.

3. Fetch patient details and meds from server

- Finish utils/api_client.py with HTTP calls using `requests`:
  - `GET /patients/{id}` or `GET /meds?face_id=...` to retrieve schedule and dosing slots.
  - Add retries with backoff and a short timeout (e.g., 2-3 seconds).
- Recognition step should switch to `source="api"` mode: after local match, ask the server for the latest meds. Fallback: use local JSON if server unavailable.

4. Decide current medication and slot

- From the server payload, choose the medication due now (compare current time to scheduled times). If none due, log and stop.
- Map medication/time to a slot number or servo position. Keep this mapping in config (JSON) so it can be changed without code edits.

5. Command dispenser (two options)

Option A: Pi drives servo directly (GPIO/PWM)

- Libraries: `pigpio` (best timing) or `gpiozero`/`RPi.GPIO` PWM.
- Wiring: servo signal to a Pi GPIO (3.3V logic), servo powered from separate regulated 5V rail, common ground to Pi, add a bulk capacitor near servo supply.
- Pros: fewer parts, simplest build. Cons: PWM jitter when Pi CPU spikes; 3.3V logic margin; servo noise can brown-out Pi if not well isolated.
- Flow: compute target angle/position for the slot, send PWM, wait for move completion, optionally check a sensor (limit/weight) if present.

Option B: Pi sends commands to Arduino; Arduino drives servo (recommended)

- Libraries: on Arduino use `Servo.h`; on Pi use `pyserial` to send text/binary messages over USB (/dev/ttyACM\*).
- Wiring: Pi USB to Arduino; servo powered from 5V rail shared with Arduino; common ground among Pi, Arduino, servo supply.
- Pros: stable timing, isolates Pi from motor noise, native 5V servo signal, easy to add firmware failsafes. Cons: extra board and simple serial protocol to maintain.
- Flow: Pi sends a command like `DISPENSE slot=3` or `ANGLE 120`; Arduino moves servo and replies `OK` (or `ERR`). Add a short ACK/timeout on Pi side.

Recommendation

- Prefer Option B (Arduino) for reliability on Pi 3B; motor noise and PWM timing are better handled on a microcontroller. Use Option A only for very small loads and when simplicity trumps robustness.

6. Log back to server and advance

- After a successful dispense, POST a log to the server (patient id, med, time, slot, result, confidence, photo path if captured). Retry on failure and queue locally if offline.
- If using a moving carriage/gantry, send a follow-up command to Arduino (or another motor controller) like `MOVE NEXT` after logging.
- Also append to local text log for the dashboard and keep a photo if available.

## Minimal control-loop sketch

1. Wait for IR HIGH (debounced).
2. Run recognition; if low confidence, log and return.
3. Fetch meds from server (fallback to local JSON on failure).
4. Select due medication and slot; if none, log and return.
5. Issue dispense command (Pi PWM or Arduino serial) and wait for ACK/timeout.
6. POST log to server; queue locally if offline.
7. Command advance to next position (if applicable).

## Deployment hygiene (consideration 3)

- Run the IR watcher + cycle orchestrator as a systemd service so it starts on boot and restarts on crash.
- Keep config in JSON/env files: GPIO pins, serial port, server URL/API key, slot-to-angle map, timeouts.
- Logs: keep local rotating logs (text) plus server POSTs; include error codes for hardware faults.
- Recovery: on startup, check if a dispense was mid-cycle (e.g., queued commands); clear or retry safely before accepting new triggers.
- Testing: add a dry-run mode that skips motor motion but exercises recognition, server calls, and logging.

## What to implement in code (summary checklist)

- GPIO IR watcher that calls a `start_cycle()` function.
- Refactor recognition into a callable that returns (patient_id, confidence, photo_path).
- Complete utils/api_client.py for GET meds and POST logs with retries.
- Slot selection logic based on current time and server schedule.
- Dispenser driver: either PWM (Option A) or serial-to-Arduino (Option B, recommended) with a tiny command/ACK protocol.
- Orchestrator script that runs the 7-step loop above and handles timeouts and fallbacks.
- (Optional) Dashboard/server: add endpoints to receive logs and display dispense history.

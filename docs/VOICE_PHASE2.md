# Voice Phase 2: local stop detection

> 현재 실행 기준은 [README의 Jarvis 설정](../README.md)입니다. 이 문서의 Hello Rocky 관찰과 기존 녹음 결과는 당시 설정의 기록입니다.

## Scope and safety

Phase 2 adds an optional local Korean or English Vosk recognizer for `STOP`
and `STOP_POUR`. It does not publish ROS messages, invoke robot or gripper APIs,
call Whisper, or save microphone audio. `stop-test` does not initialize an
STT client. The normal Phase 1 `run` behavior is unchanged unless
`--enable-stop-detector` is supplied.

These are software test events, not a physical emergency stop. Voice
recognition must never replace the robot cell's physical emergency-stop
hardware or its safety-rated controls. `STOP_POUR` only produces a local
event; stopping a pour or moving a vessel requires a separately agreed robot
interface and is not implemented here.

## Model and vocabulary verification

- Installed model: `vosk-model-small-ko-0.22`
- Path: `/data/models/vosk/vosk-model-small-ko-0.22`
- Distribution: [Vosk model catalogue](https://alphacephei.com/vosk/models)
- Local runtime: Vosk `Model.vosk_model_find_word` lookup and recognizer
  initialization were exercised against the installed model. No model or
  package was downloaded or installed for this change.

The installed model returned these word IDs:

| Candidate token | Word ID | Result |
|---|---:|---|
| `멈춰` | 416467 | present |
| `멈춰줘` | -1 | absent |
| `줘` | 384142 | present |
| `스톱` | 187337 | present |
| `정지` | 358072 | present |
| `정지해` | 357878 | present |
| `그만` | 113878 | present |
| `따라줘` | 479541 | present |
| `따라` | 479579 | present |
| `거기까지` | 108141 | present |
| `이제` | -1 | absent |
| `충분해` | -1 | absent |
| `따라도` | -1 | absent |
| `넘치겠다` | -1 | absent |
| `[unk]` | -1 | absent |

The requested `멈춰줘` surface form is accepted only when Vosk returns the
lexically present two-token form `멈춰 줘`. The detector does not substitute
similar words for missing vocabulary. The currently usable exact phrases are:

- `STOP`: `멈춰`, `멈춰줘` (as `멈춰 줘`), `스톱`, `정지`, `정지해`
- `STOP_POUR`: `그만 따라줘`, `그만 따라`, `거기까지`

The installed vocabulary cannot support these requested candidates as
specified: `이제 그만`, `충분해`, `더 안 따라도 돼` (`따라도` is missing),
and `넘치겠다`.

The model also reports `[unk]` as out of vocabulary. A grammar recognizer
created with the candidate grammar and `[unk]` caused Vosk to warn that it
ignored the out-of-vocabulary words, including `[unk]`. Consequently, this
implementation does **not** use that restricted grammar: it initializes an
unrestricted Korean recognizer and accepts only exact normalized phrase
token sequences. The unrestricted recognizer may still produce false
transcripts; exact matching is a conservative filter, not an accuracy
guarantee.

The installed English model at
`/data/models/vosk/vosk-model-small-en-us-0.15` returned:

| Candidate token | Word ID | Result |
|---|---:|---|
| `stop` | 69869 | present |
| `enough` | 43143 | present |
| `[unk]` | 152208 | present |

For English, a restricted grammar is created with the available forms of
`stop`, `stop stop`, `stop stop stop`, `enough`, `enough enough`,
`enough enough enough`, and `[unk]`. `stop` maps to `STOP`; `enough` maps to
`STOP_POUR`, still accepted only in `POURING`. If a required token or `[unk]`
is absent, the detector reports the missing vocabulary and does not add a
substitute. Unsupported commands are omitted from the grammar; without
`[unk]` or any supported command token, it uses unrestricted recognition.
Even with `[unk]`, a constrained grammar can bias noise toward one of its
listed command words; this mode is an experiment, not a false-trigger
guarantee.

## Processing and event semantics

```text
AudioInput's single 16 kHz mono PCM16 stream
  -> bounded existing audio queue
  -> existing run-loop consumer
      -> English Phase 1 KWS + ordinary-command Silero VAD
      -> independent stop VAD (optional) + stop pre-roll
      -> Korean or English Vosk stop recognizer
  -> local STOP / STOP_POUR event
```

The audio callback remains limited to copying and queueing frames. The Korean
recognizer has independent state and consumes the same accepted PCM frames;
it never opens a second microphone stream. During Phase 1 `TRANSCRIBING`, the
run loop continues consuming frames for local stop detection while normal
KWS/VAD command processing remains suspended. When stop VAD is enabled, it is
a separate `SileroVAD` instance with separate recurrent state from the
ordinary-command VAD; it processes frames continuously and sends no audio to
Vosk until speech begins. A bounded PCM ring retains the previous 500 ms by
default. At speech onset, the gate sends the available pre-roll and current
audio once, then forwards each new frame once. It does not require the VAD's
300 ms segment-valid flag to start recognition. It evaluates partial results
while speech is active; it does not wait for the 800 ms end-silence event to
start stop-candidate detection. At speech end it resets the stop recognizer
and candidate state.

The existing Vosk English
recognizer and its grammar, `hello rocky` prefix rule, and stable 300 ms
setting are unchanged.

Recognition text is normalized for case, whitespace, and punctuation, then
matched against a complete phrase token sequence. No substring matching is
used. Thus a final transcript such as `정지하면 안 돼` does not match `정지`,
and `물이 충분해 보인다` does not match `충분해`. Unsupported phrases are
not enabled by a partial spelling or a guessed substitute.

`partial` emits on the first exact partial result; `stable` requires that the
same exact candidate remain through the configured duration; `final` waits
for Vosk's completed utterance `Result()`. An emitted event is never revoked
by a later partial or final mismatch. A final mismatch before an event
cancels a pending candidate. All three modes suppress duplicate events
within one Vosk utterance and can recognize a later utterance after its
`Result()` boundary.

For `partial` and `stable`, an exact completed Vosk `Result()` is also an
acceptance fallback. This handles utterances where Vosk produces the exact
phrase only at its endpoint. In `stable` mode this endpoint fallback does not
wait for the partial stability duration; the completed exact transcript is
the confirmation. `final` behavior is unchanged and continues to wait for the
completed result. The debug output identifies this path as a `Result fallback`.

Partial and stable modes cannot know that a speaker will append a negation
after a currently exact partial phrase. For example, a partial `멈춰` could
precede `멈추지 마` in later recognition text. Longer stable durations may
reduce this risk but increase reaction latency and do not eliminate it.
Final mode can avoid some such early decisions at the cost of waiting for an
utterance endpoint. No actual speech accuracy, false-trigger rate, or
latency has been measured in this change.

The internal event contains an ID, `STOP`/`STOP_POUR`, source
`local_voice`, recognized text, matched phrase, detection mode, processed
sample index, monotonic detection time, operation context, and processing
timings. `candidate_to_event` measures only from the first matching partial
candidate observed by the consumer to event creation; it is **not** total
speech-to-stop latency. Speech-end-to-event latency is unset because this
detector does not have a speech-end timestamp. Frame processing time measures
Vosk frame submission/result retrieval.

`--repeat 1` retains the previous complete-phrase exact matching behavior.
`--repeat 2` and `--repeat 3` are a separate experimental mode: they search
the recognized sentence for consecutive identical tokens among `정지`,
`멈춰`, `스톱` (Korean) or `stop`, `enough` (English). The listed Korean
compact forms such as `정지정지` are split only when they are exact
concatenations of a supported token; no fuzzy or edit-distance matching is
used. Repeat patterns must fit the configured 1.5 s window. Vosk partial word
timings are enabled when the installed binding supplies them. If a partial
result lacks per-word timings, the detector uses the sample indices where
distinct token positions first appeared in partial hypotheses and marks the
window as `partial_observation_estimate`; that is an estimate, not the
utterance's exact word timing. Repeated-mode matching can still fire on a
recognized repeated phrase that is a mention or is followed by a negation.
Partial results cannot know about a future negation.

The input callback now attaches a monotonically increasing sample index to
each queued frame. A duplicate/backward frame is discarded; a sample gap
resets stop VAD history and recognizer state before processing the next frame.
This identifies discontinuities in the callback-delivery sequence, not a
hardware-clock timestamp. Overflow still discards queued frames and resets
the stop path.

## Operation-state gating and session invalidation

The test-only operation states are `IDLE`, `MOVING`, `POURING`, and
`STOPPED`.

- `STOP` is accepted in every test operation state and changes the mock state
  to `STOPPED`.
- `STOP_POUR` is accepted only in `POURING`; it changes the mock state to
  `IDLE`.
- Neither event sends a robot command.

Either event invalidates an active Phase 1 voice session, including one in
`TRANSCRIBING`. The HTTP request cannot be forcibly cancelled, but its
session ID is no longer active, so a late worker response is discarded.
Normal voice-command processing is latched after either event. In integrated
`run`, say `Hello Rocky` while latched in `STOPPED` to request a mock release.
Local STOP takes priority while the wake word and its speech end are checked.
Wait for the mock release message, then say `Hello Rocky` again with the new
command. The release utterance and any command spoken with it are discarded.
An interactive terminal can still use `release`, including after `STOP_POUR`
and in standalone `stop-test`. Release never resumes the previous task or
approves a physical robot reset. Queued audio from before release is discarded
and both VAD sample cursors are re-anchored to the next microphone sample. This prevents
audio consumed while the latch was active from appearing as a sample gap or
entering the newly armed KWS/VAD session. Debug mode reports the intentionally
discarded sample count and duration separately from queue/input overflow.
Changing the mock operation with `state ...` does not itself release the
latch.

On stop-detector runtime failure, a clear error is printed and recorded as
metadata, and Phase 1 processing continues without stop protection. This
failure is not silently reported as a successful stop-enabled run.

## Commands

Independent local test (no Whisper/OpenAI API):

```bash
env -u PYTHONPATH .venv/bin/python voice_dev/main.py stop-test --model ko --vad --repeat 1 --debug
env -u PYTHONPATH .venv/bin/python voice_dev/main.py stop-test --model ko --no-vad --repeat 1 --debug
env -u PYTHONPATH .venv/bin/python voice_dev/main.py stop-test --model ko --vad --repeat 2 --debug
env -u PYTHONPATH .venv/bin/python voice_dev/main.py stop-test --model ko --vad --repeat 3 --debug
env -u PYTHONPATH .venv/bin/python voice_dev/main.py stop-test --model en --no-vad --repeat 1 --debug
env -u PYTHONPATH .venv/bin/python voice_dev/main.py stop-test --model en --vad --repeat 1 --debug
env -u PYTHONPATH .venv/bin/python voice_dev/main.py stop-test --model en --vad --repeat 2 --debug

# Existing detection-mode and stability comparisons remain available.
env -u PYTHONPATH .venv/bin/python voice_dev/main.py stop-test --model ko --vad --repeat 1 --debug --operation pouring --detection-mode stable --stability-ms 200
env -u PYTHONPATH .venv/bin/python voice_dev/main.py stop-test --model en --vad --repeat 1 --debug --operation pouring --detection-mode partial
```

Optional Phase 1 integration with an independent stop VAD. This mode retains
the existing Whisper API
behavior after a wake word; do not use it as an offline/API-free test:

```bash
env -u PYTHONPATH .venv/bin/python voice_dev/main.py run --enable-stop-detector --stop-model ko --stop-vad --stop-repeat 1 --debug --stop-operation pouring
```

With an interactive terminal, `state idle`, `state moving`, `state pouring`,
`state stopped`, `release`, and `quit` are test controls. In non-interactive
execution, use Ctrl+C to exit; no automatic stop release is performed.

## Diagnostics and privacy

Debug output aggregates processed frames, average frame-processing time,
candidate starts/cancellations, duplicate blocks, events, current sample
index, microphone RMS/Peak/dBFS and saturation, VAD probability summaries,
speech start/end, pre-roll sample range, duplicate/gap counts, and
queue/input overflow counts. Candidate and recognition text may
appear in the terminal when debug is enabled. The performance JSONL records
only allowlisted event metadata (event type, mode, candidate-to-event time,
and test operation); it does not record stop-recognizer text or audio.

The VAD remains a voice-activity detector, not speaker identification.
Classroom conversation can produce candidate speech and can be mistaken for
a stop utterance if Vosk returns an exact supported phrase. `STOP_POUR`'s
test-state gate does not identify the speaker or verify that a real robot is
pouring.

## Verification status

Verified locally:

- The configured Korean model loads and vocabulary IDs above were queried.
- The configured English model loads; `stop`, `enough`, and `[unk]` are
  present, and its restricted grammar was initialized.
- The current Vosk binding exposes partial-word timing configuration.
- Automated tests use mocked recognizers/frames and do not call the
  microphone or Whisper API.
- CLI parsing, source compilation, and the Phase 1 regression suite are
  checked by the project test commands.

Not verified here:

- Real-microphone recognition, speech accuracy, false-positive rate, latency,
  VAD false-positive/false-negative rates, classroom noise, or partial/final
  negation behavior.
- Any real ROS 2, robot, gripper, pouring, or physical safety behavior.

Suggested manual sequence: run `stop-test` in `IDLE` and `MOVING` and say
each supported `STOP` phrase; confirm `STOP_POUR` is ignored in `IDLE` and
`MOVING`, then accepted in `POURING`; compare `partial`, `stable` at each
duration, and `final`; try negative/mention examples and record both
misses and false triggers. Compare Korean VAD on/off, English grammar with
VAD on/off, and repeat thresholds 1/2/3 using the same phrase, distance, and
room conditions. Run `run --enable-stop-detector` separately only
after the independent local test, and confirm a stop during STT suppresses
the delayed command result. Keep the physical emergency stop available
throughout.

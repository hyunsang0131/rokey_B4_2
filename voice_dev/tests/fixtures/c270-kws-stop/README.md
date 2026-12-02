# C270 KWS and STOP replay fixture

These files copy the user-provided recording from
`/tmp/rokey-kws.WM0zq0/input`. The speaker reported roughly five
`Hello Rocky` utterances and zero spoken STOP commands. The KWS utterance
boundaries have no manual labels. The STOP label covers the common
20.74 seconds of both files. The microphone file has an additional 20 ms.

Run both tools from the repository root.

```bash
.venv/bin/python voice_dev/kws_wav_test.py \
  voice_dev/tests/fixtures/c270-kws-stop/mic.wav --rearm-comparison

.venv/bin/python voice_dev/stop_wav_test.py \
  voice_dev/tests/fixtures/c270-kws-stop/mic.wav \
  --labels voice_dev/tests/fixtures/c270-kws-stop/stop-labels.csv
```

For STOP scoring, label windows are `(start_s, end_s]` in audio seconds.
Use `stop` with the true command onset as the window start and include
trailing silence in the window. Use `negative` for audio without a STOP
command. The first detection delay is measured from the positive window
start. Events outside labeled windows are counted separately.

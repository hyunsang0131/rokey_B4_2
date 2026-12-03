"""Interactive speaker test for local TTS. All STOP states are simulated."""

import argparse
import logging
import time

from voice_core.tts_player import ASSET_DIR, STOP_NAMES, TTSPlayer


def mock_stop(player, name):
    generation = player.status().generation_id + 1
    print(f"[MOCK] {name} requested")
    if player.begin_stop(generation):
        print(f"[MOCK] {name} confirmed")
        return player.confirm_stop(name, generation)
    return False


def stop_test(player):
    player.interrupt()
    player.clear_queue()
    generation = player.status().generation_id + 1
    if not player.play("bring_cup", generation_id=generation):
        print("[MOCK] Could not queue test audio")
        return
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        status = player.status()
        if status.playing and status.current.generation_id == generation:
            player.play("accepted", generation_id=generation)
            print(f"[MOCK] STOP announcement queued={mock_stop(player, 'stop')}")
            print("[MOCK] Use status to inspect cancellation, discard, and playback events")
            return
        if any(event.request.generation_id == generation and event.kind == "failed"
               for event in player.events()):
            break
        time.sleep(0.01)
    print("[MOCK] Normal playback did not start; use status for details")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", help="sounddevice output device index or name")
    args = parser.parse_args()
    device = int(args.device) if args.device and args.device.isdecimal() else args.device
    logging.basicConfig(level=logging.WARNING)
    print("[MOCK] Local speaker diagnostic. No robot connection.")
    print("list | play NAME | interrupt | clear | status | stop-test | quit")
    player = TTSPlayer(device=device)
    last_event = 0
    try:
        while True:
            try:
                parts = input("tts> ").split()
            except (EOFError, KeyboardInterrupt):
                break
            if parts == ["quit"]:
                break
            if parts == ["list"]:
                print(" ".join(path.stem for path in sorted(ASSET_DIR.glob("*.wav"))))
            elif len(parts) == 2 and parts[0] == "play":
                name = parts[1]
                try:
                    accepted = (mock_stop(player, name) if name in STOP_NAMES else
                                player.play(name, generation_id=player.status().generation_id))
                    print(f"queued={accepted}")
                except ValueError as exc:
                    print(exc)
            elif parts == ["interrupt"]:
                print(f"cancel_requested={player.interrupt()}")
            elif parts == ["clear"]:
                print(f"discarded={player.clear_queue()}")
            elif parts == ["status"]:
                print(player.status())
                for event in player.events(after=last_event):
                    print(event)
                    last_event = event.sequence
            elif parts == ["stop-test"]:
                stop_test(player)
            elif parts:
                print("list | play NAME | interrupt | clear | status | stop-test | quit")
    finally:
        player.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

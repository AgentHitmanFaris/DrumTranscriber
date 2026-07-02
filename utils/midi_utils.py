import mido
import pandas as pd
from mido import Message, MidiFile, MidiTrack

# General MIDI Percussion Note Numbers
MIDI_NOTE_MAP = {
    'crash': 49,
    'hihat_c': 42,
    'kick_drum': 36,
    'ride': 51,
    'snare': 38,
    'tom_h': 50
}

def generate_midi(preds_df: pd.DataFrame, output_path: str = "transcription.mid", bpm: int = 120) -> str:
    """
    Generate a single-track MIDI file from drum predictions.

    :param preds_df: DataFrame containing 'time', 'prediction', and optionally 'confidence'
    :param output_path: Output file path for the .mid file
    :param bpm: Beats per minute for the MIDI timing
    :return: The output file path
    """
    mid = MidiFile()
    track = MidiTrack()
    mid.tracks.append(track)

    ticks_per_beat = mid.ticks_per_beat  # typically 480

    if preds_df.empty:
        mid.save(output_path)
        return output_path

    # Sort predictions by time just in case
    if 'time' not in preds_df.columns or 'prediction' not in preds_df.columns:
        raise ValueError("DataFrame must contain 'time' and 'prediction' columns")

    preds_df = preds_df.sort_values(by='time').copy()

    events = []
    for _, row in preds_df.iterrows():
        hit_time = float(row['time'])
        label = row['prediction']

        # Parse confidence if available to determine velocity
        confidence = row.get('confidence', 0.8)
        if isinstance(confidence, str) and confidence.endswith('%'):
            velocity = int((float(confidence[:-1]) / 100) * 127)
        else:
            try:
                conf_val = float(confidence)
                if conf_val <= 1.0:
                    velocity = int(conf_val * 127)
                else:
                    velocity = int((conf_val / 100.0) * 127) if conf_val > 1.0 else 100
            except ValueError:
                velocity = 100

        velocity = max(1, min(127, velocity))
        note = MIDI_NOTE_MAP.get(label, 36)  # Default to Kick if not found

        # Calculate absolute ticks
        beats = hit_time * (bpm / 60.0)
        abs_tick = int(beats * ticks_per_beat)

        # Channel 9 (0-indexed 9 is MIDI Channel 10, the percussion channel)
        events.append({'type': 'note_on', 'note': note, 'velocity': velocity, 'abs_tick': abs_tick})
        # Add a short note_off event
        events.append({'type': 'note_off', 'note': note, 'velocity': 0, 'abs_tick': abs_tick + int(ticks_per_beat * 0.1)})

    # Sort events by absolute tick
    events.sort(key=lambda x: (x['abs_tick'], 0 if x['type'] == 'note_off' else 1))

    last_tick = 0
    for ev in events:
        delta = ev['abs_tick'] - last_tick
        track.append(Message(ev['type'], note=ev['note'], velocity=ev['velocity'], time=delta, channel=9))
        last_tick = ev['abs_tick']

    mid.save(output_path)
    return output_path

"""Are the files of a song ready for any DAW?   daw_files.py <song folder>
One clip per MIDI file: type 0, one track, one channel, right tempo, ends on a bar. Stems: same start, same length, together they are the song."""
import json, sys
from pathlib import Path
import mido, numpy as np, soundfile as sf
d = Path(sys.argv[1]); song = json.loads((d / 'song.json').read_text('utf8')); bad = 0; bpm = song['bpm']


def check(ok, what):
    global bad
    bad += not ok; print('ok ' if ok else 'BAD', what)


def midi(path, one):
    m = mido.MidiFile(path); tempo = [e.tempo for t in m.tracks for e in t if e.type == 'set_tempo']; ticks = [sum(e.time for e in t) for t in m.tracks]; chans = [{e.channel for e in t if e.type == 'note_on'} for t in m.tracks]; on = {}; hang = 0
    for i, t in enumerate(m.tracks):
        for e in t:
            if e.type == 'note_on' and e.velocity: hang += on.get((i, e.note), 0) > 0; on[i, e.note] = on.get((i, e.note), 0) + 1
            elif e.type in ('note_off', 'note_on'): on[i, e.note] = on.get((i, e.note), 0) - 1
    good = len(tempo) == 1 and abs(mido.tempo2bpm(tempo[0]) - bpm) < .01 and all(abs(k / m.ticks_per_beat / 4 - round(k / m.ticks_per_beat / 4)) < .001 for k in ticks) and len(set(ticks)) == 1 and not hang and not any(on.values()) and all(len(c) <= 1 for c in chans)
    return good and (m.type == 0 and len(m.tracks) == 1 if one else m.type == 1 and len({min(c) for c in chans if c}) == sum(map(bool, chans))), f'{Path(path).name}: {len(m.tracks)} track(s), {sum(sum(e.type == "note_on" for e in t) for t in m.tracks)} notes, {ticks[0] / m.ticks_per_beat / 4:g} bars'


lengths = set(); total = 0
for p, q in song['parts'].items():
    if q['midi']:
        for k in ('midi_file', 'loop_file'): check(*midi(q[k], True))
    x, sr = sf.read(q['stem'], dtype='float32', always_2d=True); lengths.add((len(x), sr, x.shape[1])); total = total + x
if 'all_midi_file' in song: check(*midi(song['all_midi_file'], False)); check(*midi(song['all_loop_file'], False))
check(len(lengths) == 1, f'all stems the same length: {lengths}'); o = sf.read(d / 'Original.wav', dtype='float32', always_2d=True)[0]
if len(song['parts']) > 3 and len(o) == len(total): print('    left out of the stems: %.1f dB under the song' % (-10 * np.log10(np.mean((o - total) ** 2) / np.mean(o ** 2) + 1e-12)))
sys.exit(bad)

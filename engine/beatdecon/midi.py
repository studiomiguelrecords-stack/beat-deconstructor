"""MIDI files. Sure notes on channel 1, doubtful ones on channel 2."""
import mido
from .audio import SR

DOUBT, PPQ = .35, 960


def events(notes, bpm):
    """[(tick, on?, channel, pitch, vel)] without notes that overlap themselves."""
    beat = lambda t: int(round(max(0., t) * bpm / 60 * PPQ)); out = []; last = {}
    for q in sorted(notes, key=lambda q: q['t']):
        a, b = beat(q['t']), beat(q['end']); ch = int(q['sure'] < DOUBT); p = q['pitch']
        if p in last and last[p][1] > a: last[p][1] = a
        n = [a, max(b, a + 30), ch, p, q['vel']]; last[p] = n; out.append(n)
    ev = []
    for a, b, ch, p, v in out:
        if b > a: ev += [(a, 1, ch, p, v), (b, 0, ch, p, 0)]
    return sorted(ev)


def _track(name, notes, bpm):
    t = mido.MidiTrack([mido.MetaMessage('track_name', name=name)]); now = 0
    for a, on, ch, p, v in events(notes, bpm):
        t.append(mido.Message('note_on' if on else 'note_off', channel=ch, note=p, velocity=v, time=a - now)); now = a
    return t


def write(path, parts, bpm):
    """parts: {name: notes}"""
    m = mido.MidiFile(type=1, ticks_per_beat=PPQ)
    m.tracks.append(mido.MidiTrack([mido.MetaMessage('set_tempo', tempo=mido.bpm2tempo(bpm)), mido.MetaMessage('time_signature', numerator=4, denominator=4)]))
    for name, notes in parts.items(): m.tracks.append(_track(name, notes, bpm))
    m.save(str(path))

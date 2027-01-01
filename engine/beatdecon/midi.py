"""MIDI files that open the same way in every DAW."""
import mido
from .audio import SR

DOUBT, PPQ = .35, 480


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


def _head(bpm): return [mido.MetaMessage('set_tempo', tempo=mido.bpm2tempo(bpm)), mido.MetaMessage('time_signature', numerator=4, denominator=4)]


def _track(name, notes, bpm, long, ch, head=()):
    """long: the clip ends here, on a bar line, also when the last bars are empty."""
    t = mido.MidiTrack([mido.MetaMessage('track_name', name=name), *head]); now = 0; end = int(round(long * bpm / 60 * PPQ))
    for a, on, _, p, v in events(notes, bpm): a = min(a, end); t.append(mido.Message('note_on' if on else 'note_off', channel=ch, note=p, velocity=v, time=a - now)); now = a
    t.append(mido.MetaMessage('end_of_track', time=end - now)); return t


def one(path, part, notes, bpm, long):
    """One part, one track, one channel: every DAW makes exactly one clip of it, FL Studio one channel."""
    m = mido.MidiFile(type=0, ticks_per_beat=PPQ); m.tracks.append(_track(part.capitalize(), notes, bpm, long, 0, _head(bpm))); m.save(str(path))


def all_(path, parts, bpm, long):
    """parts: {name: notes}. Every part is its own track on its own channel, because some DAWs sort by track and some by channel."""
    m = mido.MidiFile(type=1, ticks_per_beat=PPQ); names = list(parts)
    for i, p in enumerate(names): m.tracks.append(_track(p.capitalize(), parts[p], bpm, long, i, _head(bpm) if i == 0 else ()))
    m.save(str(path))

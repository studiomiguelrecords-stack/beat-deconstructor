# Beat Deconstructor: design (approved 31 December 2026)

**Why:** paste a link, get the beat back as stems with matching MIDI, swap the sounds, carry on in REAPER or FL Studio.

**Goals:** YouTube and SoundCloud links, files; Spotify links only find the song's name. Stems: vocals, bass, guitar, piano, other,
kick, snare, hats, percussion. MIDI per stem, doubtful notes marked. Closest replacement sounds from own folders and free packs.
Ready REAPER session; drag and drop for FL Studio. No API and no keys.
**Not:** breaking Spotify's protection, automatic searching on Freesound (its rules block it), promising perfect MIDI.

**Approaches considered:** VST3 window + separate engine (picked: works inside the DAW, a crash in the engine can't take the DAW down);
standalone app only (simpler, but outside the DAW); everything in C++ (small, but the models would need porting).

**Shape:** `engine/` is Python (own environment in `engine/env`, models in `engine/models`), started by the plugin, one command at a time,
answers as JSON lines. The state of a song is `song.json` in its folder. `plugin/` is JUCE and only shows and plays.
All files of a song start on a bar line, so everything dropped at bar 1 lines up.
**Doubtful notes** are on MIDI channel 2, sure ones on channel 1.
**Rights:** each online sound keeps its link and licence in `Sources.csv`; no clear free licence means NOT CLEARED.

## Version 2 (1 January 2027)
**Why:** the user asked for the best splitter and MIDI conversion, in a way not done before, with nothing to think about while using it.
**Splitter:** BS-RoFormer SW, six stems in one go, on the graphics card (`roformer.py`, own code, plain weights only). Demucs is gone.
**The idea: a beat repeats itself.** Every round of a loop is another recording of the same notes, so:
- `judge.py`: many candidate notes are found (three listening pitches), then each is judged by its sound, its neighbours' overtones and what the
  other rounds play at that place. For drums the sound of a stroke is also averaged over the same place in all bars that are alike.
- `own.py`: all strokes of a drum are laid on top of each other, to the sample. What they share is the clean one-shot, the rest is leakage.
- `loops.py`: finds the most complete loop and the sections of the song.
**Learned from:** beats made by `tests/song.py` with FL's own one-shots and instruments, whose notes are known. A part of the sounds is never used for learning, only for tests.
**Left out:** MuScriptor (stronger on full mixes by its makers' numbers; non-commercial, and its licence must be accepted by the user with an account).
**Measured** on ten made-up songs with sounds it never learned from, whole chain, version 1 -> 2 (1 = perfect): kick .84 -> .98, snare .90 -> .99,
hats .69 -> .84, percussion .05 -> .61, bass .96 -> .95, chords and melody .53 -> .77. Stems in dB: drums 16 -> 19, bass 21 -> 23, rest 9 -> 16. Not judged by ear yet.

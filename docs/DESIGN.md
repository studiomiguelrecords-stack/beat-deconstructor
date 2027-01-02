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

## Version 3 (1 January 2027)
**Why:** the user found version 2 too slow and its notes hardly usable, instruments mixed up, and wanted to take only a part of a song and only some tracks.
**Measured first:** version 2 took 185 s for a beat of 1:53 (split 83, drums 67, tempo 17, notes 12). On harder pieces, with sounds nearer to real beats, its notes scored only .27 to .52.
**Own ears instead of Basic Pitch, the judge and the drum averages** (`ears.py`, `listen.py`): three small networks for notes, drum hits and the split of the drum stem,
taught only on pieces that `tools/school.py` makes, so every note is known. They are ours, so they can be in this project.
**The user chooses first:** a link is only looked at, then come In, Out and WAV / MIDI for each track. Of a page longer than half an hour only the part is downloaded.
**For every DAW** (`midi.py`): one part is one track on one channel, MIDI and WAV start and end on bar lines, the part's name comes first in the file's name.
**Effects are samples, not notes** (`fx.py`): sliding sounds, noise and lone shouts are found in the stems, cut out once however often they repeat, and their notes are left out of the MIDI.
**A pitch meter checks the bass** (`settle` in `listen.py`): it puts right a wrong settled pitch, holds notes on and splits an 808 that is struck again. It hears about .1 s late, so starts stay with the ear.
**Real trackouts** (`tools/trackouts.py`): Slakh2100 (Manilow et al., CC BY 4.0) is streamed and only a short piece of every part kept.
**Tried and left out:** following a note's own envelope back to its start (worse on all three groups of test songs; only for fading sounds, with the beat grid as judge: no gain, it finds the wrong notes), DrumSep (335 MB, slow, little better than version 2),
ByteDance's piano transcriber (.60 on mixed real parts against .84 for our ear; equal, .95, on pianos).
**Meta's Stem Fission** (small, MIT) was measured on ten beats against BS-RoFormer SW, in dB: drums 19.8 to 19.4, bass 24.2 to 23.1, rest 17.9 to 16.8. Both mixed half and half: 20.3, 24.4, 17.8.
The MIDI does not gain from it (kick .99 .99, snare .97 .98, hats .84 .82, percussion .57 .56, bass .98 .97, chords .83 .84 for the mix and ours), one beat of ten gets a bad rest, and it takes five times as long on a 4 GB card. So it stays out.
**How the ears are tested:** on Slakh2100's own test songs, none of which is used for learning. Every note of every usable part counts, also of the parts our ear hears badly (an earlier test had left those out
and looked better than it was: .80 instead of .67). `tests/real_parts.py` does it in a minute. The answers are never corrected. Other songs, held back from learning, choose the best moment of the training.
**Some basses in the trackouts sound an octave above their MIDI** (the sampler folds what is below its range). In the learning data `trackouts.py octaves` puts that right, by the partials alone.
**Learned the hard way:** a GTX 16 card makes NaN of half precision, so listening runs in full precision. A softmax share that has sunk to nothing gets no signal from a loss on the sound:
`teach_cut.py` also teaches who owns each spot. Long training heats a laptop: `Cool` in `teach.py` holds the card near 78 C.

### Two ears that vote (2 January 2027)
**Why:** on full songs YourMT3+ (Chang et al. 2024, Apache 2.0) hears far more than our networks, on beats far less. So both listen and vote (`agree` in `listen.py`, rules then in `ears/votes.json`).
A note can be heard by our ear (O: sure, o: less sure), by YourMT3+ in the whole song (w) and in the stem (s). For every mix of votes the table says whether to believe it.
If YourMT3+ confirms too little of what our ear heard in a part, it mishears that sound and our ear decides alone.
**Chosen on** 12 songs of Slakh2100, 12 of MDB Drums and 10 made beats; each source counts the same, and one with fewer than 100 true hits of a part has no say. Our own ear stays unless something else is clearly better (.005).
The made beat of `tests/fresh_pc.py` showed that a first choice lost half of a soft bass and then kicks; that led to the limit and to the .005. So that beat is no independent test any more.
**Scored once** on 24, 11 and 10 other songs; average of the sources (bass: note names on Slakh, since its samplers often sound an octave up):

| | vote | our ear | YourMT3+ whole song | YourMT3+ stem |
|---|---|---|---|---|
| kick | .967 | .966 | .847 | .924 |
| snare | .892 | .890 | .787 | .801 |
| closed hat | .787 | .759 | .590 | .536 |
| open hat | .560 | .425 | .349 | .299 |
| crash | .505 | .067 | .566 | .527 |
| percussion | .496 | .496 | .372 | .431 |
| bass | .836 | .814 | .547 | .519 |
| chords, melody | .748 | .650 | .604 | .666 |

**Worse than our ear alone** on made beats: bass .88 (was .96), percussion .60 (.69), crash .06 (.67, 8 hits). **Worse than YourMT3+ alone** on crashes, and on the 24 Slakh songs by themselves on every part (chords .76 to .74, bass .85 to .80 by note name).
**Rivals on the same 24 songs:** dettato (stem): kick .92, snare .88 (first printed as .67: its snare is often written as two drums at once, and that was counted as a mistake), closed .83, open .48, crash .44, percussion .06, bass .83 by note name (on the whole song .49 as written, ours .47), chords .71. ADT_STR (stem): .87, .83, .38, .07, .03, .19. Each with its own settings; its drum classes are put into our six.
**Not compared:** paid programs (no legal free trial without an account), MuScriptor. **Not tested:** voices (our ear alone), songs with guitar and piano in stems of their own.
**Tried and left out:** YourMT3+ on the song without drums (no gain, a quarter more time), a formula that weighs both ears (worse than voting), Basic Pitch (last in an earlier test).
**The drum stem in four** measures 6 dB (kick), 9 (snare), 7 (hats) and 2 (percussion) on four made beats: good enough to hear each part, not clean.
**Speed:** a beat of 1:53 takes 127 s on a GTX 1650: split 57, YourMT3+ 60.
MDB Drums (Southall et al. 2017, CC BY-NC-SA) was only used to test; nothing of it is in this project.

### A judge over four networks (2 January 2027)
**Why:** the user asked for the best networks and for combinations of them. New ears: dettato (KobiMusic, Apache 2.0) on each stem, and the sister of YourMT3+ (same makers and licence, trained with shifted pitch) on the whole song.
**How:** `agree` in `listen.py`, rules in `ears/judge.json`. For every note: who heard it, how sure our ear was, and how far the ears agree in this part and in the whole song. Kick, snare, closed hat, percussion, bass and chords have learnt weights (logistic regression); open hat and crash keep a table of votes, which was better.
For kick, bass and chords a further vote can never count against a note. A free judge dropped 10 of the 24 kicks of `tests/fresh_pc.py`.
dettato has no say on percussion (it invents hits), the sister only on hats, crash and percussion.
**Chosen on** the same 34 songs as before, always scored on a song the weights had not seen; cut-offs too. So that beat of `fresh_pc.py` is no independent test.
**Final score** (scored once, settings frozen before): 76 full Slakh songs and 20 made beats never used before, and the 11 MDB recordings already used once for 3.0.0. F1, mean of the kinds of music; in brackets Slakh / MDB / beats.

| | 3.0.0 | now | 90 % range of the gain |
|---|---|---|---|
| kick | .966 | .977 (.956 / .977 / .997) | +.005 to +.016 |
| snare | .873 | .895 (.907 / .882 / .895) | -.003 to +.043 |
| closed hat | .799 | .816 (.878 / .667 / .904) | -.025 to +.067 |
| open hat | .619 | .628 (.805 / .450 / .631) | -.035 to +.071 |
| crash | .488 | .593 (.553 / .633 / too few) | -.004 to +.238 |
| percussion | .532 | .587 (.726 / .311 / .723) | +.017 to +.118 |
| bass | .892 | .928 (.857 / - / .999) | +.018 to +.058 |
| chords, melody | .832 | .841 (.782 / - / .901) | -.003 to +.019 |

Sure gains: kick, percussion, bass. **Worse than 3.0.0:** on beats snare (.918 to .895), closed hat (.914 to .904) and open hat (.767 to .631); crash on Slakh (.582 to .553); percussion on MDB (.388 to .311).
**One network alone is better than the judge:** the sister on crash (.657). Known only from these final songs, so not changed; to be tried next on new songs.
On `fresh_pc.py` 12 percussion hits are written where none is played. Without the sister there were none, but percussion was worse on the choosing songs (.710 against .753).
**Cost:** one more network of 190 MB, Setup downloads 760 MB more, and a 16 second beat on a PC without a graphics card takes about 9 to 10 minutes instead of 7.
**Time on this PC** (GTX 1650): 4:00 song 11 minutes, about 7 before; each of the five YourMT3+ passes takes 40 to 55 seconds.
**Sample finder** (`tests/samples.py`, 51 songs, unchanged code): 158 of 204 added effects found, 2 false finds.
**Tried and left out:** MuScriptor medium (weights not for commercial use): no gain on ten beats (within .005), weak on the 4 of 12 full songs it heard before it was stopped; real drums not tried. The sister on the stems: not tried on songs.

### New rules for crash, open hat and snare on fresh songs (2 January 2027)
**Why:** crash and open hat were the weak parts. New learnt rules looked better on the songs used so far (crash .593 to .638, snare .895 to .905, open hat .628 to .646), so they were frozen and scored once on songs nobody had used.
**Songs:** 100 pieces of STAR Drums drawn by lot and its 14 usable whole songs (Weber, Uhle, Müller, Lang 2025; real music, its drums played again by sampled drum kits), and 40 made beats (241 to 280). The rule was written down before: a part changes when the mean of the three groups is better.
The whole songs come from MUSDB18, which the splitter and dettato may know. 99 songs were heard on a processor, 15 on a graphics card; the numbers differ a little.

| F1 | whole songs, old / new | pieces, old / new | beats, old / new | mean, old / new | decision |
|---|---|---|---|---|---|
| snare | .860 / .833 | .835 / .823 | .920 / .968 | .871 / .875 | new |
| open hat | .413 / .184 | .535 / .342 | .618 / .817 | .522 / .448 | old stays |
| crash, ride | .626 / .562 | .562 / .469 | .065 / .093 | .418 / .375 | old stays |

**So crash and open hat are not better than before, and the new snare is a little worse on the STAR songs** (-.027 and -.011) and better on beats (+.048). Probably the new rules had learnt too much from a few kinds of music.
Not changed, here for the first time on these songs (whole songs / pieces): kick .982 / .961, closed hat .680 / .796, percussion .515 / .398. They were not printed for the 40 beats.
The sister alone on crash, which had looked better before, is not: .503 / .402 / .055, mean .320.
**dettato alone is better than the judge on open hats:** .595 / .639 / .522, mean .585. Seen only in this score, so not changed; it needs other songs first. 5935 pieces of STAR are still unused.

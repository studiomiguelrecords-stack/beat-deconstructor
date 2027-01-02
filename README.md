# Beat Deconstructor
Paste a link or drop a song. You get stems, MIDI for each stem and sounds to replace the originals.

## Start
Windows 10 or 11, 64 bit, 10 GB free. An NVIDIA card with 4 GB or more makes it much faster (about 8 times in our test).

1. Download the zip from [Releases](../../releases/latest) and unpack it.
2. Close your DAW and double-click `Setup.cmd`. It fetches up to 4 GB once, then Windows asks for permission to install the plugin.
3. Scan for plugins. Beat Deconstructor is an instrument (VST3). Without a DAW: `Plugin files\Beat Deconstructor.exe`.

Windows may warn about an unknown publisher, because the files are not signed. To repair it or to update yt-dlp, run `Setup.cmd` again.

![The window](docs/pictures/window.png)

**На български:** свали zip-а от [Releases](../../releases/latest), разархивирай го, затвори DAW-а и пусни `Setup.cmd`. Първия път тегли до 4 GB. После сканирай за плъгини, сложи Beat Deconstructor като инструмент и постави линк. Избери начало и край (In / Out) и кои тракове искаш като WAV или MIDI, и натисни **Take it apart**. После влачи файловете в FL Studio, Ableton или REAPER на такт 1.

## Use
1. Paste a YouTube, SoundCloud or Spotify link, or drop a file. A Spotify link only finds the name: choose the match from the list.
2. Choose **In** and **Out** on the bar (or type the times), and for every track **WAV**, **MIDI** or both. Your choice of tracks is remembered. Press **Take it apart**.
   On a GTX 1650 a beat of 1:53 took 2:07; longer when the card gets hot, because then it rests. Without a card count on 15 to 20 minutes for every minute of music. A short part is done much sooner.
3. **Original** and **New beat** switch the whole beat. **Loop** plays the best 4 or 8 bars; while it is on, the MIDI you drag is only that loop.
   **Original / New sound** in a row switches one part. The slider under it makes fewer or more notes.
4. Click the sound's name for other sounds: the song's own drum, cleaned (also in `Own sounds`), your own, free ones from the net, Freesound, a copied link or a file.

**Samples:** a siren, a riser or a shout is no note, so it is cut out as a sample: drag it from the strip at the bottom. **Download all samples** copies every sound into your Downloads folder: these effects, the song's own drums and the sound for each MIDI part.

**Into your DAW:** set the project to the BPM shown, then drag **WAV**, **MIDI** or **Sound** of a part to bar 1, or **All WAV** / **All MIDI**. All files start on a bar line and have the same length.
Every MIDI file is one track on one channel, so each makes one clip.
- **FL Studio** (tested in FL 20): drag **WAV** onto the playlist. Drag **MIDI** onto a channel in the channel rack; the playlist does not take MIDI. For all parts at once: File > Import > MIDI file, then **All parts** from the song's `MIDI` folder. Tempo and track names come along.
- **Ableton Live** (not tested by us): you can also drag from the song's folder.
- **REAPER**: press **Open in REAPER**.

Orange notes are doubtful: check them by ear.
Songs are saved in `Music\Beat Deconstructor`. `Sources.csv` in `New sounds` says where each sound came from and its licence. NOT CLEARED means: don't release it.
Add your sample folders in `%LOCALAPPDATA%\Beat Deconstructor\engine\sound folders.txt`.

## Limits
- MIDI is never perfect. Kick and snare are strongest; cymbals, open hats, percussion and full chords need fixing by hand. See the scores below.
- Percussion is sometimes written where none was played.
- Open and closed hats are sometimes mixed up (about 1 in 15 in tests). The new hat sound is one sound for both.
- The new instruments play one sample over all notes, so far from its own note it sounds less natural.
- The tempo can come out double or half (166 for 83). The notes still fit; use the BPM shown.
- A drum cleaned from the song is still from the song: NOT CLEARED.
- Use songs you have the rights to.
- **The splitter model is not in this download.** Setup fetches it from its own page. Its makers state no licence, so use it for yourself and do not pass it on.

## How good are the notes?
Share of notes right, found and not invented together (F score, 1 = perfect, within 50 ms). Songs the networks never learned from and that were not used for any choice. Everything went through the splitter first.

| | 24 full songs (Slakh2100) | 11 real drum recordings (MDB Drums) | 10 beats made for testing |
|---|---|---|---|
| Kick | .94 | .98 | .99 |
| Snare | .85 | .84 | .98 |
| Closed hat | .82 | .64 | .90 |
| Open hat | .61 | .32 | .76 |
| Crash and ride | .62 | .39 | .06 (only 8 hits) |
| Percussion | .51 | .38 | .60 |
| Bass | .47, or .80 when the octave is ignored | | .88 |
| Chords and melody | .74 | | .75 |

The bass of Slakh2100 often sounds an octave above its written MIDI, so the truth lies between the two numbers. On the same 24 songs the free tools dettato and ADT_STR were not better on any part, except dettato on the snare (.88) and the bass (.49, or .83 when the octave is ignored). YourMT3+ alone is better on nearly every part of those 24 songs, but much worse on beats. Paid programs were not compared.

## Parts from others
Setup fetches: [BS-RoFormer SW](https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed) (no licence stated), PyTorch, NumPy, SciPy, [Transformers](https://github.com/huggingface/transformers) (Apache 2.0), [einops](https://github.com/arogozhnikov/einops) (MIT), [yt-dlp](https://github.com/yt-dlp/yt-dlp), [deno](https://github.com/denoland/deno) (MIT), [ffmpeg](https://github.com/yt-dlp/FFmpeg-Builds).

The listening networks were partly taught with [Slakh2100](https://zenodo.org/records/4599666) (Manilow, Wichern, Seetharaman, Le Roux, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). No sound of it is in this download.
[YourMT3+](https://huggingface.co/spaces/mimbres/YourMT3) by Sungkyun Chang and others (Apache 2.0) listens along with our own networks. Its code is in `engine/beatdecon/yourmt3`, unchanged. Setup fetches its weights from our Releases page: the makers' own, with only the parts for training taken out.

Inside: [JUCE 9](https://github.com/juce-framework/JUCE) (AGPL). The layout of `roformer.py` follows [Phil Wang's BS-RoFormer](https://github.com/lucidrains/BS-RoFormer) (MIT). The note and drum networks in `engine/beatdecon/ears` are our own. They learned from pieces made with own synths, FL Studio's sounds, [MuseScore_General](https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/) (MIT) and the [Surge synthesizer set](https://zenodo.org/records/4677097) by Turian et al. (CC BY 4.0). No sound of these is inside.
The list of free sounds points to [VCSL](https://github.com/sgossner/VCSL) (CC0).

## For developers
`docs/DESIGN.md` has the idea and the measurements. Build: `plugin\scripts\build.ps1 -BuildDir C:\bdec`. The finished plugin goes in `Plugin files`.
Tests: `tests\measure.py`, `tests\stems.py`, `tests\daw_files.py` and `tests\reaper_check.py`; `plugin_test` is built with the plugin. The test songs are made from FL Studio's own sounds, which are not in this project.

## Licence
[AGPL-3.0](LICENSE)

# Beat Deconstructor
Paste a link or drop a song. You get stems, MIDI for each stem and sounds to replace the originals.

## Start
Windows 10 or 11, 64 bit, 10 GB free. An NVIDIA card with 4 GB or more makes it much faster (about 8 times in our test).

1. Download the zip from [Releases](../../releases/latest) and unpack it.
2. Close your DAW and double-click `Setup.cmd`. It fetches up to 4 GB once, then Windows asks for permission to install the plugin.
3. Scan for plugins. Beat Deconstructor is an instrument (VST3). Without a DAW: `Plugin files\Beat Deconstructor.exe`.

Windows may warn about an unknown publisher, because the files are not signed. To repair it or to update yt-dlp, run `Setup.cmd` again.

![The window](docs/pictures/window.png)

**На български:** свали zip-а от [Releases](../../releases/latest), разархивирай го, затвори DAW-а и пусни `Setup.cmd`. Първия път тегли до 4 GB. После сканирай за плъгини, сложи Beat Deconstructor като инструмент и постави линк.

## Use
1. Paste a YouTube or Spotify link: it starts by itself. For SoundCloud press **Take it apart**. Or drop a file. On a GTX 1650 a 2-minute song takes about 2.5 minutes, a 3.5-minute one about 7. Without a card count on about 12 minutes for every minute of music.
   A Spotify link only finds the name: choose the match from the list.
2. **Original** and **New beat** switch the whole beat. **Loop** plays the best 4 or 8 bars; while it is on, the MIDI you drag is only that loop.
   **Original / New sound** in a row switches one part. The slider under it makes fewer or more notes.
3. Click the sound's name for other sounds: the song's own drum, cleaned (also in `Own sounds`), your own, free ones from the net, Freesound, a copied link or a file.
4. **REAPER:** Open in REAPER. **FL Studio:** drag Stem, MIDI or Sound to bar 1, with the project at the BPM shown.

Orange notes are doubtful: check them by ear. In the MIDI files they are on channel 2.
Songs are saved in `Music\Beat Deconstructor`. `Sources.csv` in `New sounds` says where each sound came from and its licence. NOT CLEARED means: don't release it.
Add your sample folders in `%LOCALAPPDATA%\Beat Deconstructor\engine\sound folders.txt`.

## Limits
- MIDI is never perfect. Kick, snare and bass are strongest; percussion, soft pads and layered synths need fixing by hand.
- Open and closed hats are sometimes mixed up (about 1 in 15 in tests). The new hat sound is one sound for both.
- The new instruments play one sample over all notes, so far from its own note it sounds less natural.
- The tempo can come out double or half (166 for 83). The notes still fit; use the BPM shown.
- A drum cleaned from the song is still from the song: NOT CLEARED.
- Use songs you have the rights to.
- **The splitter model is not in this download.** Setup fetches it from its own page. Its makers state no licence, so use it for yourself and do not pass it on.

## Parts from others
Setup fetches: [BS-RoFormer SW](https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed) (no licence stated), [Basic Pitch](https://github.com/spotify/basic-pitch) (Apache 2.0), PyTorch, ONNX Runtime, NumPy, SciPy, [yt-dlp](https://github.com/yt-dlp/yt-dlp), [ffmpeg](https://github.com/yt-dlp/FFmpeg-Builds).
Inside: [JUCE 9](https://github.com/juce-framework/JUCE) (AGPL). The layout of `roformer.py` follows [Phil Wang's BS-RoFormer](https://github.com/lucidrains/BS-RoFormer) (MIT). The list of free sounds points to [VCSL](https://github.com/sgossner/VCSL) (CC0).

## For developers
`docs/DESIGN.md` has the idea and the measurements. Build: `plugin\scripts\build.ps1 -BuildDir C:\bdec`. The finished plugin goes in `Plugin files`.
Tests: `tests\measure.py`, `tests\stems.py` and `tests\reaper_check.py`; `plugin_test` is built with the plugin. The test songs are made from FL Studio's own sounds, which are not in this project.

## Licence
[AGPL-3.0](LICENSE)

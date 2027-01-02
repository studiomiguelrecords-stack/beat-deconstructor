// plugin_test <song folder> <picture folder>: the plugin's own code without a DAW. Plays, jumps, runs the engine, draws the window.
#define NOMINMAX
#include <windows.h>
#include "../plugin/Source/Processor.h"
#include <juce_audio_utils/juce_audio_utils.h>
#include <iostream>

static int bad = 0;
static void check (bool ok, const juce::String& what) { std::cout << (ok ? "ok   " : "BAD  ") << what << std::endl; bad += ! ok; }
static void pump (int ms) { const auto end = juce::Time::getMillisecondCounter() + (juce::uint32) ms; while (juce::Time::getMillisecondCounter() < end) { MSG m; while (PeekMessageW (&m, nullptr, 0, 0, PM_REMOVE)) { TranslateMessage (&m); DispatchMessageW (&m); } juce::Thread::sleep (2); } }
static void picture (juce::AudioProcessorEditor& e, const juce::File& f) { pump (150); f.deleteFile(); juce::FileOutputStream o (f); juce::PNGImageFormat().writeImageToStream (e.createComponentSnapshot (e.getLocalBounds(), true, 1.0f), o); }

/// Plays in real time, like a host.
static juce::AudioBuffer<float> listen (Processor& p, double rate, double seconds, int block = 480)
{
    juce::AudioBuffer<float> all (2, (int) (rate * seconds)), b (2, block); juce::MidiBuffer m; all.clear(); const auto t0 = juce::Time::getMillisecondCounterHiRes();
    for (int i = 0; i + block <= all.getNumSamples(); i += block)
    {
        p.processBlock (b, m); for (int c = 0; c < 2; ++c) all.copyFrom (c, i, b, c, 0, block);
        while (juce::Time::getMillisecondCounterHiRes() - t0 < 1000.0 * (i + block) / rate) pump (1);
    }
    return all;
}

int main (int n, char** a)
{
    juce::ScopedJuceInitialiser_GUI gui; juce::ArgumentList args (n, a); const juce::File song (args[0].text), out (args[1].text);
    Processor p; p.prepareToPlay (44100, 480);
    { std::unique_ptr<juce::AudioProcessorEditor> e (p.createEditor()); picture (*e, out.getChildFile ("1 empty.png")); }
    check (listen (p, 44100, 0.2).getMagnitude (0, 4000) == 0.0f, "silent without a song");
    p.openSong (song); check (p.song != nullptr && ! p.song->parts.empty(), "song opens"); if (! p.song) return 1; pump (400);

    // All stems together are the song.
    p.player.seek (2.0); pump (200); p.player.play (true); const auto got = listen (p, 44100, 3.0);
    juce::AudioFormatManager f; f.registerBasicFormats(); std::unique_ptr<juce::AudioFormatReader> r (f.createReaderFor (song.getChildFile ("Original.wav"))); juce::AudioBuffer<float> want (2, 44100 * 5); r->read (&want, 0, want.getNumSamples(), 0, true, true);
    int best = 0; double top = -1e9; const int from = 60000;
    for (int lag = 80000; lag < 100000; ++lag) { double s = 0; for (int i = 0; i < 6000; i += 3) { const double d = got.getSample (0, from + i) - want.getSample (0, from + i + lag); s -= d * d; } if (s > top) { top = s; best = lag; } }
    double diff = 0, power = 1e-12, holes = 0; for (int i = 0; i < 40000; ++i) { const double w = want.getSample (0, from + i + best), g = got.getSample (0, from + i); diff += (w - g) * (w - g); power += w * w; holes += g == 0.0 && std::abs (w) > 0.01; }
    check (10 * std::log10 (diff / power) < -40, "stems together equal the song: " + juce::String (10 * std::log10 (diff / power), 1) + " dB, holes " + juce::String (holes));
    check (std::abs (p.player.position() - 5.0) < 0.3, "position after 3 s from 2 s: " + juce::String (p.player.position(), 2));

    for (auto& q : p.song->parts) p.setHeard (q.id, false, false);
    pump (300); listen (p, 44100, 0.4); check (listen (p, 44100, 0.3).getMagnitude (0, 12000) < 1.0e-6f, "everything off is silent");
    p.setHeard ("kick", true, true); double kick = 4.0; for (auto& q : p.song->parts) if (q.id == "kick" && ! q.notes.empty()) kick = q.notes.front().start; p.player.seek (juce::jmax (0.0, kick - 0.2)); pump (200); check (listen (p, 44100, 1.5).getMagnitude (0, 60000) > 0.01f, "new kick is heard");
    for (double rate : { 48000.0, 96000.0 }) { p.prepareToPlay (rate, 480); pump (100); p.player.seek (1.0); pump (200); listen (p, rate, 1.0); check (std::abs (p.player.position() - 2.0) < 0.3, "right speed at " + juce::String (rate) + ": " + juce::String (p.player.position(), 2)); }
    p.player.play (false); listen (p, 96000, 0.2); check (listen (p, 96000, 0.1).getMagnitude (0, 9000) == 0.0f, "stop stops");
    p.player.seek (p.song->seconds - 0.5); pump (200); p.player.play (true); listen (p, 96000, 1.2); check (! p.player.isPlaying(), "stops at the end");

    // Loop and the whole-beat switch
    p.prepareToPlay (44100, 480); pump (100); p.setLoop (true);
    if (p.song->loopTo > p.song->loopFrom)
    {
        const double len = p.song->loopTo - p.song->loopFrom; p.player.seek (p.song->loopTo - 0.7); pump (200); p.player.play (true); listen (p, 44100, 1.5); const double want2 = p.song->loopFrom + 0.8;
        check (std::abs (p.player.position() - want2) < 0.3 && p.player.isPlaying(), "the loop goes round: at " + juce::String (p.player.position(), 2) + ", expected " + juce::String (want2, 2) + " of " + juce::String (len, 2));
        check (juce::File (p.song->allLoopMidi).existsAsFile(), "loop MIDI is there"); for (auto& q : p.song->parts) check (juce::File (q.midi).existsAsFile() && juce::File (q.stem).existsAsFile(), q.id + " has its files");
    }
    p.setLoop (false); p.setAll (true); check (p.allNew(), "new beat on"); pump (200); check (listen (p, 44100, 0.5).getMagnitude (0, 20000) > 0.001f, "new beat is heard"); p.setAll (false); check (! p.allNew(), "original on"); p.player.play (false);

    // Save, reopen
    juce::MemoryBlock state; p.getStateInformation (state); { Processor q; q.setStateInformation (state.getData(), (int) state.getSize()); pump (100); check (q.song != nullptr && q.song->title == p.song->title, "a saved project brings the song back"); }
    { Processor q; q.setStateInformation ("rubbish", 7); check (q.song == nullptr, "a broken state does nothing"); }

    std::unique_ptr<juce::AudioProcessorEditor> e (p.createEditor()); for (auto& q : p.song->parts) p.setHeard (q.id, true, q.id == "kick" || q.id == "hats"); picture (*e, out.getChildFile ("2 song.png"));
    e->setSize (860, 480); picture (*e, out.getChildFile ("3 small.png")); e->setSize (980, 720);

    { const auto all = p.song->samples(); const auto to = p.song->saveSamples (out); const auto got2 = to.findChildFiles (juce::File::findFiles, true, "*.wav"); check (! all.empty() && to.isDirectory() && got2.size() == (int) all.size(), "download all samples: " + juce::String ((int) p.song->clips.size()) + " effects, " + juce::String (got2.size()) + " files of " + juce::String ((int) all.size())); if (to.isAChildOf (out)) to.deleteRecursively(); }
    for (auto& q : p.song->parts) if (! q.notes.empty()) check (juce::File (q.soundFile).existsAsFile(), q.id + " has a sample for its MIDI: " + q.soundName);

    // The engine, through the plugin
    const auto before = p.song->parts[0].soundName; p.start ({ "use", song.getFullPathName(), "kick", before == p.song->parts[0].choices[2].name ? "0" : "2" }); check (p.busy, "engine starts"); pump (700); picture (*e, out.getChildFile ("4 busy.png"));
    for (int i = 0; i < 60 && p.busy; ++i) pump (500);
    check (! p.busy && ! p.problem && p.song->parts[0].soundName != before, "another kick: " + before + " -> " + p.song->parts[0].soundName + " (" + p.message + ")");
    p.start ({ "make", "nonsense" }); for (int i = 0; i < 40 && p.busy; ++i) pump (250); check (p.problem, "a wrong link says: " + p.message);
    p.start ({ "make", song.getChildFile ("Original.wav").getFullPathName() }); pump (3500); const auto t = juce::Time::getMillisecondCounter(); p.cancel(); check (! p.busy && juce::Time::getMillisecondCounter() - t < 3000, "Stop stops the engine"); pump (300);
    p.look (song.getChildFile ("Original.wav").getFullPathName()); for (int i = 0; i < 60 && p.busy; ++i) pump (250);
    check (p.pending != nullptr && std::abs (p.pending->seconds - p.song->seconds) < 0.1, "looking first gives the length"); if (p.pending == nullptr) return 1;
    p.pending->from = 5; p.pending->to = 15; for (auto& w : p.wants) w.wav = w.midi = false; p.makePending(); check (p.problem && ! p.busy, "no track chosen says: " + p.message);
    juce::String tune ("other"); for (auto* c : { "guitar", "piano", "other" }) for (auto& q : p.song->parts) if (q.id == c) tune = c;       // the chords of a song may be in any of these
    int tuneAt = 0; for (auto& w : p.wants) { const juce::String id (w.id); w.midi = id == "kick" || id == tune; w.wav = id == tune; }
    for (int i = 0; i < (int) p.wants.size(); ++i) if (tune == p.wants[(size_t) i].id) tuneAt = i;
    p.sendChangeMessage(); pump (100); e->setSize (980, 720); picture (*e, out.getChildFile ("6 setup.png")); e->setSize (860, 480); picture (*e, out.getChildFile ("7 setup small.png")); e->setSize (980, 720);
    { juce::MemoryBlock s2; p.getStateInformation (s2); Processor q; q.setStateInformation (s2.getData(), (int) s2.getSize()); check (! q.wants[1].midi && q.wants[(size_t) tuneAt].wav && ! q.wants[0].wav, "the choice of tracks is remembered"); }
    const auto firstSong = p.song->folder; p.makePending(); for (int i = 0; i < 4800 && p.busy; ++i) pump (250);      // without a graphics card it takes minutes
    check (! p.problem && p.song->folder != firstSong && p.song->seconds > 9.9 && p.song->seconds < 14.0 && p.song->parts.size() == 2, "a part of the song, kick and melody only: " + juce::String (p.song->seconds, 1) + " s, " + juce::String ((int) p.song->parts.size()) + " parts (" + p.message + ")");
    for (auto& q : p.song->parts) check (q.wantsWav == (q.id == tune) && juce::File (q.midi).existsAsFile(), q.id + " as chosen"); picture (*e, out.getChildFile ("8 part.png")); if (p.song->folder != firstSong) p.song->folder.deleteRecursively(); p.openSong (firstSong);
    p.candidates = { { "Artist - A Song (Official Audio)", "Artist", "https://www.youtube.com/watch?v=x", "YouTube", 184 }, { "A Song", "Somebody", "https://soundcloud.com/x/y", "SoundCloud", 190 } }; p.sendChangeMessage(); picture (*e, out.getChildFile ("5 choose.png"));
    p.start ({ "make", "nonsense" }); e.reset();            // closing the window while it works
    std::cout << (bad ? "FAILED " : "all fine ") << bad << std::endl; return bad;
}

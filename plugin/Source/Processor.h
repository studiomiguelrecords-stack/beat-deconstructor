#pragma once
#include "Player.h"
#include <juce_audio_processors/juce_audio_processors.h>
#include <array>

struct Note { double start, end; int pitch, velocity; bool sure; };
struct Choice { juce::String name, licence, use; int match = 0; bool online = false; };
struct Part
{
    juce::String id, soundName, soundUse, soundFile, stem, played, midi, loopMidi; bool wantsWav = true, wantsMidi = true;
    std::vector<Note> notes; std::vector<Choice> choices; double sensitivity = 0.5;
};
/// A siren, a shout, a riser: a sound of the song that is no note.
struct Clip { juce::String name; juce::File file; };
struct Song
{
    juce::File folder; juce::String title, key, session, allMidi, allLoopMidi; double bpm = 0, seconds = 0, loopFrom = 0, loopTo = 0; std::vector<Part> parts; std::vector<std::pair<double, juce::String>> sections; std::vector<Clip> clips;
    /// Every single sound: the clips, the samples that play the MIDI and the song's own drums, each with the folder it belongs in.
    std::vector<std::pair<juce::String, juce::File>> samples() const;
    /// Copies them all into a new folder in there and returns it; not a folder if it failed.
    juce::File saveSamples (const juce::File& where) const;
    static std::unique_ptr<Song> read (const juce::File& folder);
};
/// A song that was looked at but not yet taken apart: here the user chooses the part and the tracks.
struct Pending { juce::String source, title; double seconds = 0, from = 0, to = 0; };
/// The tracks to make, each as WAV, as MIDI or both. The same order as in the engine.
struct Want { const char* id; bool wav = true, midi = true; };
struct Candidate { juce::String title, by, link, where; int seconds = 0; };

class Processor final : public juce::AudioProcessor, public juce::ChangeBroadcaster
{
public:
    Processor();
    ~Processor() override;

    // What the window does. Message thread.
    void start (juce::StringArray command);            ///< One command of the engine. Ignored while another one works.
    void look (const juce::String& source);           ///< Name and length of a link or file, then the window asks what to make.
    void makePending();                               ///< Takes the chosen part and tracks apart.
    void cancel();
    void openSong (const juce::File& folder);
    void setHeard (const juce::String& part, bool on, bool newSound);
    void setAll (bool newSounds);                     ///< The whole beat with the original or the new sounds.
    bool allNew() const;
    void setLoop (bool on);
    bool loops() const                               { return looping; }
    bool isOn (const juce::String& part) const        { return ! off.contains (part); }
    bool usesNew (const juce::String& part) const     { return newer.contains (part); }
    static juce::File engineFolder();
    static juce::File songsFolder();

    std::unique_ptr<Song> song; std::vector<Candidate> candidates; std::unique_ptr<Pending> pending;
    std::array<Want, 9> wants { { { "kick" }, { "snare" }, { "hats" }, { "percussion" }, { "bass" }, { "guitar" }, { "piano" }, { "other" }, { "vocals" } } };
    bool busy = false; double progress = 0; juce::String message { "Paste a link or drop a song here." }; bool problem = false;
    Player player;

    // The host
    void prepareToPlay (double rate, int) override     { player.prepare (rate); }
    void releaseResources() override {}
    void processBlock (juce::AudioBuffer<float>&, juce::MidiBuffer&) override;
    using AudioProcessor::processBlock;
    bool isBusesLayoutSupported (const BusesLayout& l) const override;
    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override                    { return true; }
    const juce::String getName() const override        { return "Beat Deconstructor"; }
    bool acceptsMidi() const override                  { return false; }
    bool producesMidi() const override                 { return false; }
    double getTailLengthSeconds() const override       { return 0; }
    int getNumPrograms() override                      { return 1; }
    int getCurrentProgram() override                   { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override   { return {}; }
    void changeProgramName (int, const juce::String&) override {}
    void getStateInformation (juce::MemoryBlock&) override;
    void setStateInformation (const void*, int) override;

private:
    class Work;
    void heard (int job, const juce::var& line);
    void ended (int job);
    void refreshPlayer();
    std::unique_ptr<Work> work; int job = 0; bool answered = false;
    juce::StringArray off, newer; bool looping = false;
    juce::CriticalSection stateLock; juce::String savedFolder; // the host may ask for the state on any thread
    JUCE_DECLARE_WEAK_REFERENCEABLE (Processor)
};

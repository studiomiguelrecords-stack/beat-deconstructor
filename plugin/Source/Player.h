#pragma once
#include <juce_audio_formats/juce_audio_formats.h>
#include <atomic>

/// Plays any mix of the song's files. A background thread reads and mixes; the audio thread only takes finished samples from a ring.
class Player final : private juce::Thread
{
public:
    Player();
    ~Player() override;

    struct Line { juce::File file; bool on = true; };

    void setLines (std::vector<Line>);      ///< Message thread. Keeps the position.
    void prepare (double hostRate);         ///< Not while render runs.
    void render (juce::AudioBuffer<float>&) noexcept; ///< Audio thread.

    void play (bool shouldPlay) { playing = shouldPlay; notify(); }
    bool isPlaying() const { return playing; }
    void seek (double seconds);
    void setLoop (double from, double to) { loopFrom = from; loopTo = to; } ///< Seconds. to <= from: no loop.
    double position() const { return heard.load(); }
    double length() const { return seconds.load(); }

private:
    void run() override;
    struct Open { juce::File file; std::unique_ptr<juce::AudioFormatReader> reader; float gain = 0.0f; bool on = true; };

    juce::CriticalSection lock;             // message thread and background thread only
    std::vector<Line> wanted;
    std::atomic<bool> changed { false }, playing { false };
    std::atomic<double> seekTo { -1.0 }, heard { 0.0 }, seconds { 0.0 }, rate { 44100.0 };
    std::atomic<double> loopFrom { 0.0 }, loopTo { 0.0 };
    std::atomic<int> asked { 0 }, answered { 0 }; // a jump: everything older is thrown away
    juce::AbstractFifo fifo { 1 << 15 };
    juce::AudioBuffer<float> ring { 2, 1 << 15 };
    std::atomic<double> writtenUpTo { 0.0 };
    float fade = 0.0f;                      // audio thread
};

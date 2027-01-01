#include "Player.h"

Player::Player() : juce::Thread ("Beat Deconstructor player") { startThread(); }
Player::~Player() { stopThread (4000); }

void Player::setLines (std::vector<Line> lines)
{
    { const juce::ScopedLock l (lock); wanted = std::move (lines); }
    changed = true; notify();
}

void Player::prepare (double hostRate)
{
    rate = hostRate > 0 ? hostRate : 44100.0;
    seek (heard.load());
}

void Player::seek (double s) { seekTo = juce::jlimit (0.0, juce::jmax (0.0, seconds.load()), s); ++asked; notify(); }

void Player::render (juce::AudioBuffer<float>& out) noexcept
{
    const int n = out.getNumSamples(), channels = juce::jmin (2, out.getNumChannels());
    if (answered.load() != asked.load()) { fade = 0.0f; return; }  // the background thread is jumping
    const bool on = playing.load();
    if ((! on && fade <= 0.0f) || channels == 0) return;
    const int ready = juce::jmin (n, fifo.getNumReady());
    int a, an, b, bn; fifo.prepareToRead (ready, a, an, b, bn);
    const float step = 1.0f / 256.0f; int done = 0;
    for (const auto [start, count] : { std::pair (a, an), std::pair (b, bn) })
        for (int i = 0; i < count; ++i, ++done)
        {
            fade = juce::jlimit (0.0f, 1.0f, fade + (on ? step : -step));
            for (int c = 0; c < channels; ++c) out.addSample (c, done, ring.getSample (c, start + i) * fade);
        }
    fifo.finishedRead (ready);
    if (ready < n) fade = 0.0f;
    double now = writtenUpTo.load() - fifo.getNumReady() / rate.load(); const double from = loopFrom.load(), to = loopTo.load();
    if (to > from && now < from && writtenUpTo.load() >= from && writtenUpTo.load() < from + 0.5) now += to - from;   // still playing the end of the last round
    heard = juce::jmax (0.0, now);
}

void Player::run()
{
    juce::AudioFormatManager formats; formats.registerBasicFormats();
    std::vector<Open> open; juce::int64 at = 0; double fileRate = 44100.0; juce::int64 total = 0;
    juce::LagrangeInterpolator resample[2]; juce::AudioBuffer<float> mix, part, made (2, 1024); int seen = 0;

    while (! threadShouldExit())
    {
        if (changed.exchange (false))
        {
            std::vector<Line> lines; { const juce::ScopedLock l (lock); lines = wanted; }
            for (auto& o : open) o.on = false;
            for (auto& l : lines)
            {
                auto it = std::find_if (open.begin(), open.end(), [&] (auto& o) { return o.file == l.file; });
                if (it != open.end()) { it->on = l.on; continue; }
                if (! l.on) continue;
                if (std::unique_ptr<juce::AudioFormatReader> r { formats.createReaderFor (l.file) }) open.push_back ({ l.file, std::move (r), 0.0f, true });
            }
            if (lines.empty()) open.clear();
            total = 0; for (auto& o : open) { total = juce::jmax (total, o.reader->lengthInSamples); fileRate = o.reader->sampleRate; }
            if (total > 0 || lines.empty()) seconds = (double) total / fileRate;
        }
        if (const int now = asked.load(); now != seen)
        {
            // The audio thread leaves the ring alone until `answered` catches up.
            seen = now; at = (juce::int64) (juce::jmax (0.0, seekTo.load()) * fileRate);
            wait (12); fifo.reset(); for (auto& r : resample) r.reset();
            writtenUpTo = (double) at / fileRate; heard = writtenUpTo.load(); answered = now;
        }
        if (! playing || open.empty() || fifo.getNumReady() > (int) (0.16 * rate.load()) || fifo.getFreeSpace() < 1100) { wait (playing ? 8 : 60); continue; }
        if (at >= total && total > 0) { if (fifo.getNumReady() == 0) { playing = false; seekTo = 0.0; ++asked; } else wait (8); continue; }

        constexpr int block = 512; const double ratio = fileRate / rate.load();
        const int need = (int) std::ceil (block * ratio) + 8;
        mix.setSize (2, need, false, false, true); part.setSize (2, need, false, false, true); mix.clear();
        for (auto& o : open)
        {
            const float to = o.on ? 1.0f : 0.0f;
            if (o.gain == 0.0f && to == 0.0f) continue;
            part.clear(); o.reader->read (&part, 0, need, at, true, true);
            for (int c = 0; c < 2; ++c) mix.addFromWithRamp (c, 0, part.getReadPointer (c), need, o.gain, to);
            o.gain = to;
        }
        std::erase_if (open, [] (auto& o) { return ! o.on && o.gain == 0.0f; });
        int used = 0; for (int c = 0; c < 2; ++c) used = resample[c].process (ratio, mix.getReadPointer (c), made.getWritePointer (c), block);
        at += used;
        if (const auto from = (juce::int64) std::llround (loopFrom.load() * fileRate), to = (juce::int64) std::llround (loopTo.load() * fileRate); to > from && at >= to) at = from + (at - to) % (to - from);
        int a, an, b, bn; fifo.prepareToWrite (block, a, an, b, bn);
        for (int c = 0; c < 2; ++c) { if (an) ring.copyFrom (c, a, made, c, 0, an); if (bn) ring.copyFrom (c, b, made, c, an, bn); }
        fifo.finishedWrite (an + bn); writtenUpTo = (double) at / fileRate;
    }
}

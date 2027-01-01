#include "Processor.h"

/// FL Studio's playlist takes no MIDI, its channels do.
static juce::String howToDrag()
{
    if (juce::PluginHostType().isFruityLoops()) return "Drag WAV onto the playlist at bar 1, MIDI onto a channel in the channel rack.";
    return "Drag WAV, MIDI or sounds into your DAW at bar 1, or open the session in REAPER.";
}

std::unique_ptr<Song> Song::read (const juce::File& folder)
{
    const auto j = juce::JSON::parse (folder.getChildFile ("song.json"));
    if (! j.isObject()) return {};
    auto s = std::make_unique<Song>();
    s->folder = folder; s->title = j["title"].toString(); s->key = j["key"].toString(); s->session = j["session"].toString(); s->allMidi = j["all_midi_file"].toString(); s->allLoopMidi = j["all_loop_file"].toString(); s->bpm = j["bpm"]; s->seconds = j["seconds"];
    for (const auto* id : { "kick", "snare", "hats", "percussion", "bass", "guitar", "piano", "other", "vocals" })
    {
        const auto p = j["parts"][id];
        if (! p.isObject()) continue;
        Part q; q.id = id; q.stem = p["stem"].toString(); q.played = p["new"].toString(); q.sensitivity = p["sens"]; q.midi = p["midi_file"].toString(); q.loopMidi = p["loop_file"].toString(); q.wantsWav = p.getProperty ("wav", true); q.wantsMidi = p.getProperty ("midi", true);
        q.soundName = p["sound"]["name"].toString(); q.soundUse = p["sound"]["use"].toString(); q.soundFile = p["sound"]["file"].toString();
        if (auto* a = p["notes"].getArray()) for (auto& n : *a) q.notes.push_back ({ n["t"], n["end"], n["pitch"], n["vel"], (double) n["sure"] >= 0.35 });
        if (auto* a = p["choices"].getArray()) for (auto& c : *a) q.choices.push_back ({ c["name"].toString(), c["licence"].toString(), c["use"].toString(), c["match"], c["link"].toString().isNotEmpty() });
        s->parts.push_back (std::move (q));
    }
    if (auto* a = j["loop"].getArray(); a != nullptr && a->size() == 2 && s->bpm > 0) { const double bar = 240.0 / s->bpm; s->loopFrom = (double) (*a)[0] * bar; s->loopTo = juce::jmin (s->seconds, s->loopFrom + (double) (*a)[1] * bar); }
    if (auto* a = j["sections"].getArray()) for (auto& c : *a) if (auto* q = c.getArray(); q != nullptr && q->size() == 2) s->sections.emplace_back ((double) (*q)[0], (*q)[1].toString());
    if (auto* a = j["samples"].getArray()) for (auto& c : *a) if (const juce::File f (c["file"].toString()); f.existsAsFile()) s->clips.push_back ({ c["name"].toString(), f });
    return s;
}

std::vector<std::pair<juce::String, juce::File>> Song::samples() const
{
    std::vector<std::pair<juce::String, juce::File>> all; for (auto& c : clips) all.emplace_back ("Effects and voices", c.file);
    for (auto& p : parts) if (p.soundFile.isNotEmpty() && juce::File (p.soundFile).existsAsFile()) all.emplace_back ("Sounds for the MIDI", juce::File (p.soundFile));
    auto own = folder.getChildFile ("Own sounds").findChildFiles (juce::File::findFiles, false, "*.wav"); own.sort(); for (auto& f : own) all.emplace_back ("Drums from the song", f);
    return all;
}

juce::File Song::saveSamples (const juce::File& where) const
{
    const auto all = samples(); if (all.empty()) return {};
    const auto to = where.getNonexistentChildFile (juce::File::createLegalFileName (title).substring (0, 60).trim() + " samples", "");
    for (auto& s : all) { const auto d = to.getChildFile (s.first); if (d.createDirectory().failed() || ! s.second.copyFileTo (d.getChildFile (s.second.getFileName()))) return {}; }
    const auto list = folder.getChildFile ("New sounds/Sources.csv"); if (list.existsAsFile()) list.copyFileTo (to.getChildFile ("Sounds for the MIDI/Sources.csv"));
    return to;
}

/// Runs the engine as its own program and passes on its lines. If it fails, the DAW is not touched.
class Processor::Work final : private juce::Thread
{
public:
    Work (Processor& p, int number, juce::StringArray c) : Thread ("Beat Deconstructor engine"), owner (&p), id (number), command (std::move (c)) { startThread(); }
    ~Work() override { signalThreadShouldExit(); process.kill(); stopThread (5000); }

private:
    void run() override
    {
        const auto send = [this] (juce::var v) { juce::MessageManager::callAsync ([o = owner, n = id, v] { if (o != nullptr) o->heard (n, v); }); };
        if (process.start (command, juce::ChildProcess::wantStdOut))
        {
            juce::MemoryOutputStream line; char c[512];
            while (! threadShouldExit())
            {
                const int n = process.readProcessOutput (c, 1);         // waits for the first letter, so progress shows at once
                if (n <= 0) break;
                if (c[0] != '\n') { line.write (c, 1); continue; }
                auto v = juce::JSON::parse (line.toUTF8()); line.reset();
                if (v.isObject()) send (v);
            }
        }
        juce::MessageManager::callAsync ([o = owner, n = id] { if (o != nullptr) o->ended (n); });
    }
    juce::WeakReference<Processor> owner; const int id; const juce::StringArray command; juce::ChildProcess process;
};

Processor::Processor() : AudioProcessor (BusesProperties().withOutput ("Output", juce::AudioChannelSet::stereo())) {}
Processor::~Processor() { work.reset(); }

juce::File Processor::engineFolder()
{
    const auto set = juce::SystemStats::getEnvironmentVariable ("BEATDECON_ENGINE", {});
    if (set.isNotEmpty()) return juce::File (set);
    const auto own = juce::File::getSpecialLocation (juce::File::userDocumentsDirectory).getChildFile ("Studio Projects/Beat Deconstructor/engine");      // where it is made
    return own.getChildFile ("run.py").existsAsFile() ? own : juce::File::getSpecialLocation (juce::File::windowsLocalAppData).getChildFile ("Beat Deconstructor/engine");   // where Setup puts it
}

juce::File Processor::songsFolder()
{
    const auto set = juce::SystemStats::getEnvironmentVariable ("BEATDECON_SONGS", {});
    return set.isNotEmpty() ? juce::File (set) : juce::File::getSpecialLocation (juce::File::userHomeDirectory).getChildFile ("Music/Beat Deconstructor");
}

void Processor::start (juce::StringArray command)
{
    if (busy) return;
    const auto python = engineFolder().getChildFile ("env/Scripts/python.exe"), run = engineFolder().getChildFile ("run.py");
    candidates.clear(); answered = false; problem = false;
    if (! python.existsAsFile() || ! run.existsAsFile())
    {
        problem = true; message = "The engine is missing. Run Setup.cmd from the Beat Deconstructor folder."; sendChangeMessage(); return;
    }
    juce::StringArray full { python.getFullPathName(), "-I", run.getFullPathName() };
    for (auto c : command) full.add (c.removeCharacters ("\"\r\n").trim());
    busy = true; progress = 0; message = "Starting"; work.reset(); work = std::make_unique<Work> (*this, ++job, full); sendChangeMessage();
}

void Processor::look (const juce::String& source) { pending.reset(); start ({ "look", source }); }

void Processor::makePending()
{
    if (pending == nullptr || busy) return;
    juce::StringArray tracks; for (auto& w : wants) if (w.wav || w.midi) tracks.add (juce::String (w.id) + "=" + (w.wav ? "w" : "") + (w.midi ? "m" : ""));
    if (tracks.isEmpty()) { problem = true; message = "Choose at least one track, as WAV or as MIDI."; sendChangeMessage(); return; }
    juce::StringArray c { "make", pending->source, "--parts", tracks.joinIntoString (",") };
    if (pending->from > 0.05) c.addArray ({ "--from", juce::String (pending->from, 2) });
    if (pending->to > 0 && pending->to < pending->seconds - 0.05) c.addArray ({ "--to", juce::String (pending->to, 2) });
    start (c);
}

void Processor::cancel()
{
    if (! busy) return;
    ++job; work.reset(); busy = false; message = "Stopped."; sendChangeMessage();
}

void Processor::heard (int number, const juce::var& v)
{
    if (number != job) return;
    if (v.hasProperty ("text")) { progress = v["share"]; message = v["text"].toString(); }
    if (v.hasProperty ("error")) { answered = true; problem = true; message = v["error"].toString(); }
    if (v.hasProperty ("done"))
    {
        answered = true; const auto d = v["done"]; message = d["note"].toString().isNotEmpty() ? d["note"].toString() : "Done. " + howToDrag();
        if (d.hasProperty ("folder")) { pending.reset(); openSong (juce::File (d["folder"].toString())); }
        if (d.hasProperty ("look"))
        {
            const double n = d["seconds"]; pending = std::make_unique<Pending> (Pending { d["look"].toString(), d["title"].toString(), n, juce::jlimit (0.0, juce::jmax (0.0, n - 4.0), (double) d["start"]), n });
            message = "Choose the part and the tracks, then press Take it apart.";
        }
        if (auto* a = d["choose"].getArray())
        {
            message = "Which one is it? Spotify's own sound is protected, so choose where to take it from.";
            for (auto& c : *a) candidates.push_back ({ c["title"].toString(), c["by"].toString(), c["link"].toString(), c["where"].toString(), c["seconds"] });
        }
    }
    sendChangeMessage();
}

void Processor::ended (int number)
{
    if (number != job) return;
    busy = false;
    if (! answered) { problem = true; message = "The engine stopped without an answer. Try again."; }
    sendChangeMessage();
}

void Processor::openSong (const juce::File& folder)
{
    auto s = Song::read (folder);
    if (s == nullptr) { problem = true; message = "This song folder can't be read: " + folder.getFullPathName(); sendChangeMessage(); return; }
    if (song == nullptr || song->folder != folder) { player.play (false); player.setLines ({}); player.setLoop (0, 0); looping = false; player.seek (0); off.clear(); newer.clear(); }
    if (! busy) { problem = false; message = howToDrag(); }
    song = std::move (s); { const juce::ScopedLock l (stateLock); savedFolder = folder.getFullPathName(); }
    refreshPlayer(); setLoop (looping);
}

void Processor::setLoop (bool on)
{
    looping = on && song != nullptr && song->loopTo > song->loopFrom;
    player.setLoop (looping ? song->loopFrom : 0.0, looping ? song->loopTo : 0.0);
    if (looping && (player.position() < song->loopFrom || player.position() >= song->loopTo)) player.seek (song->loopFrom);
    sendChangeMessage();
}

void Processor::setAll (bool newSounds)
{
    if (song == nullptr) return;
    off.clear(); newer.clear();
    if (newSounds) for (auto& p : song->parts) if (p.played.isNotEmpty() && p.id != "vocals") newer.add (p.id);          // the singer stays
    refreshPlayer(); sendChangeMessage();
}

bool Processor::allNew() const
{
    if (song == nullptr) return false;
    int n = 0; for (auto& p : song->parts) if (p.played.isNotEmpty() && p.id != "vocals") { ++n; if (! usesNew (p.id)) return false; }
    return n > 0;
}

void Processor::setHeard (const juce::String& part, bool on, bool newSound)
{
    off.removeString (part); newer.removeString (part);
    if (! on) off.add (part);
    if (newSound) newer.add (part);
    refreshPlayer(); sendChangeMessage();
}

void Processor::refreshPlayer()
{
    std::vector<Player::Line> lines;
    if (song != nullptr)
        for (auto& p : song->parts)
        {
            const bool second = usesNew (p.id) && p.played.isNotEmpty();
            lines.push_back ({ juce::File (second ? p.played : p.stem), isOn (p.id) });
        }
    player.setLines (std::move (lines));
}

void Processor::processBlock (juce::AudioBuffer<float>& b, juce::MidiBuffer& m)
{
    juce::ScopedNoDenormals quiet; b.clear(); m.clear(); player.render (b);
}

bool Processor::isBusesLayoutSupported (const BusesLayout& l) const
{
    const auto o = l.getMainOutputChannelSet(); return o == juce::AudioChannelSet::stereo() || o == juce::AudioChannelSet::mono();
}

void Processor::getStateInformation (juce::MemoryBlock& to)
{
    juce::ValueTree t ("BEATDECONSTRUCTOR"); { const juce::ScopedLock l (stateLock); t.setProperty ("song", savedFolder, nullptr); }
    juce::String tracks; for (auto& w : wants) tracks << (w.wav ? '1' : '0') << (w.midi ? '1' : '0'); t.setProperty ("tracks", tracks, nullptr);
    juce::MemoryOutputStream s (to, false); t.writeToStream (s);
}

void Processor::setStateInformation (const void* data, int size)
{
    const auto t = juce::ValueTree::readFromData (data, (size_t) size);
    if (! t.hasType ("BEATDECONSTRUCTOR")) return;
    const auto folder = t["song"].toString(); { const juce::ScopedLock l (stateLock); savedFolder = folder; }
    if (const auto tracks = t["tracks"].toString(); tracks.length() == 2 * (int) wants.size()) for (size_t i = 0; i < wants.size(); ++i) { wants[i].wav = tracks[2 * (int) i] == '1'; wants[i].midi = tracks[2 * (int) i + 1] == '1'; }
    if (folder.isEmpty()) return;
    juce::WeakReference<Processor> me (this);
    const auto open = [me, folder] { if (me != nullptr) me->openSong (juce::File (folder)); };
    if (juce::MessageManager::existsAndIsCurrentThread()) open(); else juce::MessageManager::callAsync (open);
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Processor(); }

#include "Processor.h"
#include <juce_audio_utils/juce_audio_utils.h>

namespace
{
    const juce::Colour ground { 0xff101216 }, card { 0xff1a1d24 }, raised { 0xff272b35 }, line { 0xff3b4150 }, ink { 0xfff2f3f6 }, dim { 0xffa4abb9 }, accent { 0xff54d6a9 }, warn { 0xffffb14a };

    juce::Colour colourOf (const juce::String& p)
    {
        static const std::map<juce::String, juce::uint32> c { { "kick", 0xffe8685a }, { "snare", 0xfff0a446 }, { "hats", 0xffe6d65a }, { "percussion", 0xffa5cf5c }, { "bass", 0xff6493f0 },
                                                              { "guitar", 0xffc99263 }, { "piano", 0xff7ccbdc }, { "other", 0xffab84ec }, { "vocals", 0xffee74ae } };
        const auto i = c.find (p); return juce::Colour (i == c.end() ? 0xffffffff : i->second);
    }

    juce::Font font (float h, bool strong = false) { return juce::FontOptions ("Segoe UI", h, strong ? juce::Font::bold : juce::Font::plain); }
    juce::String clock (double s) { return juce::String ((int) s / 60) + ":" + juce::String ((int) s % 60).paddedLeft ('0', 2); }

    struct Look final : juce::LookAndFeel_V4
    {
        Look()
        {
            setColour (juce::TextEditor::backgroundColourId, card); setColour (juce::TextEditor::outlineColourId, line); setColour (juce::TextEditor::focusedOutlineColourId, accent);
            setColour (juce::TextEditor::textColourId, ink); setColour (juce::CaretComponent::caretColourId, accent); setColour (juce::PopupMenu::backgroundColourId, raised);
            setColour (juce::PopupMenu::textColourId, ink); setColour (juce::PopupMenu::highlightedBackgroundColourId, line); setColour (juce::PopupMenu::highlightedTextColourId, ink);
            setColour (juce::TextButton::textColourOffId, ink); setColour (juce::TextButton::textColourOnId, ground);
            setColour (juce::AlertWindow::backgroundColourId, card); setColour (juce::AlertWindow::textColourId, ink); setColour (juce::AlertWindow::outlineColourId, line);
        }
        void drawButtonBackground (juce::Graphics& g, juce::Button& b, const juce::Colour&, bool over, bool down) override
        {
            auto c = b.getToggleState() ? accent : raised; if (! b.isEnabled()) c = card; else if (down) c = c.darker (0.2f); else if (over) c = c.brighter (0.12f);
            g.setColour (c); g.fillRoundedRectangle (b.getLocalBounds().toFloat().reduced (0.5f), 5.0f);
            if (b.hasKeyboardFocus (false)) { g.setColour (accent); g.drawRoundedRectangle (b.getLocalBounds().toFloat().reduced (1.0f), 5.0f, 1.0f); }
        }
        juce::Font getTextButtonFont (juce::TextButton&, int h) override { return font (juce::jmin (15.0f, h * 0.55f)); }
        juce::Font getPopupMenuFont() override { return font (15.0f); }
        void drawLinearSlider (juce::Graphics& g, int x, int y, int w, int h, float at, float, float, juce::Slider::SliderStyle, juce::Slider& s) override
        {
            const float m = (float) y + h * 0.5f; g.setColour (line); g.fillRoundedRectangle ((float) x, m - 1.5f, (float) w, 3.0f, 1.5f);
            g.setColour (s.isEnabled() ? ink : line); g.fillEllipse (at - 6.0f, m - 6.0f, 12.0f, 12.0f);
        }
    };
}

/// Drag it into the DAW. A click shows the file in its folder.
class Handle final : public juce::Component, public juce::SettableTooltipClient
{
public:
    explicit Handle (juce::String t) : text (std::move (t)) { setTooltip ("Drag this into your DAW, at bar 1. Click to show the file."); setMouseCursor (juce::MouseCursor::DraggingHandCursor); }
    juce::File file; juce::StringArray files;              ///< files: several at once
    void refresh() { setEnabled (file.existsAsFile()); setAlpha (isEnabled() ? 1.0f : 0.3f); }
    void paint (juce::Graphics& g) override
    {
        auto r = getLocalBounds().toFloat().reduced (0.5f); g.setColour (isMouseOver() && isEnabled() ? raised : card); g.fillRoundedRectangle (r, 5.0f);
        g.setColour (line); g.drawRoundedRectangle (r, 5.0f, 1.0f); g.setColour (dim);
        for (int i = 0; i < 6; ++i) g.fillEllipse (7.0f + 4.0f * (i % 2), r.getCentreY() - 5.0f + 4.0f * (i / 2), 2.0f, 2.0f);
        g.setColour (ink); g.setFont (font (13.0f)); g.drawText (text, getLocalBounds().withTrimmedLeft (17), juce::Justification::centredLeft);
    }
    void mouseEnter (const juce::MouseEvent&) override { repaint(); }
    void mouseExit (const juce::MouseEvent&) override { repaint(); }
    void mouseDrag (const juce::MouseEvent& e) override
    {
        if (gone || e.getDistanceFromDragStart() < 5 || ! file.existsAsFile()) return;
        gone = true; juce::DragAndDropContainer::performExternalDragDropOfFiles (files.isEmpty() ? juce::StringArray (file.getFullPathName()) : files, false, this);
    }
    void mouseUp (const juce::MouseEvent& e) override { if (! gone && ! e.mouseWasDraggedSinceMouseDown() && file.existsAsFile()) file.revealToUser(); gone = false; }
private:
    juce::String text; bool gone = false;
};

class Row final : public juce::Component
{
public:
    Row (Processor& p, juce::String name, std::function<void (juce::String)> menu) : owner (p), id (std::move (name)), stem ("WAV"), midi ("MIDI"), sound ("Sound")
    {
        for (auto* c : std::initializer_list<juce::Component*> { &hear, &original, &fresh, &pick, &amount, &stem, &midi, &sound }) addAndMakeVisible (c);
        hear.setButtonText ("On"); original.setButtonText ("Original"); fresh.setButtonText ("New sound"); hear.setTooltip ("Hear this part"); pick.setTooltip ("Choose another sound");
        hear.onClick = [this] { owner.setHeard (id, ! owner.isOn (id), owner.usesNew (id)); };
        original.onClick = [this] { owner.setHeard (id, true, false); }; fresh.onClick = [this] { owner.setHeard (id, true, true); };
        pick.onClick = [this, menu] { menu (id); };
        amount.setSliderStyle (juce::Slider::LinearHorizontal); amount.setTextBoxStyle (juce::Slider::NoTextBox, true, 0, 0); amount.setRange (0, 1, 0.05); amount.setTooltip ("Fewer notes to the left, more notes to the right"); amount.setTitle (id + " notes, fewer or more");
        amount.onDragEnd = [this] { if (auto* q = part(); q && std::abs (q->sensitivity - amount.getValue()) > 0.01) owner.start ({ "notes", owner.song->folder.getFullPathName(), id, juce::String (amount.getValue(), 2) }); };
        refresh();
    }
    const Part* part() const { if (owner.song) for (auto& q : owner.song->parts) if (q.id == id) return &q; return nullptr; }
    void refresh()
    {
        const auto* q = part(); if (q == nullptr) return;
        const bool on = owner.isOn (id), newer = owner.usesNew (id) && q->played.isNotEmpty(), idle = ! owner.busy;
        hear.setToggleState (on, juce::dontSendNotification); original.setToggleState (on && ! newer, juce::dontSendNotification); fresh.setToggleState (on && newer, juce::dontSendNotification);
        fresh.setEnabled (q->played.isNotEmpty()); pick.setEnabled (idle && ! q->notes.empty()); amount.setEnabled (idle && q->wantsMidi);
        amount.setValue (q->sensitivity, juce::dontSendNotification); pick.setButtonText ((q->soundUse == "no" ? "NOT CLEARED: " : "") + (q->soundName.isEmpty() ? juce::String ("Choose a sound") : q->soundName.upToFirstOccurrenceOf (":", false, false).substring (0, 26)));
        const auto name = id.substring (0, 1).toUpperCase() + id.substring (1);
        const auto& mid = owner.loops() ? q->loopMidi : q->midi; stem.file = q->wantsWav ? juce::File (q->stem) : juce::File();
        midi.file = ! q->wantsMidi ? juce::File() : mid.isNotEmpty() ? juce::File (mid) : owner.song->folder.getChildFile ((owner.loops() ? "Loop/" : "MIDI/") + name + ".mid");      // songs of version 2.0 have no name for it
        sound.file = q->soundFile.isEmpty() ? juce::File() : juce::File (q->soundFile);
        for (auto* h : { &stem, &midi, &sound }) h->refresh();
        repaint();
    }
    void paint (juce::Graphics& g) override
    {
        const auto* q = part(); if (q == nullptr) return;
        auto r = getLocalBounds().toFloat().reduced (0, 2); g.setColour (card); g.fillRoundedRectangle (r, 6.0f);
        const auto c = colourOf (id); g.setColour (c); g.fillRoundedRectangle (r.removeFromLeft (4.0f), 2.0f);
        g.setColour (ink); g.setFont (font (16.0f, true)); g.drawText (id.substring (0, 1).toUpperCase() + id.substring (1), 14, 6, 90, 20, juce::Justification::centredLeft);
        int unsure = 0; for (auto& n : q->notes) unsure += ! n.sure;
        g.setColour (dim); g.setFont (font (12.5f)); g.drawText (q->wantsMidi ? juce::String ((int) q->notes.size()) + " notes" : juce::String ("WAV only"), 14, 26, 90, 15, juce::Justification::centredLeft);
        if (unsure) { g.setColour (warn); g.drawText (juce::String (unsure) + " to check", 14, 41, 90, 15, juce::Justification::centredLeft); }
        const auto roll = area.toFloat(); g.setColour (ground); g.fillRoundedRectangle (roll, 4.0f);
        if (q->notes.empty() || owner.song->seconds <= 0) return;
        const float px = roll.getWidth() / (float) owner.song->seconds;
        if (owner.song->loopTo > owner.song->loopFrom) { g.setColour (accent.withAlpha (owner.loops() ? 0.16f : 0.05f)); g.fillRect (roll.getX() + (float) owner.song->loopFrom * px, roll.getY(), (float) (owner.song->loopTo - owner.song->loopFrom) * px, roll.getHeight()); }
        g.setColour (line); for (auto& part_ : owner.song->sections) if (part_.first > 0) g.fillRect (roll.getX() + (float) part_.first * px, roll.getY(), 1.0f, roll.getHeight());
        int lo = 127, hi = 0; for (auto& n : q->notes) { lo = juce::jmin (lo, n.pitch); hi = juce::jmax (hi, n.pitch); }
        const float rows = (float) juce::jmax (4, hi - lo + 1), h = juce::jmin (6.0f, (roll.getHeight() - 6) / rows), base = roll.getCentreY() + h * (hi - lo + 1) * 0.5f, w = roll.getWidth() / (float) owner.song->seconds;
        for (auto& n : q->notes)
        {
            g.setColour (n.sure ? c.withMultipliedAlpha (0.45f + 0.55f * n.velocity / 127.0f) : warn);
            const juce::Rectangle<float> b (roll.getX() + (float) n.start * w, base - h * (n.pitch - lo + 1), juce::jmax (1.5f, (float) (n.end - n.start) * w - 0.5f), juce::jmax (1.5f, h - 0.5f));
            if (n.sure) g.fillRect (b); else g.drawRect (b, 1.0f);
        }
    }
    void paintOverChildren (juce::Graphics& g) override
    {
        if (const double s = owner.player.length(); s > 0) { g.setColour (ink.withAlpha (0.8f)); g.fillRect ((float) area.getX() + (float) (owner.player.position() / s) * area.getWidth(), (float) area.getY(), 1.0f, (float) area.getHeight()); }
    }
    void mouseDown (const juce::MouseEvent& e) override { if (area.contains (e.getPosition())) owner.player.seek (owner.player.length() * (e.x - area.getX()) / juce::jmax (1, area.getWidth())); }
    void resized() override
    {
        auto r = getLocalBounds().reduced (8, 7); r.removeFromLeft (98);
        auto drag = r.removeFromRight (70); r.removeFromRight (8); auto side = r.removeFromRight (232); r.removeFromRight (8); area = r;
        const int h = (drag.getHeight() - 4) / 3; stem.setBounds (drag.removeFromTop (h)); drag.removeFromTop (2); midi.setBounds (drag.removeFromTop (h)); drag.removeFromTop (2); sound.setBounds (drag);
        auto top = side.removeFromTop (25); hear.setBounds (top.removeFromLeft (42)); top.removeFromLeft (6); original.setBounds (top.removeFromLeft (84)); top.removeFromLeft (4); fresh.setBounds (top);
        side.removeFromTop (4); auto low = side; amount.setBounds (low.removeFromLeft (70)); low.removeFromLeft (6); pick.setBounds (low.withHeight (25));
    }
    juce::Rectangle<int> area;
private:
    Processor& owner; juce::String id; juce::TextButton hear, original, fresh, pick; juce::Slider amount; Handle stem, midi, sound;
};

/// Asks before the work starts: which part of the song, and which tracks as WAV or MIDI.
class Setup final : public juce::Component
{
public:
    explicit Setup (Processor& p) : owner (p)
    {
        for (auto* t : { &in, &out }) { addAndMakeVisible (t); t->setFont (font (16.0f)); t->setJustification (juce::Justification::centred); t->setInputRestrictions (8, "0123456789:."); t->onReturnKey = [this] { typed(); }; t->onFocusLost = [this] { typed(); }; }
        in.setTitle ("In point"); out.setTitle ("Out point");
        addAndMakeVisible (whole); whole.setButtonText ("Whole song"); whole.onClick = [this] { if (auto* q = owner.pending.get()) { q->from = 0; q->to = q->seconds; refresh(); } };
        const std::pair<const char*, int> sets[] { { "All tracks", 0 }, { "Only drums", 1 }, { "Only melody and bass", 2 }, { "None", 3 }, { "All WAV", 4 }, { "All MIDI", 5 } };
        for (auto& [name, n] : sets) { auto* b = quick.add (new juce::TextButton (name)); addAndMakeVisible (b); b->onClick = [this, n = n] { choose (n); }; }
        for (size_t i = 0; i < owner.wants.size(); ++i) for (int k = 0; k < 2; ++k)
        {
            auto* b = ticks.add (new juce::TextButton (k ? "MIDI" : "WAV")); addAndMakeVisible (b); b->setTitle (juce::String (owner.wants[i].id) + (k ? " MIDI" : " WAV"));
            b->onClick = [this, i, k] { auto& w = owner.wants[i]; (k ? w.midi : w.wav) ^= true; refresh(); };
        }
    }
    void refresh()
    {
        if (const auto* q = owner.pending.get()) { if (! in.hasKeyboardFocus (true)) in.setText (exact (q->from), false); if (! out.hasKeyboardFocus (true)) out.setText (exact (q->to), false); }
        for (size_t i = 0; i < owner.wants.size(); ++i) { ticks[(int) i * 2]->setToggleState (owner.wants[i].wav, juce::dontSendNotification); ticks[(int) i * 2 + 1]->setToggleState (owner.wants[i].midi, juce::dontSendNotification); }
        repaint();
    }
    /// Takes over what is typed, also without Return.
    void typed()
    {
        auto* q = owner.pending.get(); if (q == nullptr) return;
        const auto read = [] (const juce::String& t) { double v = 0; for (auto& p : juce::StringArray::fromTokens (t, ":", {})) v = v * 60 + p.getDoubleValue(); return v; };
        if (in.getText() != exact (q->from)) q->from = read (in.getText());
        if (out.getText() != exact (q->to)) q->to = read (out.getText());
        if (q->seconds > 0) { q->to = juce::jlimit (juce::jmin (4.0, q->seconds), q->seconds, q->to <= 0 ? q->seconds : q->to); q->from = juce::jlimit (0.0, juce::jmax (0.0, q->to - 4.0), q->from); }
        in.setText (exact (q->from), false); out.setText (exact (q->to), false); repaint();
    }
    void paint (juce::Graphics& g) override
    {
        const auto* q = owner.pending.get(); if (q == nullptr) return;
        g.setColour (ink); g.setFont (font (20.0f, true)); g.drawText (q->title, 0, 0, getWidth(), 28, juce::Justification::centredLeft);
        g.setColour (dim); g.setFont (font (14.0f)); g.drawText ("In", in.getBounds().translated (-30, 0).withWidth (26), juce::Justification::centredRight); g.drawText ("Out", out.getBounds().translated (-34, 0).withWidth (30), juce::Justification::centredRight);
        g.drawText (clock (q->to - q->from) + " of " + clock (q->seconds) + (q->to - q->from > 900 ? "   Longer than 15 minutes: choose a shorter part" : ""), out.getRight() + 16, out.getY(), whole.getX() - out.getRight() - 24, out.getHeight(), juce::Justification::centredLeft);
        const auto b = bar.toFloat(); g.setColour (card); g.fillRoundedRectangle (b, 5.0f);
        if (q->seconds > 0)
        {
            const float a = x (q->from), z = x (q->to); g.setColour (accent.withAlpha (0.28f)); g.fillRect (a, b.getY(), z - a, b.getHeight());
            g.setColour (line); g.setFont (font (11.5f)); const double step = q->seconds > 1800 ? 600 : q->seconds > 420 ? 60 : q->seconds > 120 ? 30 : 10;
            for (double t = step; t < q->seconds; t += step) { g.setColour (line); g.fillRect (x (t), b.getY(), 1.0f, 8.0f); g.setColour (dim); if (b.getRight() - x (t) > 20) g.drawText (clock (t), (int) x (t) - 24, bar.getY() + 9, 48, 14, juce::Justification::centred); }
            g.setColour (accent); for (float e : { a, z }) { g.fillRect (e - 1.5f, b.getY(), 3.0f, b.getHeight()); g.fillRoundedRectangle (e - 5.0f, b.getCentreY() - 2.0f, 10.0f, 20.0f, 3.0f); }
        }
        for (size_t i = 0; i < owner.wants.size(); ++i)
        {
            const auto r = cells[i]; const auto& w = owner.wants[i]; g.setColour (card); g.fillRoundedRectangle (r.toFloat(), 6.0f); g.setColour (colourOf (w.id).withAlpha (w.wav || w.midi ? 1.0f : 0.25f)); g.fillRoundedRectangle (r.toFloat().withWidth (4.0f), 2.0f);
            g.setColour (w.wav || w.midi ? ink : dim); g.setFont (font (16.0f, true)); g.drawText (juce::String (w.id) == "other" ? "Melody, synths" : juce::String (w.id).substring (0, 1).toUpperCase() + juce::String (w.id).substring (1), r.withTrimmedLeft (14), juce::Justification::centredLeft);
        }
    }
    void resized() override
    {
        auto r = getLocalBounds(); r.removeFromTop (34); bar = r.removeFromTop (46).reduced (6, 0); r.removeFromTop (8);
        auto t = r.removeFromTop (30); whole.setBounds (t.removeFromRight (100)); t.removeFromLeft (34); in.setBounds (t.removeFromLeft (84)); t.removeFromLeft (44); out.setBounds (t.removeFromLeft (84)); r.removeFromTop (16);
        auto s = r.removeFromTop (28); const int w = (s.getWidth() - 5 * 6) / 6; for (auto* b : quick) { b->setBounds (s.removeFromLeft (w)); s.removeFromLeft (6); } r.removeFromTop (8);
        const int h = juce::jlimit (34, 56, (r.getHeight() - 12) / 3), cw = (r.getWidth() - 12) / 3;
        for (size_t i = 0; i < cells.size(); ++i) { cells[i] = { r.getX() + (int) (i % 3) * (cw + 6), r.getY() + (int) (i / 3) * (h + 6), cw, h }; auto c = cells[i].reduced (6, juce::jmax (3, (h - 30) / 2)); ticks[(int) i * 2 + 1]->setBounds (c.removeFromRight (56)); c.removeFromRight (4); ticks[(int) i * 2]->setBounds (c.removeFromRight (56)); }
    }
    void mouseMove (const juce::MouseEvent& e) override { setMouseCursor (bar.expanded (6, 0).contains (e.getPosition()) ? juce::MouseCursor::LeftRightResizeCursor : juce::MouseCursor::NormalCursor); }
    void mouseDown (const juce::MouseEvent& e) override
    {
        const auto* q = owner.pending.get(); hold = 0; if (q == nullptr || q->seconds <= 0 || ! bar.expanded (6, 0).contains (e.getPosition())) return;
        grabKeyboardFocus(); hold = std::abs ((float) e.x - x (q->from)) <= std::abs ((float) e.x - x (q->to)) ? 1 : 2; mouseDrag (e);
    }
    void mouseDrag (const juce::MouseEvent& e) override
    {
        auto* q = owner.pending.get(); if (q == nullptr || ! hold) return;
        const double t = std::round (juce::jlimit (0.0, 1.0, (double) (e.x - bar.getX()) / juce::jmax (1, bar.getWidth())) * q->seconds * 2) / 2;
        if (hold == 1) q->from = juce::jlimit (0.0, juce::jmax (0.0, q->to - 4.0), t); else q->to = juce::jlimit (juce::jmin (q->seconds, q->from + 4.0), q->seconds, t >= q->seconds - 0.5 ? q->seconds : t);
        in.setText (exact (q->from), false); out.setText (exact (q->to), false); repaint();
    }
private:
    static juce::String exact (double s) { const double r = std::round (s * 10) / 10; const int whole_ = (int) r, tenth = (int) std::round ((r - whole_) * 10); return clock (whole_) + (tenth ? "." + juce::String (tenth) : juce::String()); }
    float x (double t) const { return (float) bar.getX() + (float) (t / juce::jmax (0.001, owner.pending->seconds)) * (float) bar.getWidth(); }
    void choose (int n)
    {
        for (size_t i = 0; i < owner.wants.size(); ++i)
        {
            auto& w = owner.wants[i]; const bool drum = i < 4, voice = i == 8;
            if (n == 4 || n == 5) { w.wav = n == 4; w.midi = n == 5; } else w.wav = w.midi = n == 0 || (n == 1 && drum) || (n == 2 && ! drum && ! voice);
        }
        refresh();
    }
    Processor& owner; juce::TextEditor in, out; juce::TextButton whole; juce::OwnedArray<juce::TextButton> quick, ticks; juce::Rectangle<int> bar; std::array<juce::Rectangle<int>, 9> cells; int hold = 0;
};

class Editor final : public juce::AudioProcessorEditor, public juce::FileDragAndDropTarget, private juce::ChangeListener, private juce::Timer
{
public:
    explicit Editor (Processor& p) : AudioProcessorEditor (p), owner (p), setup (p)
    {
        setLookAndFeel (&look);
        for (auto* c : std::initializer_list<juce::Component*> { &link, &go, &file, &songs, &play, &reaper, &folder, &allMidi, &allWav, &view, &setup, &old, &fresh, &loop, &save }) addAndMakeVisible (c);
        save.setTooltip ("Copies every single sound into your Downloads folder: effects and shouts of the song, the samples for the MIDI and the song's own drums"); save.onClick = [this] { saveAll(); };
        old.setButtonText ("Original"); fresh.setButtonText ("New beat"); loop.setButtonText ("Loop"); old.setTooltip ("Hear the song as it was"); fresh.setTooltip ("Hear the same notes with the new sounds"); loop.setTooltip ("Only the heart of the beat: plays round and round, and MIDI gives you just these bars");
        old.onClick = [this] { owner.setAll (false); }; fresh.onClick = [this] { owner.setAll (true); }; loop.onClick = [this] { owner.setLoop (! owner.loops()); };
        link.onTextChange = [this] { if (! owner.busy && whole (link.getText())) juce::MessageManager::callAsync ([me = juce::Component::SafePointer (this)] { if (me && ! me->owner.busy && whole (me->link.getText())) me->take (me->link.getText()); }); };
        link.setTextToShowWhenEmpty ("Paste a YouTube, SoundCloud or Spotify link: then choose the part and the tracks", dim); link.setFont (font (16.0f)); link.setIndents (10, 7); link.setTitle ("Link"); link.onReturnKey = [this] { take (link.getText()); };
        go.setButtonText ("Take it apart"); go.setToggleState (true, juce::dontSendNotification); go.onClick = [this] { if (owner.busy) owner.cancel(); else if (owner.pending && (link.getText().trim().isEmpty() || asked == link.getText().trim())) { setup.typed(); owner.makePending(); } else take (link.getText()); };
        file.setButtonText ("File..."); file.onClick = [this] { chooseFile(); }; songs.setButtonText ("My songs"); songs.onClick = [this] { showSongs(); };
        play.setButtonText ("Play"); play.onClick = [this] { owner.player.play (! owner.player.isPlaying()); };
        reaper.setButtonText ("Open in REAPER"); reaper.onClick = [this] { if (owner.song) juce::File (owner.song->session).startAsProcess(); };
        folder.setButtonText ("Folder"); folder.onClick = [this] { if (owner.song) owner.song->folder.startAsProcess(); };
        view.setViewedComponent (&list, false); view.setScrollBarsShown (true, false);
        owner.addChangeListener (this); setResizable (true, true); setResizeLimits (860, 480, 1600, 1200); setSize (980, 720); rebuild(); startTimerHz (24);
    }
    ~Editor() override { owner.removeChangeListener (this); setLookAndFeel (nullptr); }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (ground); auto r = getLocalBounds().reduced (14); r.removeFromTop (44);
        auto head = r.removeFromTop (48);
        if (owner.song && owner.candidates.empty() && ! setup.isVisible())
        {
            g.setColour (ink); g.setFont (font (20.0f, true)); g.drawText (owner.song->title, head.removeFromTop (26).withTrimmedRight (titleRight), juce::Justification::centredLeft);
            g.setColour (dim); g.setFont (font (14.0f)); const double b = owner.song->bpm;
            g.drawText (juce::String (b, std::abs (b - std::round (b)) < 0.05 ? 0 : 2) + " BPM    " + owner.song->key + "    " + clock (owner.player.position()) + " / " + clock (owner.song->seconds), head.withTrimmedRight (titleRight), juce::Justification::centredLeft);
        }
        auto foot = getLocalBounds().reduced (14).removeFromBottom (24);
        if (owner.busy)
        {
            auto bar = foot.removeFromRight (240).withSizeKeepingCentre (240, 6).toFloat(); g.setColour (raised); g.fillRoundedRectangle (bar, 3.0f);
            g.setColour (accent); g.fillRoundedRectangle (bar.withWidth (juce::jmax (6.0f, bar.getWidth() * (float) owner.progress)), 3.0f);
        }
        g.setColour (owner.problem ? warn : dim); g.setFont (font (14.0f)); g.drawFittedText (note.isNotEmpty() && ! owner.busy ? note : owner.message, foot, juce::Justification::centredLeft, 2, 0.85f);
        if (! owner.song && owner.candidates.empty() && ! owner.busy && ! owner.pending) { g.setColour (dim); g.setFont (font (18.0f)); g.drawText ("Drop a song here", view.getBounds(), juce::Justification::centred); }
        if (over) { g.setColour (accent); g.drawRect (getLocalBounds(), 2); }
    }
    void resized() override
    {
        auto r = getLocalBounds().reduced (14); auto top = r.removeFromTop (34); songs.setBounds (top.removeFromRight (90)); top.removeFromRight (6); file.setBounds (top.removeFromRight (70)); top.removeFromRight (6); go.setBounds (top.removeFromRight (120)); top.removeFromRight (6); link.setBounds (top);
        r.removeFromTop (10); auto head = r.removeFromTop (48).withTrimmedTop (4).withHeight (32); reaper.setBounds (head.removeFromRight (130)); head.removeFromRight (6); folder.setBounds (head.removeFromRight (70)); head.removeFromRight (6); allMidi.setBounds (head.removeFromRight (84)); head.removeFromRight (6); allWav.setBounds (head.removeFromRight (84)); head.removeFromRight (6); play.setBounds (head.removeFromRight (64));
        head.removeFromRight (6); loop.setBounds (head.removeFromRight (54)); head.removeFromRight (12); fresh.setBounds (head.removeFromRight (78)); head.removeFromRight (4); old.setBounds (head.removeFromRight (74)); titleRight = getWidth() - 14 - old.getX() + 8;
        r.removeFromBottom (30); strip = r.removeFromBottom (30).withTrimmedTop (2); r.removeFromBottom (4); layClips(); view.setBounds (r); setup.setBounds (r.withTop (r.getY() - 48).withBottom (strip.getBottom())); layRows();
    }
    bool isInterestedInFileDrag (const juce::StringArray& f) override { return f.size() == 1 && ! f[0].endsWithIgnoreCase (".mid") && ! juce::File (f[0]).isAChildOf (Processor::songsFolder()); }
    void fileDragEnter (const juce::StringArray&, int, int) override { over = true; repaint(); }
    void fileDragExit (const juce::StringArray&) override { over = false; repaint(); }
    void filesDropped (const juce::StringArray& f, int, int) override { over = false; take (f[0]); }

private:
    /// A whole link of one song, pasted: then there is nothing left to ask.
    static bool whole (juce::String t)
    {
        t = t.trim(); if (! t.startsWith ("https://") || t.containsAnyOf (" \n") || t.length() > 400) return false;
        return (t.contains ("youtube.com/watch?v=") && t.fromFirstOccurrenceOf ("v=", false, false).length() >= 11) || (t.contains ("youtu.be/") && t.fromFirstOccurrenceOf ("youtu.be/", false, false).length() >= 11)
            || (t.contains ("open.spotify.com/") && t.contains ("track/") && t.fromFirstOccurrenceOf ("track/", false, false).length() >= 22);
    }
    void take (juce::String t)
    {
        t = t.trim(); note = {}; watching = {};
        if (t.isEmpty()) { owner.message = "Paste a link first, or choose a file."; owner.problem = true; repaint(); return; }
        asked = link.getText().trim(); owner.look (t);
    }
    void chooseFile()
    {
        chooser = std::make_unique<juce::FileChooser> ("Choose a song", juce::File::getSpecialLocation (juce::File::userMusicDirectory), "*.wav;*.mp3;*.flac;*.aif;*.aiff;*.m4a;*.ogg;*.opus;*.mp4");
        chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles, [this] (const auto& c) { if (c.getResult().existsAsFile()) take (c.getResult().getFullPathName()); });
    }
    void showSongs()
    {
        auto all = Processor::songsFolder().findChildFiles (juce::File::findDirectories, false); juce::PopupMenu m; std::vector<juce::File> found;
        std::sort (all.begin(), all.end(), [] (auto& a, auto& b) { return a.getCreationTime() > b.getCreationTime(); });
        for (auto& f : all) if (f.getChildFile ("song.json").existsAsFile() && found.size() < 40) { found.push_back (f); m.addItem ((int) found.size(), f.getFileName()); }
        if (found.empty()) m.addItem (-1, "No songs yet", false);
        m.showMenuAsync (juce::PopupMenu::Options().withTargetComponent (songs), [me = juce::Component::SafePointer (this), found] (int i) { if (me && i > 0 && ! me->owner.busy) { me->owner.pending.reset(); me->owner.problem = false; me->owner.message = "Done."; me->owner.openSong (found[(size_t) i - 1]); } });
    }
    void soundMenu (juce::String id)
    {
        const Part* q = nullptr; for (auto& p : owner.song->parts) if (p.id == id) q = &p;
        if (q == nullptr) return;
        juce::PopupMenu m; m.addSectionHeader ("Closest sounds"); int i = 0;
        for (auto& c : q->choices) { ++i; m.addItem (i, c.name + "   " + juce::String (c.match) + " %" + (c.online ? "   net, " + c.licence : juce::String()), true, c.name == q->soundName); }
        m.addSeparator(); m.addItem (101, "Search on Freesound..."); m.addItem (102, "Use the link I copied"); m.addItem (103, "Choose a file...");
        m.showMenuAsync (juce::PopupMenu::Options(), [me = juce::Component::SafePointer (this), id, n = i] (int r)
        {
            if (me == nullptr || r == 0 || me->owner.song == nullptr) return;
            if (r <= n) me->use (id, juce::String (r - 1));
            if (r == 101)
            {
                static const std::map<juce::String, const char*> words { { "kick", "kick one shot" }, { "snare", "snare one shot" }, { "hats", "hi-hat one shot" }, { "percussion", "percussion one shot" }, { "bass", "808 bass single note" }, { "guitar", "guitar single note" }, { "piano", "piano single note" }, { "other", "synth single note" }, { "vocals", "voice single note" } };
                juce::URL ("https://freesound.org/search/").withParameter ("q", words.at (id)).withParameter ("f", "license:(\"creative commons 0\")").launchInDefaultBrowser();
                me->watching = id; me->watchUntil = juce::Time::getCurrentTime() + juce::RelativeTime::minutes (10); me->ignore = juce::SystemClipboard::getTextFromClipboard();
                me->note = "Found a sound for " + id + "? Copy the address of its page: it comes in by itself."; me->repaint();
            }
            if (r == 102)
            {
                const auto t = juce::SystemClipboard::getTextFromClipboard().trim();
                if (t.startsWith ("http") && t.length() < 500) me->use (id, t); else { me->note = "Copy the link of a sound first."; me->repaint(); }
            }
            if (r == 103)
            {
                me->chooser = std::make_unique<juce::FileChooser> ("Choose a sound", juce::File(), "*.wav;*.mp3;*.flac;*.aif;*.aiff;*.ogg");
                me->chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles, [me, id] (const auto& c) { if (me && c.getResult().existsAsFile()) me->use (id, c.getResult().getFullPathName()); });
            }
        });
    }
    void use (const juce::String& id, const juce::String& what)
    {
        note = {}; watching = {}; if (owner.busy) return;
        owner.setHeard (id, true, true); owner.start ({ "use", owner.song->folder.getFullPathName(), id, what });
    }
    void changeListenerCallback (juce::ChangeBroadcaster*) override { rebuild(); }
    void rebuild()
    {
        juce::String now; if (! owner.candidates.empty()) { for (auto& c : owner.candidates) now << c.link; } else if (owner.song) { now << owner.song->folder.getFullPathName(); for (auto& p : owner.song->parts) now << p.id; }
        if (now != shown)
        {
            shown = now; rows.clear(); options.clear(); clips.clear();
            if (owner.candidates.empty() && owner.song) for (auto& c : owner.song->clips) { auto* h = clips.add (new Handle (c.name)); h->file = c.file; h->setTooltip ("A sound of the song that is no note. Drag it into your DAW, or click to show the file."); h->refresh(); addAndMakeVisible (h); }
            layClips();
            for (auto& c : owner.candidates)
            {
                auto* b = options.add (new juce::TextButton (c.title + "   " + c.by + "   " + clock (c.seconds) + "   " + c.where)); list.addAndMakeVisible (b);
                b->onClick = [this, l = c.link] { juce::MessageManager::callAsync ([me = juce::Component::SafePointer (this), l] { if (me) me->take (l); }); };
            }
            if (owner.candidates.empty() && owner.song) for (auto& p : owner.song->parts) list.addAndMakeVisible (rows.add (new Row (owner, p.id, [this] (juce::String id) { soundMenu (id); })));
            layRows();
        }
        for (auto* r : rows) r->refresh();
        const int many = owner.song ? (int) owner.song->samples().size() : 0; save.setButtonText ("Download all samples (" + juce::String (many) + ")"); save.setEnabled (many > 0);
        go.setButtonText (owner.busy ? "Stop" : "Take it apart"); file.setEnabled (! owner.busy); songs.setEnabled (! owner.busy); link.setEnabled (! owner.busy);
        const bool asks = owner.pending != nullptr && owner.candidates.empty(); setup.setVisible (asks); view.setVisible (! asks); setup.setEnabled (! owner.busy); setup.setAlpha (owner.busy ? 0.5f : 1.0f); if (asks) setup.refresh();
        const bool ready = owner.song != nullptr && owner.candidates.empty() && ! asks; for (auto* c : std::initializer_list<juce::Component*> { &play, &reaper, &folder, &allMidi, &allWav, &old, &fresh, &loop, &save }) c->setVisible (ready);
        for (auto* c : clips) c->setVisible (ready && c->getRight() <= strip.getRight());
        fresh.setToggleState (owner.allNew(), juce::dontSendNotification); loop.setToggleState (owner.loops(), juce::dontSendNotification); loop.setEnabled (ready && owner.song->loopTo > owner.song->loopFrom);
        bool plain = ready; if (ready) for (auto& p : owner.song->parts) plain &= owner.isOn (p.id) && ! owner.usesNew (p.id); old.setToggleState (plain, juce::dontSendNotification);
        const auto all = ready ? (owner.loops() ? owner.song->allLoopMidi : owner.song->allMidi) : juce::String();
        allMidi.file = ! ready ? juce::File() : all.isNotEmpty() ? juce::File (all) : owner.song->folder.getChildFile (owner.loops() ? "Loop/All parts.mid" : "MIDI/All parts.mid"); allMidi.refresh();
        allWav.files.clear(); if (ready) for (auto& p : owner.song->parts) if (p.wantsWav && juce::File (p.stem).existsAsFile()) allWav.files.add (p.stem);
        allWav.file = allWav.files.isEmpty() ? juce::File() : juce::File (allWav.files[0]); allWav.refresh(); repaint();
    }
    void layClips()
    {
        auto r = strip; save.setBounds (r.removeFromLeft (190)); r.removeFromLeft (8); const bool ready = owner.song != nullptr && owner.candidates.empty() && owner.pending == nullptr;
        for (auto* c : clips) { c->setBounds (r.getX(), r.getY(), 118, r.getHeight()); r.setLeft (r.getX() + 124); c->setVisible (ready && c->getRight() <= strip.getRight()); }
    }
    void saveAll()
    {
        if (owner.song == nullptr) return;
        const auto to = owner.song->saveSamples (juce::File::getSpecialLocation (juce::File::userHomeDirectory).getChildFile ("Downloads"));
        note = to.isDirectory() ? "Saved in Downloads: " + to.getFileName() : "The samples could not be saved. Is the disk full?"; if (to.isDirectory()) to.revealToUser(); repaint();
    }
    void layRows()
    {
        const int w = view.getMaximumVisibleWidth(), h = rows.isEmpty() ? 0 : juce::jlimit (74, 96, view.getHeight() / rows.size()); int y = 0;
        list.setSize (w, juce::jmax (1, rows.size() * h + options.size() * 42)); const int wide = list.getHeight() > view.getHeight() ? w - 10 : w;
        for (auto* r : rows) { r->setBounds (0, y, wide, h); y += h; }
        for (auto* b : options) { b->setBounds (0, y, wide, 36); y += 42; }
    }
    void timerCallback() override
    {
        play.setButtonText (owner.player.isPlaying() ? "Stop" : "Play");
        if (const double p = owner.player.position(); p != lastPosition) { lastPosition = p; for (auto* r : rows) r->repaint (r->area.expanded (2)); repaint (14, 78, juce::jmax (60, getWidth() - titleRight), 24); }
        if (watching.isNotEmpty() && ++ticks % 24 == 0 && ! owner.busy)
        {
            if (juce::Time::getCurrentTime() > watchUntil) { watching = {}; note = {}; repaint(); return; }
            const auto t = juce::SystemClipboard::getTextFromClipboard().trim();       // only while a Freesound search is open
            if (t != ignore && t.length() < 300 && t.startsWith ("https://freesound.org/people/") && t.contains ("/sounds/")) use (watching, t);
        }
    }

    Processor& owner; Look look; juce::TextEditor link; juce::TextButton go, file, songs, play, reaper, folder, old, fresh, loop, save; juce::OwnedArray<Handle> clips; juce::Rectangle<int> strip; int titleRight = 410; Handle allMidi { "All MIDI" }, allWav { "All WAV" }; Setup setup; juce::String asked; juce::Viewport view; juce::Component list;
    juce::OwnedArray<Row> rows; juce::OwnedArray<juce::TextButton> options; juce::String shown, note, watching, ignore; juce::Time watchUntil; std::unique_ptr<juce::FileChooser> chooser; juce::TooltipWindow tips { this };
    bool over = false; double lastPosition = -1; int ticks = 0;
};

juce::AudioProcessorEditor* Processor::createEditor() { return new Editor (*this); }

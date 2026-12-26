#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include <array>
#include <atomic>
#include <cmath>

constexpr int fftOrder = 13, fftSize = 1 << fftOrder;
constexpr int numBands = 48, windowBands = 8;   // window is about 1.1 octaves
constexpr float minHz = 100.0f, maxHz = 10000.0f;

static float bandEdge (int i) { return minHz * std::pow (maxHz / minHz, i / (float) numBands); }

// Long-term average spectrum of one signal. Silent frames are ignored.
struct Spectrum
{
    std::array<float, fftSize> fifo {};
    std::array<float, fftSize * 2> work {};
    std::array<std::atomic<float>, numBands> power {};
    std::atomic<int> frames { 0 };
    int pos = 0;

    void clear() { for (auto& p : power) p = 0.0f; frames = 0; pos = 0; }

    void push (float x, double sr, juce::dsp::FFT& fft, juce::dsp::WindowingFunction<float>& window)
    {
        fifo[(size_t) pos] = x;
        if (++pos < fftSize) return;
        pos = 0;

        float energy = 0.0f;
        for (auto s : fifo) energy += s * s;
        if (energy / fftSize < 1.0e-5f) return;   // gate at -50 dBFS RMS

        work.fill (0.0f);
        std::copy (fifo.begin(), fifo.end(), work.begin());
        window.multiplyWithWindowingTable (work.data(), fftSize);
        fft.performFrequencyOnlyForwardTransform (work.data());

        for (int bin = 1; bin < fftSize / 2; ++bin)
        {
            const float hz = (float) (bin * sr / fftSize);
            if (hz < minHz || hz >= maxHz) continue;
            const int b = juce::jlimit (0, numBands - 1,
                (int) (numBands * std::log (hz / minHz) / std::log (maxHz / minHz)));
            power[(size_t) b] = power[(size_t) b] + work[(size_t) bin] * work[(size_t) bin];
        }
        ++frames;
    }
};

struct Style { float size, damping, preDelayBeats, lowCut, highCut, mix; };
//                 size  damp  predelay  lowCut  highCut  default mix
static const Style styles[] = {
    { 0.25f, 0.60f, 1.0f / 64, 200.0f,  9000.0f, 0.12f },   // Room
    { 0.42f, 0.50f, 1.0f / 32, 180.0f, 10000.0f, 0.15f },   // Studio
    { 0.72f, 0.45f, 1.0f / 16, 220.0f,  8000.0f, 0.18f },   // Hall
    { 0.90f, 0.30f, 1.0f / 8,  300.0f,  7000.0f, 0.22f } }; // Space

class VocalPocket : public juce::AudioProcessor
{
public:
    VocalPocket() : AudioProcessor (BusesProperties()
        .withInput  ("Vocal",  juce::AudioChannelSet::stereo(), true)
        .withOutput ("Output", juce::AudioChannelSet::stereo(), true)
        .withInput  ("Beat",   juce::AudioChannelSet::stereo(), true))
    {
        addParameter (style = new juce::AudioParameterChoice (juce::ParameterID { "style", 1 }, "Reverb",
                          juce::StringArray { "Off", "Room", "Studio", "Hall", "Space" }, 0));
        addParameter (amount = new juce::AudioParameterFloat (juce::ParameterID { "amount", 1 }, "Amount",
                          0.0f, 2.0f, 1.0f));   // 1 = suggested level for the style
    }

    juce::AudioParameterChoice* style;
    juce::AudioParameterFloat* amount;
    std::atomic<float> bpm { 120.0f }, preDelayMs { 0.0f }, highCutHz { 0.0f };

    Spectrum vocal, beat;
    std::atomic<bool> resetRequested { false };

    bool isBusesLayoutSupported (const BusesLayout& l) const override
    {
        const auto main = l.getMainInputChannelSet();
        return main == l.getMainOutputChannelSet()
            && (main == juce::AudioChannelSet::mono() || main == juce::AudioChannelSet::stereo());
    }

    void prepareToPlay (double sr, int block) override
    {
        vocal.clear(); beat.clear();
        const juce::dsp::ProcessSpec spec { sr, (juce::uint32) block, 2 };
        reverb.prepare (spec);
        delay.setMaximumDelayInSamples ((int) (sr * 0.5));
        delay.prepare (spec);
        low.prepare (spec);  low.setType (juce::dsp::StateVariableTPTFilterType::highpass);
        high.prepare (spec); high.setType (juce::dsp::StateVariableTPTFilterType::lowpass);
        wet.setSize (2, block);
        lastStyle = 0;
    }
    void releaseResources() override {}

    // Analyses the dry vocal, then adds reverb if a style is selected.
    void processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override
    {
        if (resetRequested.exchange (false)) { vocal.clear(); beat.clear(); }
        feed (vocal, getBusBuffer (buffer, true, 0));
        if (getBusCount (true) > 1) feed (beat, getBusBuffer (buffer, true, 1));
        auto main = getBusBuffer (buffer, true, 0);
        addReverb (main);
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "Vocal Pocket"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 10.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}
    void getStateInformation (juce::MemoryBlock& data) override
    {
        juce::MemoryOutputStream out (data, true);
        out.writeInt (style->getIndex());
        out.writeFloat (amount->get());
    }
    void setStateInformation (const void* data, int size) override
    {
        juce::MemoryInputStream in (data, (size_t) size, false);
        if (size < 8) return;
        *style = in.readInt();
        *amount = in.readFloat();
    }

private:
    juce::dsp::FFT fft { fftOrder };
    juce::dsp::WindowingFunction<float> window { fftSize, juce::dsp::WindowingFunction<float>::hann };

    juce::dsp::Reverb reverb;
    juce::dsp::DelayLine<float> delay;
    juce::dsp::StateVariableTPTFilter<float> low, high;
    juce::AudioBuffer<float> wet;
    int lastStyle = 0;

    void addReverb (juce::AudioBuffer<float>& main)
    {
        const int choice = style->getIndex();
        if (choice != lastStyle) { reverb.reset(); delay.reset(); low.reset(); high.reset(); lastStyle = choice; }
        const int n = main.getNumSamples(), channels = juce::jmin (2, main.getNumChannels());
        if (choice == 0 || n > wet.getNumSamples()) return;
        const auto& st = styles[choice - 1];

        if (auto* head = getPlayHead())
            if (auto position = head->getPosition())
                if (auto tempo = position->getBpm())
                    bpm = (float) *tempo;
        const float t = juce::jlimit (40.0f, 240.0f, bpm.load());

        // Faster songs get shorter tails, slower songs longer ones.
        const float size = juce::jlimit (0.1f, 0.95f, st.size + (100.0f - t) * 0.002f);
        const float ms = juce::jmin (150.0f, 240000.0f / t * st.preDelayBeats);

        // A bright or sibilant vocal gets a darker reverb.
        float total = 0.0f, top = 0.0f;
        for (int i = 0; i < numBands; ++i)
        {
            const float p = vocal.power[(size_t) i];
            total += p;
            if (bandEdge (i) >= 4000.0f) top += p;
        }
        const float cut = (total > 0.0f && top / total > 0.08f) ? st.highCut * 0.75f : st.highCut;
        preDelayMs = ms;
        highCutHz = cut;

        juce::Reverb::Parameters params;
        params.roomSize = size;
        params.damping = st.damping;
        params.wetLevel = 0.33f;
        params.dryLevel = 0.0f;
        reverb.setParameters (params);
        delay.setDelay ((float) (ms * 0.001 * getSampleRate()));
        low.setCutoffFrequency (st.lowCut);
        high.setCutoffFrequency (cut);

        for (int c = 0; c < channels; ++c)
            for (int i = 0; i < n; ++i)
            {
                delay.pushSample (c, main.getSample (c, i));
                const float x = delay.popSample (c);
                wet.setSample (c, i, high.processSample (c, low.processSample (c, x)));
            }

        auto block = juce::dsp::AudioBlock<float> (wet).getSubsetChannelBlock (0, (size_t) channels)
                                                       .getSubBlock (0, (size_t) n);
        reverb.process (juce::dsp::ProcessContextReplacing<float> (block));
        for (int c = 0; c < channels; ++c)
            main.addFrom (c, 0, wet, c, 0, n, st.mix * amount->get());
    }

    void feed (Spectrum& s, const juce::AudioBuffer<float>& b)
    {
        const int channels = b.getNumChannels();
        if (channels == 0) return;
        for (int i = 0; i < b.getNumSamples(); ++i)
        {
            float x = 0.0f;
            for (int c = 0; c < channels; ++c) x += b.getSample (c, i);
            s.push (x / (float) channels, getSampleRate(), fft, window);
        }
    }
};

class Editor : public juce::AudioProcessorEditor, private juce::Timer
{
public:
    explicit Editor (VocalPocket& p) : AudioProcessorEditor (p), proc (p)
    {
        addAndMakeVisible (reset);
        reset.onClick = [this] { proc.resetRequested = true; };
        styleBox.addItemList (p.style->choices, 1);
        addAndMakeVisible (styleBox);
        addAndMakeVisible (amountSlider);
        styleLink = std::make_unique<juce::ComboBoxParameterAttachment> (*p.style, styleBox);
        amountLink = std::make_unique<juce::SliderParameterAttachment> (*p.amount, amountSlider);
        setSize (640, 420);
        startTimerHz (10);
    }

    void resized() override
    {
        reset.setBounds (getWidth() - 90, 12, 76, 26);
        styleBox.setBounds (16, getHeight() - 44, 120, 28);
        amountSlider.setBounds (146, getHeight() - 44, 220, 28);
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff15171c));
        const auto plot = getLocalBounds().reduced (16).withTrimmedTop (50).withTrimmedBottom (70).toFloat();
        std::array<float, numBands> v {}, b {};
        const bool hasVocal = toDb (proc.vocal, v), hasBeat = toDb (proc.beat, b);
        juce::String message = "Play the song with the vocal and the beat (sidechain)";

        if (hasVocal && hasBeat)
        {
            const float vPeak = *std::max_element (v.begin(), v.end());
            const float bPeak = *std::max_element (b.begin(), b.end());
            int best = -1;
            float bestScore = -1.0e9f;

            for (int start = 0; start <= numBands - windowBands; ++start)
            {
                float level = 0.0f, room = 0.0f;
                for (int i = start; i < start + windowBands; ++i)
                {
                    level += (v[(size_t) i] - vPeak) / windowBands;
                    room  += ((v[(size_t) i] - vPeak) - (b[(size_t) i] - bPeak)) / windowBands;
                }
                if (level < -18.0f) continue;   // the voice barely exists here
                const float score = room + 0.5f * level;
                if (score > bestScore) { bestScore = score; best = start; }
            }

            if (best >= 0)
            {
                const float x1 = plot.getX() + plot.getWidth() * best / (float) numBands;
                g.setColour (juce::Colour (0x3344dd88));
                g.fillRect (x1, plot.getY(), plot.getWidth() * windowBands / (float) numBands, plot.getHeight());
                message = "Best vocal pocket: " + juce::String (juce::roundToInt (bandEdge (best)))
                        + " - " + juce::String (juce::roundToInt (bandEdge (best + windowBands))) + " Hz";
            }
            else message = "No clear pocket yet, keep playing";
        }

        if (hasBeat)  drawCurve (g, plot, b, juce::Colours::orange);
        if (hasVocal) drawCurve (g, plot, v, juce::Colours::skyblue);

        g.setColour (juce::Colours::white);
        g.setFont (18.0f);
        g.drawText (message, 16, 12, getWidth() - 120, 26, juce::Justification::centredLeft);
        g.setFont (12.0f);
        if (proc.style->getIndex() > 0)
            g.drawText (juce::String (juce::roundToInt (proc.bpm.load())) + " BPM, pre-delay "
                        + juce::String (juce::roundToInt (proc.preDelayMs.load())) + " ms, high cut "
                        + juce::String (juce::roundToInt (proc.highCutHz.load())) + " Hz",
                        376, getHeight() - 44, 250, 28, juce::Justification::centredLeft);
        g.drawText ("Blue: vocal    Orange: beat", 16, 40, 300, 16, juce::Justification::centredLeft);
        for (float hz : { 100.0f, 300.0f, 1000.0f, 3000.0f, 10000.0f })
        {
            const float x = plot.getX() + plot.getWidth() * std::log (hz / minHz) / std::log (maxHz / minHz);
            g.drawText (juce::String ((int) hz), juce::jlimit (0, getWidth() - 44, (int) x - 22),
                        (int) plot.getBottom() + 2, 44, 14, juce::Justification::centred);
        }
    }

private:
    VocalPocket& proc;
    juce::TextButton reset { "Reset" };
    juce::ComboBox styleBox;
    juce::Slider amountSlider { juce::Slider::LinearHorizontal, juce::Slider::TextBoxRight };
    std::unique_ptr<juce::ComboBoxParameterAttachment> styleLink;
    std::unique_ptr<juce::SliderParameterAttachment> amountLink;

    void timerCallback() override { repaint(); }

    static bool toDb (const Spectrum& s, std::array<float, numBands>& out)
    {
        const int n = s.frames;
        if (n == 0) return false;
        for (size_t i = 0; i < out.size(); ++i)
            out[i] = 10.0f * std::log10 (s.power[i] / (float) n + 1.0e-9f);
        return true;
    }

    // Each curve is scaled to its own peak, so shape matters rather than fader level.
    static void drawCurve (juce::Graphics& g, juce::Rectangle<float> r,
                           const std::array<float, numBands>& d, juce::Colour colour)
    {
        const float peak = *std::max_element (d.begin(), d.end());
        juce::Path path;
        for (int i = 0; i < numBands; ++i)
        {
            const float x = r.getX() + r.getWidth() * (i + 0.5f) / numBands;
            const float y = juce::jmap (juce::jlimit (-60.0f, 0.0f, d[(size_t) i] - peak),
                                        -60.0f, 0.0f, r.getBottom(), r.getY());
            if (i == 0) path.startNewSubPath (x, y); else path.lineTo (x, y);
        }
        g.setColour (colour);
        g.strokePath (path, juce::PathStrokeType (2.0f));
    }
};

juce::AudioProcessorEditor* VocalPocket::createEditor() { return new Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new VocalPocket(); }

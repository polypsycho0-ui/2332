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

class VocalPocket : public juce::AudioProcessor
{
public:
    VocalPocket() : AudioProcessor (BusesProperties()
        .withInput  ("Vocal",  juce::AudioChannelSet::stereo(), true)
        .withOutput ("Output", juce::AudioChannelSet::stereo(), true)
        .withInput  ("Beat",   juce::AudioChannelSet::stereo(), true)) {}

    Spectrum vocal, beat;
    std::atomic<bool> resetRequested { false };

    bool isBusesLayoutSupported (const BusesLayout& l) const override
    {
        const auto main = l.getMainInputChannelSet();
        return main == l.getMainOutputChannelSet()
            && (main == juce::AudioChannelSet::mono() || main == juce::AudioChannelSet::stereo());
    }

    void prepareToPlay (double, int) override { vocal.clear(); beat.clear(); }
    void releaseResources() override {}

    // Analysis only: the vocal passes through untouched.
    void processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override
    {
        if (resetRequested.exchange (false)) { vocal.clear(); beat.clear(); }
        feed (vocal, getBusBuffer (buffer, true, 0));
        if (getBusCount (true) > 1) feed (beat, getBusBuffer (buffer, true, 1));
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "Vocal Pocket"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}
    void getStateInformation (juce::MemoryBlock&) override {}
    void setStateInformation (const void*, int) override {}

private:
    juce::dsp::FFT fft { fftOrder };
    juce::dsp::WindowingFunction<float> window { fftSize, juce::dsp::WindowingFunction<float>::hann };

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
        setSize (640, 360);
        startTimerHz (10);
    }

    void resized() override { reset.setBounds (getWidth() - 90, 12, 76, 26); }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff15171c));
        const auto plot = getLocalBounds().reduced (16).withTrimmedTop (50).withTrimmedBottom (18).toFloat();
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

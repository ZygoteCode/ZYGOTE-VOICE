#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace zygote::large
{
/** Another sampling rate: windowed sines of 48 zero crossings, nothing above 0.97 of the lower half rate. Sample 0 stays sample 0. sharp: 192 crossings and 0.985,
    for networks that have learnt with everything up to the edge. */
[[nodiscard]] std::vector<float> resample (const std::vector<float>& x, double from, double to, bool sharp = false);
/** The same as the resampler does it that RVC and Applio use for their recordings (soxr, very high quality): everything up to 0.911 of the lower half rate, nothing from its end on, 175 dB. */
[[nodiscard]] std::vector<float> resampleAsSoxr (const std::vector<float>& x, double from, double to);
/** What resample() does, many times as fast between whole numbers of samples in a second; the last bits may be others. */
[[nodiscard]] std::vector<float> resampleQuickly (const std::vector<float>& x, double from, double to);
/** The rate that a recording is worked on at: its own from 32 kHz on; one of a telephone or a messenger is raised, so that there is room for what it
    lacks. */
[[nodiscard]] double workingRate (double rate) noexcept;

/** Rows of mel bands, natural logarithm, one row after the other. */
struct MelRows
{
    int bands = 128, frames = 0;
    std::vector<float> rows; // [frames][bands]
};

/** What BigVGAN reads: 44.1 kHz, windows of 2048, a row for every 512 samples, centred in the middle of its 512 (ML/zvista/vocoder.py, Mel). */
[[nodiscard]] MelRows melForSound (const std::vector<float>& x);
/** Hz: the middle of each of its 128 bands. */
[[nodiscard]] const std::array<double, 128>& middlesForSound();
/** What RMVPE reads: 16 kHz, windows of 1024, a row every 10 ms, the first one centred at time 0 (ML/zvista/rmvpe.py). */
[[nodiscard]] MelRows melForPitch (const std::vector<float>& x);
/** What FCPE reads: the same places, but every row stands in the middle of its ten milliseconds, over 128 bands after Slaney; x.size() / 160 + 1 of them, the last one twice (ML/zvista/pitches.py). */
[[nodiscard]] MelRows melForFcpe (const std::vector<float>& x);
/** What Whisper reads: 16 kHz, 30 s of it from sample `from` on (silence beyond the end), 3000 rows of 10 ms, in its own measure: 80 bands for the small one, 128 for the large one. */
[[nodiscard]] MelRows melForWords (const std::vector<float>& x, std::size_t from, int bands = 80);
/** The same for a sound that goes on: half a minute again and again, each a little later than the one before. Only what is new of it is worked out. */
class WordsAgain
{
public:
    /** x: at most half a minute, and nothing after its end (no silence put there to fill it up); start: number of its first sample in the whole sound, a multiple of 320, never less than the last time. */
    [[nodiscard]] MelRows next (const std::vector<float>& x, std::int64_t start);
    void reset() { *this = {}; }

private:
    std::vector<float> rowsBefore;
    std::int64_t first = 0, known = 0; // number of the first frame in there; frames up to here will not change any more
};
/** What an ear reads that hears a moment at a time (ML/zvista/live.py, Stream.hear). x: 16 kHz, at its end the end of what is heard; so many frames of 10 ms, 80 bands, the last one centred at this end, half of
    it in silence. `loudest` becomes the loudest moment of these frames (a logarithm); bandsHeld() then holds them against the loudest one that has been heard. */
[[nodiscard]] MelRows bandsUpTo (const std::vector<float>& x, int frames, float& loudest);
void bandsHeld (MelRows& m, float loudest);
/** What CAMPPlus reads: the filter bank of Kaldi, 16 kHz, windows of 25 ms every 10 ms, 80 bands. Their mean over the piece that is read has still to go. */
[[nodiscard]] MelRows bankForWho (const std::vector<float>& x);
/** How somebody moves his mouth, without his voice: what the big network sees through its window. x: a recording at 16 kHz; kMouth numbers for each of `rows` rows that lie over it from its first
    to its last sample: three looks of 20 ms, sixteen cosines over 40 bands without his mean and his spread; and how like itself the voice is one period later in three regions, 1 a
    machine, 0 breath. ML/zvista/mouth.py */
constexpr int kMouth = 51;
/** wanted: only so many rows at the end are needed, and the others remain unfinished; they still tell what is usual for him. 0: all. */
[[nodiscard]] std::vector<float> mouthOf (const std::vector<float>& x, int rows, int wanted = 0);
} // namespace zygote::large

#include "Parameters/ParameterHelp.h"

namespace zygote::params
{
const char* helpFor (voice::Param p) noexcept
{
    using voice::Param;
    switch (p)
    {
        case Param::InputGain: return "Level into the conversion.";
        case Param::OutputGain: return "Level after the conversion.";
        case Param::Mix: return "Balance between your own voice (0 %, aligned in time) and the converted one.";
        case Param::Quality: return "Natural: the voice itself says or sings it, as on the FILE page; it needs the big networks and a graphics card, and comes about 0.6 seconds late. Natural Fast: about 0.4 seconds, and the card works nearly all the time. Live, Balanced and High: the light engine, where its networks are there. The latency is reported to the host.";
        case Param::Material: return "Speech and singing are treated differently: a song keeps its key. Auto listens for held notes.";
        case Param::Bypass: return "Click-free bypass, aligned in time.";
        case Param::GainMatch: return "Brings the converted voice to the loudness of the original for a fair comparison.";
        case Param::Monitor: return "What you hear: the result, its difference to the source, only the harmonics, only breath and consonants, or the source.";
        case Param::RestoreOn: return "Mends the voice of a damaged recording before anything else: colour, clipping, over-compression, codecs, missing highs, and with the natural engine most of the noise. Much reverberation is better cleaned first.";
        case Param::Restore: return "0 %: the recording as it is. 50 %: what the voice most likely was. 100 %: as alive as a real voice, with the most freedom. On the way there every band moves by how sure the network is.";
        case Param::Lost: return "Level of what is made anew where the recording has nothing at all, such as everything above the 3.4 kHz of a telephone. 0 %: such bands stay empty.";
        case Param::Enhance: return "Moves the colour and the dynamics of your recording towards those of a studio. Differences that good recordings have among each other stay. Works without a network.";
        case Param::SamePerson: return "Target A is the person in the recording: their good recordings fill in what this one has lost, and what it has kept stays. Needs the restoration.";
        case Param::ConvertOn: return "Turns your voice into the target. Off: only the restoration works, if it is on.";
        case Param::Similarity: return "How far the spectral envelope moves from your voice (0 %) to the target voice (100 %). At 0 % nothing is changed.";
        case Param::Timbre: return "100 %: every sound as the target would make it. 0 %: only the average colour of the target, all movement stays yours.";
        case Param::Accent: return "How the sounds are made. 0 %: the way you say them. More: the way the target says them in its recordings. 100 % needs a long reference.";
        case Param::Texture: return "How much of the fine structure of your harmonics goes along: grain, roughness, small irregularities.";
        case Param::Stability: return "Calms the difference between the two voices from frame to frame, more where the reference says little about a sound.";
        case Param::Formant: return "Moves the resonances of the result: up for a smaller body, down for a larger one.";
        case Param::Blend: return "Mixes target A and target B into one new voice.";
        case Param::PitchMode: return "Match Voice: to the usual pitch of the target. Match Octave: nearest whole octave. As Performed: not at all.";
        case Param::Transpose: return "Moves the pitch in semitones, on top of the pitch mode.";
        case Param::PitchDetail: return "Fine detail of your intonation, faster than a vibrato: scoops, jitter, small slips.";
        case Param::Prosody: return "Speech only. 100 %: your own intonation range. 0 %: the range that is usual for the target.";
        case Param::MelodyLock: return "Singing only. The automatic pitch match may move the song by whole octaves only, so it stays in its key.";
        case Param::Vibrato: return "100 %: the vibrato as you sang it. 0 %: straight notes. 200 %: twice as wide.";
        case Param::Emotion: return "How much of your vocal effort the target voice takes over: pressed or relaxed, breathy or clear. Files with the natural engine: how much of the height to which a mood carries your voice stays.";
        case Param::Expression: return "Loudness contour of the performance. 100 %: exactly yours. Less evens it out, more exaggerates it.";
        case Param::Articulation: return "Keeps the quick movements of your own envelope: crisper consonants, a little less of the target.";
        case Param::Breath: return "How far breaths, sighs and whispers stay as they were performed.";
        case Param::Register: return "100 %: chest stays chest and head voice stays head voice of the target. 0 %: the target uses the register that is natural for the new pitch.";
        case Param::LayerOn: return "A second conversion in parallel, with a voice, pitch, place and delay of its own.";
        case Param::LayerLevel: return "Level of the second lane.";
        case Param::LayerPan: return "Position of the second lane.";
        case Param::LayerPitch: return "Pitch of the second lane in semitones, on top of everything else.";
        case Param::LayerDelay: return "Delay of the second lane, for doubles.";
        case Param::Count: break;
    }
    return "";
}
} // namespace zygote::params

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
        case Param::Quality: return "Natural: the voice itself says or sings it, as on the FILE page; it needs the big networks and a graphics card, and comes about 0.6 seconds late. Natural Fast: about 0.4 seconds, and the card works nearly all the time. RVC: the voice of RVC or Applio that is chosen on the RVC page, about 0.1 seconds late on a graphics card. Live, Balanced and High: the light engine, where its networks are there. The latency is reported to the host.";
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
        case Param::Envelope: return "Natural engine. 100 %: the loudness of the new voice. 0 %: that of your performance, half a second at a time, on top of what Expression Preservation does.";
        case Param::Register: return "100 %: chest stays chest and head voice stays head voice of the target. 0 %: the target uses the register that is natural for the new pitch.";
        case Param::LayerOn: return "A second conversion in parallel, with a voice, pitch, place and delay of its own.";
        case Param::LayerLevel: return "Level of the second lane.";
        case Param::LayerPan: return "Position of the second lane.";
        case Param::LayerPitch: return "Pitch of the second lane in semitones, on top of everything else.";
        case Param::LayerDelay: return "Delay of the second lane, for doubles.";
        case Param::RvcPitch:
        case Param::RvcFilePitch: return "Moves the pitch in semitones: 12 is an octave up, for a low voice that shall sing like a high one.";
        case Param::RvcIndex:
        case Param::RvcFileIndex: return "How far what is said moves towards the sounds in the index of the voice. More: more of its accent and colour. Less: fewer artefacts. Does nothing without an index.";
        case Param::RvcEnvelope:
        case Param::RvcFileEnvelope: return "100 %: the loudness of the new voice. 0 %: that of the original.";
        case Param::RvcProtect:
        case Param::RvcFileProtect: return "Keeps the index away from breath and voiceless consonants, against tearing. 0.5: off. The lower, the more they are protected; the index then does less.";
        case Param::RvcSpeaker:
        case Param::RvcFileSpeaker: return "Which of its speakers a voice with several of them speaks as.";
        case Param::RvcEar: return "Which network hears your pitch. FCPE is the quickest, RMVPE the surest in damaged or creaky sounds, CREPE the slowest, SwiftF0 the smallest. Another one opens the voice again.";
        case Param::RvcFileEar: return "Which network hears the pitch. RMVPE is the best for most recordings, CREPE for clean ones; FCPE and SwiftF0 are quick.";
        case Param::RvcEmbedder:
        case Param::RvcFileEmbedder: return "Which network hears what is said. It must be the one that the voice was trained with. Auto: the one that the voice names, or ContentVec, with which nearly all were trained.";
        case Param::RvcAutotune:
        case Param::RvcFileAutotune: return "Draws the pitch to the nearest note, for singing. It knows no scale.";
        case Param::RvcAutotuneAmount:
        case Param::RvcFileAutotuneAmount: return "How far Autotune draws the pitch. 100 %: all the way to the note.";
        case Param::RvcProposed:
        case Param::RvcFileProposed: return "Finds by itself how many semitones there are from your usual pitch to the one that the voice likes, an octave at the most, and adds Pitch to them.";
        case Param::RvcProposedHz:
        case Param::RvcFileProposedHz: return "The usual pitch of the voice, for Proposed Pitch: about 155 Hz for low voices, 255 Hz for high ones.";
        case Param::RvcFormant:
        case Param::RvcFileFormant: return "Moves the resonances of your voice before it is converted, for voices of a very different size.";
        case Param::RvcQuefrency:
        case Param::RvcFileQuefrency: return "Up to where the shape of a spectrum counts as resonance, in milliseconds. 1 is usual.";
        case Param::RvcTimbre:
        case Param::RvcFileTimbre: return "How far the resonances move. 1: not at all. Above: up, as in a smaller body. Below: down, as in a larger one. Usual from female to male 0.8, the other way 1.2.";
        case Param::RvcChunk: return "How much is said at a time. The shorter, the sooner it comes and the harder the card works. Auto: the shortest that this computer holds. The latency is reported to the host.";
        case Param::RvcCrossfade: return "How much is heard ahead of what is said, and what two chunks have in common. It is a part of the latency. Less: sooner. More: nearer to what a whole file would sound like.";
        case Param::RvcExtra: return "How much of what you have said before is heard again with every chunk. More: surer, and more work.";
        case Param::RvcSilence: return "What is weaker than this is no voice: the result is silent then, and the card rests.";
        case Param::RvcVad: return "Lets only voices through, not noise that is louder than the threshold (VAD). Switch it off if it swallows breath, whispers or long held notes.";
        case Param::RvcFileCleanup: return "Takes noise out of the recording before it is converted. Light: evenly and gently, for steady noise. Speech: a network that knows speech; music and held notes may suffer.";
        case Param::RvcFileCleanupDb: return "How much Audio Cleanup may take away.";
        case Param::RvcFileHigh: return "RMVPE hears notes above 1040 Hz an octave too low. True Pitch: they come out as sung, up to the ceiling. Fold: an octave lower on purpose, for voices that have never learnt such notes.";
        case Param::RvcFileCeiling: return "The highest pitch that High Notes: True Pitch lets through.";
        case Param::Count: break;
    }
    return "";
}
} // namespace zygote::params

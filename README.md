# ZYGOTE VOICE

**Another voice. The same performance.**

[![Release](https://img.shields.io/github/v/release/ZygoteCode/ZYGOTE-VOICE)](https://github.com/ZygoteCode/ZYGOTE-VOICE/releases) [![Licence](https://img.shields.io/badge/licence-AGPL--3.0-blue)](LICENSE) ![Format](https://img.shields.io/badge/format-VST3-orange) ![Platform](https://img.shields.io/badge/Windows-10%20%7C%2011%20x64-0078d6)

Free, open-source AI voice cloning, voice conversion and vocal restoration in **one VST3 plug-in**. Give it ten seconds of a voice, and that voice says or sings what you perform: your words, your melody, your
timing, your accents, your emotion. **Live in your DAW, 0.4 to 0.6 seconds late**, or on whole files. Speech and singing, Italian and English first. And **the voices that you have trained with RVC or Applio** run in it
too, live a tenth of a second late, with every setting that you know from there. Everything runs on your own computer: no account, no cloud, no subscription, nothing is sent anywhere.

![Your pitch in grey, the new voice in violet](docs/images/performance.png)

## What it does

- **Clones a voice from seconds.** No training, no waiting: record or drop in ten seconds of a voice that you may use, and it is ready. One to three minutes tell it more.
- **Sings.** It learnt from singers, not only from readers. A song stays in its key; if the voice does not reach it, it moves by whole octaves. Vibrato, crescendi and breath stay yours.
- **Works live**, the voice change and the restoration alike, alone or one after the other. The same networks as for files, taught to work a moment at a time. The latency is reported to your DAW, so a playing track
  stays in time.
- **Restores ruined recordings.** Telephones, clipped microphones, codecs, noisy rooms: the voice is not filtered but said anew, in its own sound. In files, what is healthy in the recording keeps its own wave; live,
  everything is said anew.
- **Knows the words.** For a restoration, Whisper large v3 writes down what is said; words it doubts are orange. Correct them, and the network that mends the voice reads them while it listens.
- **Plays your RVC and Applio voices**, versions 1 and 2, live about **0.11 seconds late** and for whole files, with pitch, index, volume envelope, consonants, autotune, formants, four ways to hear the pitch and all the
  rest. They are read as numbers only: nothing in such a file is ever executed. [More](#voices-of-rvc-and-applio)
- **Takes whole folders** and writes WAV, FLAC, OGG, MP3 or M4A.

## Listen

Made by the plug-in's own engine, from people whom none of our lessons has heard. The voices belong to English readers: there is no Italian and no singing in their recordings.

| | Performed | The voice, ten seconds | **As a file** | **Live** |
|---|---|---|---|---|
| English, read | [listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/english_reading_performance.mp3) | [listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/voice_p226.mp3) | **[listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/english_reading_file.mp3)** | **[listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/english_reading_live.mp3)** |
| Italian, angry | [listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/italian_anger_performance.mp3) | [listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/voice_p239.mp3) | **[listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/italian_anger_file.mp3)** | **[listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/italian_anger_live.mp3)** |
| Italian, joyful | [listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/italian_joy_performance.mp3) | [listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/voice_p299.mp3) | **[listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/italian_joy_file.mp3)** | **[listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/italian_joy_live.mp3)** |
| Italian, sad | [listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/italian_sadness_performance.mp3) | [listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/voice_p226.mp3) | **[listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/italian_sadness_file.mp3)** | **[listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/italian_sadness_live.mp3)** |
| Sung: *Caro mio ben* | [listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/song_caro_mio_ben_performance.mp3) | [listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/voice_p239.mp3) | **[listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/song_caro_mio_ben_file.mp3)** | **[listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/song_caro_mio_ben_live.mp3)** |

| | Recorded, and ruined on purpose | **Restored** | **Restored, knowing the words** |
|---|---|---|---|
| English | [listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/restored_english_recorded.mp3) | **[listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/restored_english_restored.mp3)** | **[listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/restored_english_restored_with_words.mp3)** |
| Italian | [listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/restored_italian_recorded.mp3) | **[listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/restored_italian_restored.mp3)** | **[listen](https://github.com/ZygoteCode/ZYGOTE-VOICE/raw/main/docs/audio/restored_italian_restored_with_words.mp3)** |

Who performs and who lends the voice is written [here](docs/audio/README.md).

## Install

1. Download `ZYGOTE-VOICE-v0.2.1-windows-x64-VST3.zip` from the [releases](https://github.com/ZygoteCode/ZYGOTE-VOICE/releases), and copy the folder `ZYGOTE VOICE.vst3` to `C:\Program Files\Common Files\VST3\`.
2. Rescan plug-ins in your DAW and open it on a track.
3. Page **FILE**, button **LOAD EVERYTHING**: the plug-in shows what is loaded, from where, how large it is and under which licence. After your yes it loads the networks, checks each one by its fingerprint and
   tries it on your graphics card.

Then page **VOICES**, **NEW VOICE**, add a recording, **MAKE THE VOICE**, and speak or sing.

Only voices of RVC or Applio? Then step 3 is the page **RVC**: **ADD VOICE**, **LOAD WHAT IS NEEDED** (600 MB), **USE LIVE**.

Everything in one place, or a computer without the internet? Put `ZYGOTE VOICE.vst3` into a folder of its own below `VST3`, and a folder `Networks` beside it. The plug-in then keeps its networks, its settings and your
voices of RVC there instead of in your documents, and the whole folder can be copied to another computer.

![The voices](docs/images/voices.png)

| | |
|---|---|
| Graphics card | DirectX 12 and 4 GB. For live use it has to be about as fast as an RTX 2060. AMD and Intel cards should work; we have only tried NVIDIA |
| Without one | files can be converted on the processor, many times slower than they last. The natural engine does not work live. Voices of RVC: files take about as long as they last; live they come three to four seconds late |
| Disk | about 7 GB for everything, 4 GB without the network that writes down the words; voices of RVC alone 0.8 GB |
| Hosts | any VST3 host. Stereo, mono, mono to stereo |

## Voices of RVC and Applio

Drop the small .pth that a training leaves behind on the page RVC; an .index beside it comes along. The settings are those of Applio, with its names, its ranges and its defaults, once for live and once for files.

![A voice of RVC at work, live](docs/images/rvc.png)

| | |
|---|---|
| Voices | RVC version 1 and 2 and Applio, with or without a pitch, HiFi-GAN, MRF HiFi-GAN, RefineGAN, 24 to 48 kHz |
| What hears the pitch | RMVPE, FCPE, CREPE, SwiftF0 |
| What hears the words | ContentVec, Spin, Spin v2, Chinese, Japanese and Korean HuBERT, or your own |
| Both | Pitch, Search Feature Ratio, Volume Envelope, Protect Consonants, Speaker ID, Autotune, Proposed Pitch, formants |
| Live | Chunk Size, Crossfade Overlap, Extra Conversion, Silence Threshold, voice detection |
| Files | Audio Cleanup, very high notes; several files or folders; WAV, FLAC, OGG, MP3, M4A |

**Files** go the way that Applio goes, step by step: with the same noise given to both, the results differ by what a resampler rounds.

**Live** nothing begins anew with a chunk: the tone under the voice, the noise and the past go on, so two chunks fit together without a search for the place where they do. That is why they can be short. On an RTX 2060
a chunk is 30 ms and costs 14 ms of work; with the 50 ms that are heard ahead your DAW is told **112 to 118 ms**, and in our tests nothing came late. RMVPE or a very large index make it about 130; *Crossfade Overlap* at
20 ms makes it about 20 less, a little rougher.
[How in detail](docs/architecture/rvc.md).

Voices are trained with RVC or Applio, not here. The voices of this plug-in's own engine need no training at all.

## How it works

### The voice

1. **Listening.** Whisper hears what is said, RMVPE how high. Both only listen. A second look at your recording shows how you move your mouth, without your voice.
2. **Finding.** Every phrase gets the seconds of the wanted voice that it needs: the pieces that bring its words and notes closest to a sound of that person.
3. **Speaking.** [Seed-VC](https://github.com/Plachtaa/seed-vc), a flow-matching transformer, goes from noise to a spectrogram in twelve steps, most of them small and at the beginning, where it is settled who says
   what. We taught it what it had not heard enough of: Italian, singing, and emotion that stays.
4. **Sounding.** [BigVGAN](https://github.com/NVIDIA/BigVGAN) makes every sample. Your accents, crescendi and silences come back on it in closed form.

### Live

A network that sees the whole phrase cannot be used live, and a small one that can be used live does not sound the same. So we took the large one and gave it a memory: the voice and everything that has been said
are told to it **once**, and only the new rows are worked out. Then it went to school with itself: the version for files, with the whole phrase before its eyes, showed it every step of the way from noise to voice,
and it learnt to go that way in chunks of a quarter of a second, in four steps instead of twelve. An ear that hears a moment at a time was taught in the same way. [How in detail](docs/architecture/live_engine.md).

![What happens to a quarter of a second](docs/images/chain.png)

### The restoration

A twin of the voice network that learnt to say a ruined recording as it would have sounded in a studio. It hears through the damage with an ear of its own. A small network says how ruined every place is, and what is
healthy stays as it is (in files; live this is still to come). When it knows the text, a third ear reads it, letter by letter and in time, while it listens. [How in detail](docs/architecture/natural_engine.md).

![A recording that ends at 5 kHz, and what is made of it](docs/images/restore.png)

![The words, written down by Whisper; the doubtful one is orange](docs/images/file.png)

## Measured, not promised

Another voice, beside the real person saying or singing the same thing. Nobody in these tables was ever part of a lesson.

| | Like the person<br>(a stranger: 0.1) | Quality of the sound<br>(NISQA, 1 to 5) | Natural<br>(UTMOS or SingMOS, 1 to 5) | Letters heard wrong |
|---|---|---|---|---|
| **Italian, acted with emotion**, 42 sentences: the real person | 0.59 | 3.26 | 2.81 | 5 % |
| &emsp;files | 0.59 | 3.82 | 2.91 | 6 % |
| &emsp;live | 0.54 | 3.67 | 2.85 | 8 % |
| **English, read**, 24 sentences: the real person | 0.85 | 4.05 | 4.19 | |
| &emsp;files | 0.70 | 4.30 | 3.81 | 1 % |
| &emsp;live | 0.65 | 4.09 | 3.86 | 1 % |
| **Songs**, 12 phrases: the real singer | 0.62 | 4.30 | 4.54 | |
| &emsp;files | 0.67 | 4.28 | 4.29 | |
| &emsp;live | 0.64 | 4.00 | 4.16 | |

The melody stays: 8 to 12 cents from the performer's.

The restoration, on 24 recordings that tablets and telephones made in real rooms, beside the same reading in a studio:

| | Quality of the sound | Noise (5: none) | Like the person | Letters heard wrong |
|---|---|---|---|---|
| as they were | 2.19 | 1.70 | 0.83 | 1.5 % |
| files | 3.14 | 3.94 | 0.68 | 4.1 % |
| files, with the right text | 3.11 | 3.97 | 0.68 | 2.4 % |
| live, Natural | 3.48 | 4.12 | 0.64 | 9.1 % |
| live, Natural Fast | 3.36 | 4.14 | 0.63 | 9.8 % |

So it takes the noise away and gives a clean voice, and it pays for that: the person moves a little away, and some sounds are guessed wrong, live more than in files, where healthy places stay and the whole sentence
is heard first. For work that counts use the page FILE, and tell it the text. On 69 recordings that we ruined much
more, 17.9 letters of 100 are heard wrong without a text, 16.3 with what Whisper writes down, 13.2 with a corrected text; the judge himself misses 15.9 in the good recordings.

Live, measured in the plug-in itself at the pace of the clock, on an RTX 2060, a card of 2019. The voice change and the restoration cost the same, also together:

| Quality | Latency, reported to the DAW | Of the time that there is, it uses | Gaps in half a minute |
|---|---|---|---|
| Natural | **0.6 s** | 53 % | none |
| Natural Fast | **0.4 s** | 86 to 93 % | none |
| RVC, 48 kHz, FCPE | **0.11 s** | half | none |

A minute of speech as a file takes about a minute and a half; with a voice of RVC six seconds.

The marks of the voice change were given to the laboratory's version of the engine; that of the plug-in gets the same (24 readings live, 4.08 and 4.09). The live restoration was marked in the plug-in's own. The judges are networks of others, and they are no ears: everything was chosen by
listening in the end. All results, including what did not
work, are in the [results](docs/validation/results.md).

## A young plug-in

It was made and tried on one computer: an RTX 2060 with Windows 11, a test host of our own, and automatic tests. Voices of RVC were tried with voices that we put together from published networks, one of every kind. If you try it with another card, in your DAW or in your language,
[tell us](https://github.com/ZygoteCode/ZYGOTE-VOICE/issues) what you hear, good or bad. That helps most.

## What it does not do

- It does not imitate how the other person speaks. Rhythm and melody are yours: perform like the target if you want to be taken for the target.
- The voice change alone does not take noise or room out of a recording. Switch the restoration on in front of it, or clean the recording first, for example with
  [ZYGOTE REPAIR](https://github.com/ZygoteCode/ZYGOTE-REPAIR): much reverberation is more than the restoration can take away.
- It does not convert choirs, chords or a voice inside a mix.
- It has been tried little on extreme screams, on rap and on tuned vocals.
- A restoration cannot say again what nobody can understand. There the text that you write helps most, and it is still a guess of how it was said.

## Consent and origin

- Making a voice asks for one confirmation: that you may use it. It is yours, or its person has agreed.
- Files that the plug-in writes say in their metadata that a machine has made them. There is no hidden mark in the sound: what your DAW exports says nothing, so say it yourself when a voice could be taken for real.
- There are no voices of known people in it, and there will be none. Do not use it to deceive anybody.

What the law asks of you, in short: [consent and origin](docs/legal/consent_and_provenance.md).

## Build

```powershell
.\scripts\fetch_dependencies.ps1   # JUCE 9.0.7, Catch2 and ONNX Runtime at pinned versions
.\scripts\build.ps1                # Release build and all tests
```

Visual Studio with the C++ workload is all that is needed. The plug-in is in `build\release\Source\ZygoteVoice_artefacts\Release\VST3`. The laboratory (`ML`, Python and PyTorch) is only needed to teach networks; the
plug-in does not know Python.

## Documents

[Natural engine](docs/architecture/natural_engine.md) · [live engine](docs/architecture/live_engine.md) · [voices of RVC](docs/architecture/rvc.md) · [results](docs/validation/results.md) · [how the networks learn](docs/machine_learning/tuning.md) ·
[data](docs/datasets/dataset_registry.md) and [networks of others](docs/datasets/pretrained_registry.md) · [research dossier](docs/research/dossier.md) · [road map](docs/ROADMAP.md) ·
[changelog](CHANGELOG.md)

The documents are in Italian; the code, the interface and this page are in English. In the code there is also a light engine for the processor, older than the natural one: its networks are not part of this release,
and the plug-in shows only what works.

## Thanks and licences

ZYGOTE VOICE is free software under the [GNU Affero General Public License v3.0](LICENSE). It stands on the work of others:

| Network | Of | Licence |
|---|---|---|
| Seed-VC, refined by us (voice, restoration, live) | Songting Liu | GPL-3.0 |
| Whisper small (refined by us) and large v3 | OpenAI | Apache-2.0 |
| BigVGAN v2 | NVIDIA | MIT |
| RMVPE | Haojie Wei et al. | MIT, as its page states |
| CAMPPlus | 3D-Speaker, Alibaba | Apache-2.0 |
| For voices of RVC: ContentVec | Kaizhi Qian et al. | MIT, as its page states |
| FCPE | Yin Luo et al. | CC BY-NC-SA 4.0 |
| CREPE, SwiftF0 | Jong Wook Kim et al., Lars Nieradzik | MIT |
| Spin, Spin v2, Chinese HuBERT | Applio, dr87, TencentGameMate | MIT |
| Japanese HuBERT, Korean HuBERT | rinna, team-lucid | Apache-2.0 |
| DeepFilterNet3 | Hendrik Schröter et al. | MIT or Apache-2.0 |

What a voice of RVC goes through follows [RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) and [Applio](https://github.com/IAHispano/Applio), both MIT: thank you.

Our networks learnt from free collections, among them VCTK, LibriVox, Emozionalmente, VocalSet, URSing, LM-SSD, the Jingju collection, N20EMv2, and in part from [GTSinger](https://github.com/AaronZ345/GTSinger)
(CC BY-NC-SA 4.0). Every collection with its people, its licence and what we took from it is in the [registry](docs/datasets/dataset_registry.md); the software of others is in the
[notices](THIRD_PARTY_NOTICES.md).

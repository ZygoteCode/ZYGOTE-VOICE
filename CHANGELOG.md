# Changelog

## 0.2.1

**Everything in one place, if you like.** Where a folder `Networks` lies beside `ZYGOTE VOICE.vst3`, the plug-in loads its networks from there and keeps them there, with its settings and your voices of RVC. Copy the folder that
holds both to another computer, and it works there without loading anything. An empty folder is enough to begin with. Without one all is as before, in your documents. If nobody may write to it, the networks are used from there and
the rest stays in your documents. The page NETWORKS says where they lie.

## 0.2.0

**Voices of RVC and Applio, live and for files, with every setting of Applio.** A page of their own, RVC.

- Versions 1 and 2, with and without a pitch, HiFi-GAN, MRF HiFi-GAN and RefineGAN, 24, 32, 40 and 48 kHz. An index beside the .pth comes along. Files are read as numbers only.
- **Live** (Quality: RVC) about 0.11 seconds late on an RTX 2060. *Chunk Size* at Auto finds the shortest chunk that your computer holds, 30 ms there, and remembers it. The sine under the voice, all noise and the past
  go on from chunk to chunk, so nothing has to be searched for where two of them meet.
- **Whole files** come out as Applio's own way through a recording makes them, step by step, up to the noise that is new every time. Three minutes take 17 seconds on an RTX 2060; without a card about as long as they last.
- Pitch, index and Search Feature Ratio, Volume Envelope, Protect Consonants, Speaker ID, Autotune with its strength, Proposed Pitch, formants, pitch by RMVPE, FCPE, CREPE or SwiftF0; what is said by ContentVec, Spin,
  Spin v2, Chinese, Japanese or Korean HuBERT, or one of your own. Live also chunk, crossfade, extra conversion, silence threshold and voice detection; for files Audio Cleanup (light, or DeepFilterNet3 for speech) and the
  correction of very high notes. Both pages begin with Applio's defaults, and one button brings them back.
- 34 presets, among them those of Applio.
- The voice is chosen for every instance of the plug-in and saved with the session. Voices that were added with version 0.1.0 have to be added once more.

**Files.** Several files or a whole folder one after the other, into the same folder or another one, as WAV, FLAC, OGG, MP3 or M4A. Each of them says in its metadata that a machine has made it.

**The natural engine** has a Volume Envelope, live and for files: at 100 % the loudness of the new voice as before, at 0 % that of your performance. Input now counts for files too. What it says is what it said in 0.1.0.

**Changed.** The live engine answers its host's thread at once instead of looking every half millisecond. The page SPECTROGRAM is called SPECTRUM.

## 0.1.0

First version.

**The natural engine for files.** The wanted person says or sings what you have performed, copied from recordings alone: ten seconds are enough, up to three minutes are used. Seed-VC, taught Italian, singing and
emotion by us, with twelve steps instead of thirty. Every phrase gets the seconds of the voice that it needs. Breaths are not sung, consonants are left alone, silences stay silent. It watches how the performer moves
the mouth, keeps the height that a mood gives a voice and the pulse of a vibrato, and makes no burst louder than the performer's own.

**The natural engine live.** The same networks, taught to work a moment at a time, for the voice change and for the restoration.

- Quality *Natural* makes 279 ms at a time, *Natural Fast* 139 ms. The latency is that, a little of what comes, and the time that your graphics card needs: 0.6 and 0.4 seconds on an RTX 2060. The host is told
  once and it stays.
- The voice and everything that has been said are remembered on the card, so a chunk costs only its own rows. An ear that hears a moment at a time, taught for this.
- Speech goes to the usual pitch of the voice, songs move by whole octaves; what is usual for you is learnt in eight seconds and saved with the session, so that a song sounds the same every time.
- A computer that is too slow leaves gaps and says so. It never lets the original voice through by mistake.
- Bounces and exports wait for the networks: nothing is lost there.

**The restoration.** A bad recording is said anew by its own voice. In files, what is healthy in it keeps its own wave (Faithful / Clean says how much is forgiven); live, everything is said anew. For files it can be told the words: Whisper large v3 writes
them down with their times, the doubtful ones are orange, you correct them, and an ear that can read listens again with the text in its hand.

**Voices.** A library with one confirmation that the voice may be used, search, tags, export, import, and deletion for good. Voices trained with RVC v2 or Applio (.pth and .index) for whole files, read as numbers only.

**The plug-in.** VST3 for Windows. Seven pages: voices, restore, performance, spectrogram, chain, file, networks. Presets for speech, songs, harmonies and mending; undo, A/B. Networks are loaded with one button after you
have seen name, size, source and licence, checked by their fingerprint and tried on your card. Converted files say in their metadata that a machine has made them.

**The laboratory.** Everything that was used to teach and to judge the networks is in `ML`, with the results, also of what did not work, in `docs/validation/results.md`.

"""Writes Presets/factory.json. Every preset is a line here: name | for what | what it does | values. Values that are not named stay at
their defaults, and what a preset sets is what its text says: tests check names, ranges, texts and that no two presets are the same.

    python Presets/make_presets.py"""
import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFS = {}
for m in re.finditer(r'^ZV_(FLOAT|CHOICE|BOOL)\s*\((\w+),\s*"(\w+)",\s*"([^"]+)",\s*(\w+),\s*(.+)\)\s*$', (ROOT.parent / "Source/DSP/Engine/ParameterTable.def").read_text(encoding="utf-8"), re.M):
    kind, _, key, name, section, rest = m.groups()
    v = [x.strip() for x in rest.split(",")]
    if kind == "FLOAT":
        DEFS[key] = dict(name=name, low=float(v[0]), high=float(v[1]), default=float(v[2]))
    elif kind == "CHOICE":
        labels = v[1].strip('"').split("|")
        DEFS[key] = dict(name=name, labels=labels, default=labels[int(v[0])])
    else:
        DEFS[key] = dict(name=name, labels=["Off", "On"], default=int(v[0]) == 1)
SHORT = dict(sim="similarity", tim="timbre", acc="accent", tex="texture", sta="stability", form="formant", blend="blend", mode="pitchMode", st="transpose", det="pitchDetail", pro="prosody", lock="melodyLock", vib="vibrato",
             emo="emotion", exp="expression", art="articulation", bre="breath", reg="register", mat="material", lane="layerOn", lvl="layerLevel", pan="layerPan", lst="layerPitch", late="layerDelay", mix="mix",
             rest="restoreOn", clean="restore", lost="lost", enh="enhance", same="samePerson", change="convertOn")
# Voices of RVC: f.. for files, l.. for live.
for one, of in (("f", "rvcFile"), ("l", "rvc")):
    SHORT.update({one + k: of + v for k, v in dict(pitch="Pitch", index="Index", env="Envelope", prot="Protect", ear="Ear", tune="Autotune", much="AutotuneAmount", find="Proposed", hz="ProposedHz", body="Formant", tim="Timbre").items()})
SHORT.update(fclean="rvcFileCleanup", fdb="rvcFileCleanupDb", fhigh="rvcFileHigh", lnear="rvcCrossfade", lpast="rvcExtra", lquiet="rvcSilence", lvoice="rvcVad")
CHOICE = dict(speech="Speech", singing="Singing", auto="Auto", voice="Match Voice", octave="Match Octave", own="As Performed", on="On", off="Off",
              rmvpe="RMVPE", fcpe="FCPE", crepe="CREPE", swift="SwiftF0", light="Light", true="True Pitch", fold="Fold")

B = "Needs a voice in Target B; without one it sounds like Target A alone."
L2 = "The second lane costs as much processor time as the first."
R = "How close it comes depends on the reference: ten seconds are enough to begin, one to three minutes tell more."
OWN = "Give your own voice, recorded on a good day, as the target. It does not remove noise or room."
DRY = "It removes neither noise nor room: clean those first. The voice change is off."
N = "For the natural engine: it needs its networks (page FILE) and, live, a graphics card. "  # sets only what that engine follows (LiveNatural::usesForFiles): a build without the light engine shows no others
RF = "For a voice of RVC or Applio on the FILE page. Speaker ID and Embedder belong to the voice and stay as they are."
RL = "For a voice of RVC or Applio while you speak or sing: Quality has to be RVC. Chunk Size, Speaker ID and Embedder stay as they are."
TABLE = {
"RVC Files": ("", RF, """
Applio's Defaults | Any recording, and the live voice | What both pages of Applio begin with. |
Good For Anything | Any recording, voices with an index | Applio's preset of this name: mostly your own loudness, and consonants that do not tear. | fenv=30 fprot=0.33
Music | Songs | Applio's preset of this name: three quarters of your own loudness. | fenv=25 fprot=0.33
Low Voice For A High One | A low singer, a high voice | An octave up, and half of your loudness. | fpitch=12 fenv=50 fprot=0.33
High Voice For A Low One | A high singer, a low voice | An octave down, and half of your loudness. | fpitch=-12 fenv=50 fprot=0.33
Finds A Low Voice | Speech for a voice around 155 Hz | Looks for the way from your usual pitch to that of the voice by itself, in whole semitones. | ffind=on fhz=155 fprot=0.33
Finds A High Voice | Speech for a voice around 255 Hz | The same for higher voices. | ffind=on fhz=255 fprot=0.33
Tuned Lead | Sung takes that are nearly right | Goes six tenths of the way to the nearest note. | ftune=on fmuch=60 fenv=40 fprot=0.33
Hard Tune | Hooks and effects | All of the way to the nearest note. | ftune=on fmuch=100 fenv=60 fprot=0.33
Larger Body | From female to male | Moves the resonances of the recording down before the voice says it. | fbody=on ftim=0.8 fpitch=-7 fprot=0.33
Smaller Body | From male to female | Moves the resonances of the recording up before the voice says it. | fbody=on ftim=1.2 fpitch=7 fprot=0.33
Noisy Speech | Speech with a noisy room behind it | Cleaned by a network that knows speech, then converted. | fclean=speech fdb=18 fenv=60 fprot=0.33
Hiss Behind A Song | Songs with steady noise | Takes a little of the noise away, evenly, and leaves held notes alone. | fclean=light fdb=10 fenv=30 fprot=0.33
Highest Notes | Sopranos, whistle notes | Notes above 1040 Hz come out as high as they were sung. | fhigh=true fenv=40 fprot=0.33
Highest Notes, Folded | The same for voices that have never learnt them | Such notes come an octave lower instead of breaking. | fhigh=fold fenv=40 fprot=0.33
Your Loudness | Takes that already sit in a mix | Exactly as loud as the original at every moment. | fenv=0 fprot=0.33
All Of The Voice | Voices with a good index | All of the way to the sounds of the training: the strongest accent and colour. | findex=100 fprot=0.2
Few Artefacts | Difficult recordings, small trainings | Leans little on the index and leaves consonants alone. | findex=30 fprot=0.2 fenv=60
Clean And Dry Song | Studio vocals without effects | CREPE hears the pitch, which likes clean recordings. | fear=crepe fenv=30 fprot=0.33
"""),
"RVC Live": ("", RL, """
Live Talk | Calls, streams, games | As Applio does it, with a little of your own loudness. | lenv=70
Live Song | Singing | Held notes and breath pass the gate, RMVPE hears the pitch, and most of the loudness is yours. | lear=rmvpe lvoice=off lquiet=-70 lenv=40
As Soon As Possible | Talking to people who hear you live | Hears only two hundredths of a second ahead: thirty milliseconds earlier, a little rougher. | lnear=20
As In A File | Recording with the live voice | Hears further ahead and further back: later, and nearer to what the FILE page gives. | lnear=120 lpast=4 lear=rmvpe
Live, An Octave Up | A low voice that speaks as a high one | Twelve semitones up. | lpitch=12
Live, An Octave Down | A high voice that speaks as a low one | Twelve semitones down. | lpitch=-12
Live, Finds A Low Voice | Voices around 155 Hz | Finds the way from your usual pitch to that of the voice while you speak. | lfind=on lhz=155
Live, Finds A High Voice | Voices around 255 Hz | The same for higher voices. | lfind=on lhz=255
Live Tuned | Singing on a stage | Six tenths of the way to the nearest note. | ltune=on lmuch=60 lvoice=off lenv=50
Live Hard Tune | The effect | All of the way to the nearest note. | ltune=on lmuch=100 lvoice=off lenv=70
Live With Index | Voices with an index, fast computers | Half of the way to the sounds of the training: more of its accent, a little more work. | lindex=50
Live, Your Loudness | Expressive speech | As loud as you are, half a second at a time. | lenv=0
Live, Larger Body | From female to male | Resonances down and seven semitones lower. | lbody=on ltim=0.8 lpitch=-7
Live, Smaller Body | From male to female | Resonances up and seven semitones higher. | lbody=on ltim=1.2 lpitch=7
Live In A Noisy Room | Keyboards, fans, other people | Only what is louder than -45 dB and sounds like a voice comes through. | lquiet=-45 lenv=80
"""),
"Natural Speech": ("mat=speech", N + R, """
Straight Reading | Audiobooks, courses, documentaries | Goes to the usual pitch of the voice. Your accents stay, a little softer; in files half of what excitement adds to your pitch stays. | exp=80 emo=50
Actor | Scenes and characters | Your accents and a little more of them, and all of the height to which a mood lifts you. | exp=125
Newsreader | Announcements, instructions | Calm and even: half of your swell and, in files, none of the height of a mood. | exp=55 emo=0
Close To The Microphone | Soft speech, night radio | In files your breath comes back on the new voice. | exp=90 bre=85
"""),
"Natural Songs": ("mat=singing", N + R, """
Lead Vocal | Any song | The melody stays in its key. If the voice does not get there, it moves by whole octaves. | exp=100
Lead Vocal, Large | Choruses, slow songs | Your crescendi come back larger than you sang them. | exp=130
Lead Vocal, Level | Dense mixes | Half of your crescendi: less work for the compressor. | exp=50
Lead Vocal With Air | Ballads | In files your breath comes back above 1.5 kHz. | bre=80
An Octave Higher | A low singer for a high voice | Exactly twelve semitones up, whatever the voice would choose. | mode=own st=12
An Octave Lower | A high singer for a low voice | Exactly twelve semitones down. | mode=own st=-12
"""),
"Natural Harmonies": ("mat=singing mode=own", "Parallel: it knows no scale, so check every note against the chords. Render it and put it beside the lead. " + N, """
A Major Third Above | A second voice in major | Four semitones over the lead. | st=4
A Minor Third Above | A second voice in minor | Three semitones over the lead. | st=3
A Fourth Below | A calm second voice | Five semitones under the lead. | st=-5
A Fifth Above | Open, wide choruses | Seven semitones over the lead. | st=7
A Major Sixth Below | Warm second voices | Nine semitones under the lead. | st=-9
"""),
"Natural Mending": ("rest=on change=off", N + DRY, """
My Good Voice | A bad recording of somebody whose good recordings you have | Give the good ones as the target: the voice is theirs, the performance is the one of the bad recording. | same=on
Keep What Is Good | A recording with a few bad moments | In files only what is certainly ruined is made anew. | clean=15
Say It All Anew | Telephones, dictaphones, answering machines | In files nothing of the old wave stays. | clean=100
"""),
"Natural Repair And Change": ("rest=on", "What cannot be understood in the recording cannot be said again. " + N + R, """
Bad Recording, Another Voice | Messages, calls, old tapes | Heard through the damage, said in the other voice. | sim=100
Bad Song, Another Voice | Rehearsals, old demos | The same, and the melody stays in its key. | mat=singing
Phone Call, Another Voice | Calls and answering machines | The same for speech: it goes to the usual pitch of the voice. | mat=speech
"""),
"Restoration": ("rest=on change=off", DRY, """
Faithful Repair | A recording with small faults | Repairs only what the network is sure of; everything else is left exactly as it is. | clean=22
Everyday Repair | Any recording that sounds worse than the voice did | The most likely voice behind the recording. | clean=50
Full Recomposition | A recording that is nearly lost | The most alive result: movement that the damage has flattened is given back. | clean=100 tex=70
Telephone | Calls and answering machines | Makes the bands above 3.4 kHz anew, a little quieter than they may have been. | clean=60 lost=75 enh=25
Video Call | Meetings recorded from the call | Undoes the narrow, watery sound of a call codec. | clean=65 enh=30 mat=speech
Voice Note | Messages from a messenger | Low bitrate and a small microphone. | clean=60 enh=40 mat=speech
Muffled Microphone | A microphone in a pocket, behind a mask or turned away | Brings back the highs that are still there and makes the lost ones anew. | clean=55 enh=20
Clipped Take | A good take that was too loud | Takes the crackle of overload out of the envelopes; the colour stays that of the take. | clean=50 enh=0 tex=60
Low Bitrate | Old downloads, internet radio | Fills the holes of a lossy codec. | clean=55 lost=90
Over-Cleaned Voice | Speech that a noise reduction has eaten into | Gives back what went with the noise. | clean=75 lost=85
Squashed Voice | Speech after a hard compressor | A calmer balance of vowels and consonants. | clean=50 enh=15
Archive Speech | Old interviews and tapes | Careful with an old voice: little is invented. | clean=35 lost=50 enh=25 mat=speech
Archive Singing | Old song recordings | As careful, for songs. | clean=35 lost=45 enh=15 mat=singing
Missing Highs Only | A clean recording with a low sampling rate | What is there is hardly touched; above it new sound begins. | clean=40 lost=100
No Invention | Documents and evidence of what was said | Repairs what is there, never adds a band that is not. | clean=40 lost=0
"""),
"Quick Enhancement": ("rest=on change=off clean=0", "Needs no network. A recording that already sounds like a studio is left alone. " + DRY, """
Studio Polish | Any voice, first choice | Half of the way to the average colour of a studio, gentle dynamics. | enh=50
Podcast Polish | Two people, two microphones | Brings both to the same colour and an even loudness. | enh=75 mat=speech
Singer Polish | A dry vocal before the mix | A light hand: colour first, dynamics hardly. | enh=35 mat=singing
Strong Polish | A boomy room microphone or a thin headset | All of the way. | enh=100
Hint Of Polish | A good microphone in the wrong place | Only the worst bumps go. | enh=20
"""),
"Repair Then Change": ("rest=on", "Two steps in a row: what the repair gets wrong, the voice change hears too. " + R, """
Phone Call To Voice | A caller who becomes somebody else | Repairs the call first, so that the words are understood, then changes the voice. | clean=60 enh=20 mat=speech sim=97
Damaged Song To Voice | A vocal extracted from an old mix | The melody stays in the key. | clean=60 mat=singing sim=96
Clean Source, Same Colour | Several badly matched recordings that go to one target | Evens out the microphones before the change. | clean=30 enh=60 sim=97
Rescue And Replace | A ruined take that is only good for its words and timing | Everything that can be made anew is made anew. | clean=100 sim=100 tex=40
"""),
"Speech": ("mat=speech", R, """
Natural Conversation | Everyday talk | Moves to the target voice and keeps the ease of the talk: small breaths and quick consonants stay yours. | sim=92 art=40 bre=80
Podcast Voice | Podcasts, one speaker at a microphone | Close to the target with an even timbre over a long talk. | sim=95 sta=55 art=35 exp=90
Radio Presenter | Radio and streams with a full voice | The whole timbre of the target, with a little less swing in the loudness. | sim=100 sta=50 exp=85 emo=105
Streaming Voice | Games and live chat | Quick to follow, forgiving with laughter and sudden loud words. | sim=90 sta=30 art=45 emo=90
Commercial Voice | Short spots and announcements | Bright delivery: effort and loudness go further than you did. | sim=100 emo=120 exp=115 art=40
Interview | Two people who take turns, each on a track of their own | Restrained change that never draws attention to itself. | sim=85 sta=60 bre=85
Lecture | Long, clear explanation | Steady timbre, consonants as clear as yours, little of the target's accent. | sim=94 acc=25 sta=65 art=50
News Reader | Neutral reading | Intonation moves a little towards the range of the target, timbre stays calm. | sim=100 pro=80 sta=60 emo=85
Sports Commentary | Excited, fast and loud speech | Follows every rise in effort, holds nothing back. | sim=92 emo=125 exp=110 sta=20 art=50
Voice Message | Short clips recorded on the phone | Mild settings that cope with a simple source. | sim=88 tex=70 sta=60
Close Talk | Quiet voice near the microphone | Leaves breath and mouth sounds of the performance in place. | sim=95 bre=95 emo=90 tex=95
Fast Speech | Quick talkers | Lets the change move as fast as the words. | sim=95 sta=10 art=60
Slow Speech | Calm, slow talkers | Smooth change of timbre with long vowels in mind. | sim=98 sta=70 art=20
Whisper Preservation | Whispered passages | Whispers and sighs stay entirely yours; only voiced sounds change. | sim=95 bre=100 art=40 emo=90
Quiet Speaker | Soft voices with little energy | Raises neither level nor effort, keeps the softness. | sim=92 emo=80 exp=95 bre=90
Neutral Speech | First step for any speech | Everything at the middle of the road. | sim=95 sta=45 pro=95
Presentation | A talk in front of people | Projection of the speaker goes along, timbre stays steady. | sim=97 emo=110 sta=55 exp=105
Phone Reference | A target that was recorded over the telephone | Highs are filled in from similar voices; sounds are said your way, because such a reference tells little about them. | sim=90 tim=80 acc=20 sta=70
"""),
"Narration": ("mat=speech", R, """
Broadcast Narration | Reports and features | Full target timbre, even over minutes. | sim=100 sta=65 exp=90
Documentary Narration | Nature and history films | Calm, warm reading with the pauses untouched. | sim=98 sta=70 emo=90 bre=85
Audiobook | Hours of reading | The least drift: timbre is held from chapter to chapter. | sim=96 sta=80 art=30 bre=85
Cinematic Narration | Film openings | Larger than life: effort and loudness are carried further. | sim=100 emo=115 exp=120 sta=55
Trailer Narration | Trailers and teasers | A larger body and a little lower than the match. | sim=100 form=-1 st=-1.5 emo=120 exp=115
Children's Story | Reading to children | Wide intonation stays wide, characters may change quickly. | sim=94 pro=100 sta=25 emo=115
Poetry Reading | Verse | Every shade of loudness and breath is kept. | sim=93 exp=110 bre=95 art=35
E-Learning | Courses and tutorials | Clear consonants said your way, no surprises. | sim=95 acc=20 sta=70 art=55 exp=85
Museum Guide | Audio guides | Friendly and even. | sim=95 sta=65 pro=90 exp=90
Meditation Guide | Very calm speech | Soft effort, slow change of timbre, breath stays. | sim=92 emo=60 sta=85 bre=100
Corporate Narration | Product and company films | Sober, close to the target. | sim=98 emo=90 sta=60 pro=90
Long Form Narration | Several sessions that have to match | Holds the timbre as still as it goes. | sim=97 sta=95 tim=90
"""),
"Acting": ("mat=speech", R, """
Voice Acting | Scenes with changing moods | Moods pass through freely, timbre is the target's. | sim=97 emo=115 exp=110 sta=25
Character Performance | A role of its own | Strong target timbre with your intonation. | sim=100 emo=110 tex=90 art=35
Emotional Performance | Tears, joy, anger | Nothing is smoothed: every change of effort reaches the voice. | sim=94 emo=135 exp=120 sta=10 bre=95
Shouted Lines | Shouting and calling | The brightness of a shout follows your effort. | sim=90 emo=130 exp=105 sta=15 tex=100
Laughing And Crying | Broken, irregular voice | Keeps the roughness and lets go of the target where sounds are not speech. | sim=82 tex=100 sta=10 bre=100
Old Character | An aged role | A larger throat, less range, roughness kept. | sim=95 form=-1.2 pro=85 tex=100 st=-1
Young Character | A youthful role | A smaller throat and a slightly higher line. | sim=95 form=1.5 st=2 emo=110
Giant | Huge figures | Far below the target with a much larger body. | sim=100 form=-4 st=-5 emo=110 exp=110
Small Creature | Tiny figures | Far above the target with a much smaller body. | sim=100 form=4 st=6 emo=115 sta=20
Whispered Secret | Half-whispered lines | Breath stays yours, the little voice there is changes. | sim=96 bre=100 emo=70 tex=95
Battle Lines | Fighting scenes | Loud, rough and immediate. | sim=92 emo=140 exp=110 tex=100 sta=0
Calm Villain | Slow, controlled menace | Little effort, narrow intonation, very steady timbre. | sim=100 emo=70 pro=70 sta=75 form=-0.6
Nervous Character | Hurried, unsteady speech | Every tremble of the pitch passes. | sim=95 det=100 vib=130 sta=5 art=55
"""),
"Dubbing": ("mat=speech", R, """
Dubbing Natural | Replacing a line on screen | Timing and loudness are yours to the frame; the timbre is the target's. | sim=96 art=45 bre=80
Dubbing Expressive | Strong scenes | As above, with the full swing of effort. | sim=97 emo=120 exp=115 sta=20
Lip Sync Articulation | Mouths in close-up | The quick movement of your articulation is kept almost whole. | sim=92 art=80 sta=15
Accent Kept | A speaker of another language or region | The sounds stay shaped as you shape them; colour and body come from the target. | sim=88 tim=55 art=60
Background Figure | People in the distance | Clearly another person, without precision. | sim=80 tim=70 sta=60 tex=60
ADR Match | A line recorded again later | Gentle and steady, for the same person on another day. | sim=75 mode=own sta=70 bre=90
Neutral Interpreter | Voice-over translation | Narrow intonation, calm loudness. | sim=97 pro=65 exp=75 emo=75 sta=65
"""),
"Pop And Rock": ("mat=singing", R, """
Natural Singing Conversion | Any song, first choice | The melody stays in the key, vibrato and glides stay as sung. | sim=95 sta=45
Natural Pop | Unhurried pop leads | Close to the target, breath and small slides untouched. | sim=95 bre=80 art=30
Modern Pop | Dense, upfront pop | All of the target's timbre with an even level. | sim=100 exp=80 sta=50 tex=75
Rock Vocal | Sung with force | Roughness of the performance goes along. | sim=93 tex=100 emo=120 sta=20
Soft Vocal | Quiet, near singing | Air and softness stay. | sim=94 bre=95 emo=80 exp=95
Expressive Singing | Big dynamic range | Loudness and effort go a little further than sung. | sim=96 emo=120 exp=115 sta=25
Power Ballad | From a whisper to full voice | Follows the whole way of the effort; calm on long notes. | sim=97 emo=125 exp=110 sta=50
Indie Vocal | Characterful, unpolished | Keeps cracks and air. | sim=88 tex=100 bre=95 art=45
Folk Vocal | Plain, narrative singing | Words first. | sim=92 art=50 emo=95 sta=40
Country Vocal | Twang and slides | Quick turns of the timbre and all slides are kept. | sim=92 art=55 det=100 sta=20
Dance Vocal | Short hooks | Tight, bright, even. | sim=100 exp=70 sta=60 tex=70 emo=110
Metal Clean Vocal | Clean lines over heavy guitars | Strong effort, steady vowels. | sim=96 emo=130 sta=55 tex=90
Acoustic Session | One voice, one instrument | Nothing exaggerated, nothing removed. | sim=93 bre=90 tex=95 sta=40
Demo Singer | A guide vocal for another singer | As near to the target as the reference allows. | sim=100 tim=100 art=15 sta=40
"""),
"Soul And Jazz": ("mat=singing", R, """
Soul | Runs, slides and rasp | Fast changes stay fast, rasp stays. | sim=93 tex=100 emo=115 sta=15 det=100
R&B | Smooth, agile singing | Runs pass untouched, timbre is silkier. | sim=96 sta=30 tex=75 bre=85
Gospel | Full voice with big climbs | Effort goes all the way up. | sim=94 emo=130 exp=110 sta=20
Jazz Vocal | Free phrasing, late vibrato | Pitch exactly as sung, light hand on the timbre. | sim=90 vib=100 exp=105 bre=85
Blues Vocal | Rough and bent notes | Bends and roughness first. | sim=88 tex=100 det=100 emo=115 sta=10
Neo Soul | Half-voice and layers | Air and closeness, even level. | sim=94 bre=95 emo=85 exp=85 tex=85
Bossa Nova | Almost spoken, very soft | Straight tone, soft effort. | sim=94 vib=70 emo=70 bre=95 sta=55
"""),
"Rap": ("mat=speech lock=on", "Rhythm and words are never touched. " + R, """
Rap | Rhythmic speech | Consonants and attack stay yours, the body is the target's. | sim=95 art=60 sta=15 emo=110
Melodic Rap | Between speech and song | Moves by octaves only, so the notes stay in the key. | sim=95 mode=octave art=50 sta=25 mat=singing
Fast Rap | Double time | The quickest settings there are. | sim=92 art=75 sta=0 tex=85
Trap Melody | Sustained, processed hooks | Even and dense, small pitch movements calmed. | sim=100 mode=octave det=70 vib=50 exp=70 sta=55 mat=singing
Spoken Hook | A spoken line over a beat | Large and steady. | sim=100 form=-0.5 exp=80 sta=50
Ad Libs | Shouts and calls behind the lead | Clearly another colour, loose precision. | sim=85 emo=130 tex=100 sta=0
"""),
"Stage": ("mat=singing", "Trained voices differ most in how they use their registers: a reference with high and low notes helps. " + R, """
Operatic Reference | Trained voices, long lines | Vibrato and register as sung, steady vowels. | sim=95 vib=100 reg=100 sta=60 emo=105
Musical Theatre | Song that tells | Words as clear as yours with all the drama. | sim=95 art=55 emo=120 exp=110
Choir Voice | One voice for a section | Little that sticks out: calm loudness, gentle vibrato. | sim=90 vib=60 exp=75 emo=80 sta=70
Classical Song | Lieder, art song | Fine shades of loudness and vowel colour. | sim=93 exp=110 tim=90 sta=45
Belting | Loud notes in chest voice | Effort decides the brightness, not the pitch. | sim=94 emo=135 reg=100 sta=25
Recitative | Sung speech | Quick words on held harmony. | sim=94 art=65 sta=20 vib=80
"""),
"Registers And Ornaments": ("mat=singing", R, """
Falsetto Preservation | Songs that change into falsetto | Your register decides: falsetto stays falsetto. | sim=94 reg=100 emo=100 sta=15
Vibrato Preservation | Long notes with vibrato | Rate and depth of the vibrato stay to the cent. | sim=96 vib=100 det=100 sta=60
Melisma Preservation | Fast runs | The timbre follows note by note. | sim=95 sta=0 det=100 art=35
Glissando Preservation | Slides and portamento | Nothing holds the pitch or the vowel back. | sim=95 sta=10 det=100 pro=100
High Register | Head voice and high notes | Calm settings for the few partials of high notes. | sim=93 sta=60 tex=70 reg=100
Low Register | Deep notes | Keeps the grain of low notes. | sim=95 tex=100 sta=40 reg=100
Head Voice | Light singing above the break | Soft effort, own register. | sim=93 emo=80 bre=85 reg=100
Chest Voice | Full singing below the break | More effort, own register. | sim=95 emo=115 reg=100
Vocal Fry | Creaky onsets and ends | Irregular pulses stay as they are. | sim=88 tex=100 sta=10 det=100
Straight Tone | Less vibrato | Takes the vibrato out and leaves slides and scoops. | sim=95 vib=0
Gentle Vibrato | Vibrato at half its depth | Calmer long notes. | sim=95 vib=50
Wide Vibrato | Vibrato half as deep again | Larger long notes. | sim=95 vib=150
Target's Register | A song that lies elsewhere in the target's range | The voice sounds as the target does at this very height, not at yours. | sim=97 reg=0
Breathy Singing | Air in the tone | Quiet noise of the performance stays yours. | sim=92 bre=100 emo=75
"""),
"Pitch And Key": ("", R, """
Keep The Key | A song that has to stay exactly where it was sung | No transposition at all, whatever the two voices are. | mode=own mat=singing sim=95
Nearest Octave | Songs for a voice of another range | Moves by whole octaves so that the notes fit both the key and the target. | mode=octave mat=singing sim=95
Octave Up | A low take for a high voice | One octave above what was sung. | mode=own st=12 mat=singing sim=95 sta=50
Octave Down | A high take for a low voice | One octave below what was sung. | mode=own st=-12 mat=singing sim=95 sta=50
Speech At My Pitch | Speech that keeps its height | Only the timbre changes; the ear may still hear you in the melody of the speech. | mode=own mat=speech sim=97
Target's Intonation | Speech with the range of the target | The melody of the sentence is widened or narrowed to what the target does. | mat=speech pro=0 sim=100
Two Semitones Up | A key change | The target's voice, a whole tone higher than sung. | mode=own st=2 mat=singing sim=95
Two Semitones Down | A key change | The target's voice, a whole tone lower than sung. | mode=own st=-2 mat=singing sim=95
Calm Pitch | Unsteady long notes | Quick jitter of the pitch is halved; notes are not corrected. | det=50 vib=80 mat=singing sim=95
"""),
"Doubles And Harmonies": ("lane=on", L2, """
Subtle Double | Thickening a lead | A second voice a few cents and 18 ms away, well under the first. | lvl=-12 lst=0.08 late=18 pan=20 sta=40
Wide Double | Wide choruses | The second voice sits to the right, late and slightly flat. | lvl=-7 lst=-0.1 late=26 pan=80
Octave Below | Dark layer | The target an octave under itself. | lvl=-9 lst=-12
Octave Above | Bright layer | The target an octave above itself. | lvl=-12 lst=12
Fifth Above | Open harmony | A parallel fifth above; it does not follow a key. | lvl=-9 lst=7 pan=30 mat=singing
Fourth Below | Open harmony | A parallel fourth below; it does not follow a key. | lvl=-8 lst=-5 pan=-30 mat=singing
Major Third Above | Parallel major third | For single lines and effects; it does not follow a key. | lvl=-10 lst=4 pan=35 mat=singing
Slap Voice | Short echo by another voice | The second voice answers after 60 ms. | lvl=-10 late=60 pan=-40
Duet | Two targets at once | Put a voice into Second Lane: both sing the same line. | lvl=-3 pan=45 late=9
Low Floor | Weight under a chorus | An octave lower, far back. | lvl=-15 lst=-12 late=12 sta=80
Crowd Of Two | Shouted group lines | Loose double with more effort. | lvl=-4 lst=-0.35 late=38 pan=60 emo=125 sta=0
"""),
"Voice Identity": ("", R, """
Zero-Shot Natural | A voice from a short recording | Close to the target, held back where the reference says little. | sim=92 tim=90 sta=50
Zero-Shot High Similarity | A voice from a good recording of a minute or more | Everything the reference tells. | sim=100 tim=100 art=10 sta=35 reg=60
Stable Identity | Long programmes | The timbre does not wander. | sim=97 sta=100
Maximum Performance Preservation | When the performance matters most | The largest share of you that still sounds like somebody else. | sim=80 tim=60 art=80 bre=100 tex=100 sta=20
Maximum Target Timbre | When the target matters most | The largest share of the target. | sim=100 tim=100 tex=40 art=0 bre=20 sta=30 reg=40
Conservative Conversion | Critical listeners | A safe distance on the way to the target. | sim=70 tim=70 sta=60 tex=90
Expressive Conversion | Lively speech and song | Strong target, strong performance. | sim=95 emo=125 exp=115 sta=15
Custom Trained Voice | A voice made from many minutes | Made for voices with a lot of material: the answers are certain, so nothing is held back. | sim=100 tim=100 sta=15 art=15 reg=80
Colour Only | A gentle change of colour | Only the average difference of the two voices, the same for every sound. | sim=100 tim=0
Half Way | A voice between the two | Half of the way from you to the target. | sim=50 mode=own
Short Reference | Five to fifteen seconds of target | More weight on what all sounds have in common, calmer change. | sim=90 tim=65 sta=75
Long Reference | Several minutes of target | Sound by sound as the target makes them. | sim=100 tim=100 sta=25 art=20
First Try | Before anything else | The defaults with a little more calm. | sim=95 sta=50 art=35
"""),
"Identity Restoration": ("mode=own", OWN, """
My Own Voice | Bringing a voice back to itself | Two thirds of the way to your own reference, at your pitch. | sim=66 sta=60 art=40
Tired Voice | The last takes of a long day | Colour of the fresh voice, strength of the performance. | sim=75 sta=65 emo=90 tex=80
Two Sessions Matched | Takes from different days | Pulls both to the same reference, sound by sound. | sim=80 sta=70 tim=80
Consistent Takes | A comp of many takes | Slow and gentle: only the average colour is matched. | sim=85 tim=20 sta=80
Drift Held | A voice that changes over a long session | The strongest hold on the timbre. | sim=85 sta=100 tim=75
Older Recording | A recording of the same person years ago | Goes further, keeps the articulation of the day. | sim=90 art=50 sta=55
After An Illness | A voice that has lost its body | Most of the way to the healthy reference; breath stays honest. | sim=88 emo=95 bre=80 sta=60
Damaged Take, My Voice | A damaged recording of yourself, with good ones to compare | What the recording still has stays; what it has lost comes from your own voice. | rest=on same=on clean=60 sim=100
Phone Call, My Voice | You on the telephone | The bands that the line cut off are filled the way you sound. | rest=on same=on clean=65 sim=100 mat=speech
Old Song, My Voice | An old recording of your singing | Careful repair, with today's voice as a witness. | rest=on same=on clean=40 sim=100 mat=singing
"""),
"Blend": ("", B, """
Reference Blend | A new voice from two | Half of each: the way both voices shape every sound is averaged. | blend=50 sim=97
Quarter Blend | A touch of the second voice | Three parts of A, one of B. | blend=25 sim=97
Three Quarter Blend | Mostly the second voice | One part of A, three of B. | blend=75 sim=97
Blend For Speech | A speaker that nobody is | Half and half with steady timbre. | blend=50 mat=speech sta=65 sim=100
Blend For Singing | A singer that nobody is | Half and half; the melody stays in the key. | blend=50 mat=singing sta=45 sim=100
Between High And Low | One high and one low voice | The middle of both at your own pitch. | blend=50 mode=own sim=95 form=0
"""),
"Creative": ("", "An effect, not a natural voice. " + R, """
Smaller Throat | Lighter characters | The target with formants two semitones higher. | form=2 sim=100
Larger Throat | Darker characters | The target with formants two semitones lower. | form=-2 sim=100
Cartoon | Bright, fast and small | High, small and exaggerated. | form=4.5 st=7 emo=130 exp=120
Monster | Low, large and rough | Very low and very large. | form=-5 st=-9 tex=100 emo=120
Even Speaker | Speech without mood | Loudness and intonation are flattened. | mat=speech pro=20 exp=30 emo=0 vib=0
Exaggerated Drama | Overacting | Effort and loudness beyond what was performed. | emo=150 exp=145 sta=10
Steady Machine | A still, even voice | No vibrato, no jitter, no mood. | vib=0 det=0 emo=0 exp=40 sta=90 tex=20
Mask | Hard to recognise, still clear | Moderate change in pitch and body, words untouched. | sim=100 form=-1.5 st=-2 art=50 tex=30
Parallel Shadow | You and the target together | Half of the original is mixed in, in time with the conversion. | mix=50 mode=own sim=100
"""),
}


def build():
    out, names, seen = [], set(), {}
    for category, (common, limits, lines) in TABLE.items():
        for line in lines.strip().splitlines():
            name, source, text, values = (x.strip() for x in line.split("|"))
            p = {}
            for part in (common + " " + values).split():
                k, v = part.split("=")
                key = SHORT[k]
                d = DEFS[key]
                if "labels" in d:
                    v = CHOICE[v]
                    assert v in d["labels"], (name, key, v)
                    v = v == "On" if d["labels"] == ["Off", "On"] else v
                else:
                    v = float(v)
                    assert d["low"] <= v <= d["high"], (name, key, v)
                    v = int(v) if v == int(v) else v
                p[key] = v
            assert name not in names, name
            names.add(name)
            full = tuple(p.get(k, d["default"]) for k, d in DEFS.items())
            assert full not in seen, f"{name} = {seen.get(full)}"
            seen[full] = name
            said = ", ".join(f"{DEFS[k]['name']} {v if v is not True else 'on'}" for k, v in p.items() if v != DEFS[k]["default"])
            out.append(dict(schema="zygote-voice-preset", schemaVersion=1, name=name, category=category, description=text, intendedSource=source + ".", expectedBehavior="Sets " + (said or "the defaults") + ".",
                            limitations=limits, author="ZygoteCode", version="1.0.0", parameters=p))
    return out


if __name__ == "__main__":
    P = build()
    (ROOT / "factory.json").write_text(json.dumps(dict(schema="zygote-voice-bundle", schemaVersion=1, presets=P), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(len(P), "presets in", len(TABLE), "categories")

# Motore dal vivo, seconda ricerca: portare in tempo reale la qualità dei file

28 dicembre 2026. Solo lettura di pagine e articoli: nessuna prova su questo computer. Continua [live_engine.md](live_engine.md), che resta valido salvo le correzioni elencate prima di «Che cosa farei».

**Come leggere le cifre.** Ogni cifra ha il link di dove è stata letta e un segno:

- **M** = misurato: la fonte descrive la prova. Quasi sempre la prova la fanno gli autori del sistema.
- **T** = misurato da altri, non da chi ha fatto il sistema.
- **D** = dichiarato dagli autori o dal produttore, senza dire come.
- **[c]** = conto mio; **[s]** = stima mia. Non vengono da nessuna fonte.

Le prove di articoli diversi usano frasi e giudici diversi: si confrontano solo i numeri della stessa riga. *Parole sbagliate* = WER; *chiamata* = una passata della rete grande; *anticipo* = quanto futuro si aspetta; *pezzo* = quanto suono si calcola per volta; *offline* = con tutta la frase davanti.

## In breve

1. **La strada esiste ed è fresca di un mese.** CaDiS (28 novembre 2026) prende una rete di conversione come la nostra, che guarda avanti e indietro, e la rende capace di lavorare a pezzi: parole sbagliate 3,11 % offline e 3,09 % dal vivo, naturalezza 3,92 e 3,79 ([fonte](https://arxiv.org/html/2611.38447v1), M). Costo: 81.000 passi, su 32 schede A100 e poi 64. Noi abbiamo circa cento volte meno calcolo [c]: è il dubbio principale.
2. **I passi si riducono a 2-4 senza perdere quasi niente, e la guida sparisce nello stesso colpo.** Succede anche nella sintesi di canto a 44,1 kHz: da 40 chiamate a 2 ([fonte](https://arxiv.org/html/2612.01613), M).
3. **Con la memoria di quello che è già stato calcolato**, la nostra rete intera costa circa 13,5 miliardi di moltiplicazioni per secondo di voce e per chiamata [c]. Con due chiamate può stare anche in un processore da sei core [s]: una rete da 123 M con quattro chiamate impiega 1,22 s per ogni secondo di voce su **un solo thread** ([fonte](https://arxiv.org/html/2506.13053v2), M). Il vero peso diventa BigVGAN.
4. **Nessun vocoder leggero pubblico accetta il nostro spettrogramma.** Va adattato.
5. **Per l'italiano, non aspettare niente costa circa un quarto di errori in più** (5,23 % contro 4,25 %, [fonte](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b), M).
6. **Sul canto convertito dal vivo non ho trovato nessuna prova pubblicata**, né per le parole né per l'ascolto.

**Consiglio**: una rete sola, la nostra, che impara a lavorare a pezzi di lunghezza qualsiasi, in due passi e senza guida; tre regolazioni (circa 95, 270 e 680 ms); la gemella del restauro fatta nello stesso modo. Circa 15 ore di scheda per le due regolazioni più lente, circa 21 con il vocoder leggero, che serve per la più veloce e per il processore. Prima, una prova di un'ora che può bocciare tutto.

## A. Meno passi, e senza guida

| Metodo | Costo riportato | Da → a | Che cosa cambia rispetto al maestro | Toglie la guida |
|---|---|---|---|---|
| **Nessun training**: guida spenta sul rumore puro ([novembre 2026](https://arxiv.org/html/2611.11179)) | zero | 20 → 3 chiamate, CosyVoice 2 | somiglianza 74,7 → 74,9 (con la ricetta ufficiale a due passi 68,9); parole 2,9 → 2,9 %. Nessun ascolto. M | a metà |
| **Flow distillation**, [ZipVoice](https://arxiv.org/html/2506.13053v2), 123 M | 12.000 passi da 2.000 s di voce (dati piccoli) o 62.000 da 4.000 s; ore non dette | 8 passi con guida → 4 chiamate | parole 1,69 → 1,68 %, somiglianza 0,610 → 0,606, UTMOS 4,16 → 4,22. Con 2 chiamate 2,33 % e 3,73; con 1 crolla. M | sì |
| Consistency e ReFlow, stessa prova | come sopra | → 4 chiamate | UTMOS 3,30 e 3,92: peggio. M | sì |
| [IntMeanFlow](https://arxiv.org/html/2510.07979v1) | un passo costa da 1,1 a 5,2 s contro 0,9; quanti passi non è detto | CosyVoice 2: 32 → 1 | parole 2,17 → 2,18 %, somiglianza 0,66 → 0,63, UTMOS 4,36 → 4,28. M | sì |
| [SplitMeanFlow](https://arxiv.org/html/2507.16884) | non detto | 10 con guida → 2 | somiglianza 0,787 → 0,789, parole 5,5 → 5,6 %, confronto all'ascolto −0,01 (DMD: −0,04). M | sì |
| [Mappe di flusso locali](https://arxiv.org/html/2609.36324) | non detto; memoria 6 volte minore che con le derivate complete | 32 → 4 | parole 1,76 → 1,59 %, somiglianza 0,667 → 0,637. M | sì |
| pMF, [StyleStream 2.0](https://arxiv.org/html/2610.28940), da zero | 1 milione di passi, 8 H100 | 1, 2 o 4 chiamate | parole 7,06, 7,05, 7,02 %: da due in poi non cambia più niente. M | sì |
| **DMD2**: [DMOSpeech](https://arxiv.org/html/2410.11097v2), [il seguito](https://arxiv.org/html/2507.14988v1) | 40.000 passi su 24 A100; 200.000 su 8 H100 | 128 → 4; 32 → 4 | voti pari o meglio, ma **l'intonazione si muove meno**: 0,70 → 0,58 e 0,67 → 0,46. M | non detto |
| DMD con proiezione e avversari, **sintesi di canto a 44,1 kHz**, [Mureka-Synth](https://arxiv.org/html/2612.01613) (dicembre 2026) | non detto | 40 → 2 chiamate | SingMOS 4,24 → 4,32, errore d'altezza 29 → 24 cent; parole inglesi 8,3 → 11,0 %. L'allievo non è stato fatto ascoltare. M | sì |
| Consistency nel canto: [CoMoSVC](https://arxiv.org/html/2401.01792v1), [LCM-SVC](https://arxiv.org/html/2408.12354v1) | 1 milione di passi su una RTX 4090; 400.000 passi | → 1 | voto 4,43 → 4,42 e 4,47 → 4,27; 3,98 → 3,83 (con 4 chiamate 3,88). M | nel secondo sì |
| **Avversario che ascolta con un vocoder fermo**, [VPFD](https://arxiv.org/html/2508.17874v2), conversione | **4,9 ore su una A100, 5,8 GB** | → 1 | come l'avversario sull'onda, che chiedeva 47 ore e 66 GB: naturalezza 3,63 contro 3,61. M | - |

Tutti partono da una rete già fatta, tranne pMF. Shortcut, sCM e moment matching sono già nelle [note di dicembre](notes/one_step_generation.md): costano di più o vogliono derivate. Anche [Chatterbox Turbo](https://huggingface.co/ResembleAI/chatterbox-turbo) (MIT) ha portato il suo decodificatore da 10 passi a uno (D). Fuori dall'audio, con una scheda sola e pochi pesi aggiunti: [immagini](https://arxiv.org/html/2510.17858v1), da 32 passi a 3 in meno di 24 ore di A100; [un altro lavoro](https://arxiv.org/html/2606.11155), circa 25 ore e 20 GB (M).

**Su una scheda da 6 GB, in ordine:**

1. **Flow distillation, IntMeanFlow o SplitMeanFlow.** Il maestro fa due o più passi con la guida, l'allievo impara il salto intero. Niente derivate, niente seconda rete da allenare, funziona in numeri a 16 bit, toglie la guida. È la scelta.
2. **Rifinitura con l'avversario sul vocoder fermo**: l'unico costo pubblicato che entra nella nostra memoria.
3. **MeanFlow con le derivate: no.** Su F5-TTS costringeva a lotti da una frase ([fonte](https://arxiv.org/html/2510.07979v1), M).
4. **DMD2 intero: no.** Servono tre reti insieme, due delle quali imparano: quasi 5 GB solo di pesi e memoria dell'ottimizzatore [c]. E in due lavori su due toglie movimento all'intonazione: per noi è emozione persa.

## B. Lavorare a pezzi

### Come si nasconde il futuro, come si dà il passato

- **Finestra che scorre, rete com'è.** A ogni pezzo si ricalcola tutto. Lo fanno [Seed-VC](https://github.com/Plachtaa/seed-vc) e [X-VC](https://arxiv.org/html/2604.12456). Nessun training apposta, molto calcolo.
- **Passato pulito.** La rete vede i pezzi già usciti ([MeanVC](https://arxiv.org/html/2510.08392), [CaDiS](https://arxiv.org/html/2611.38447v1), StyleStream 2.0). Deve però allenarsi sui propri errori: senza, in [StyleStream 2.0](https://arxiv.org/html/2610.28940) le parole sbagliate vanno da 12,0 a 19,5 % (M).
- **Passato allo stesso punto della strada.** Si mette solo una maschera, e si tiene una memoria per ogni passo ([MeanVC 2](https://arxiv.org/html/2606.09050v1), [decodificatore X-Pred](https://arxiv.org/html/2609.12728), [BinauralFlow](https://arxiv.org/html/2505.22865)). Così il risultato è lo stesso che la rete darebbe con tutta la frase davanti ([MelFlow](https://arxiv.org/html/2509.15085), D). In MeanVC 2 l'allenamento chiede il 60 % di memoria in meno del passato pulito (M). **È la più adatta a noi**: le lezioni restano quelle di oggi.
- **L'esempio** si calcola una volta e resta in memoria. In CaDiS: 10 s di esempio e **solo 1 s di passato**. Con un passato più lungo la voce si allontana. Se poi la numerazione dei fotogrammi continua a crescere invece di ripartire, in due minuti la somiglianza crolla da 0,62 a 0,13; ripartendo resta a 0,70 (M).

### Quanto costa accorciare

| Sistema | Pezzo + anticipo, ms | Parole sbagliate | Altro |
|---|---|---|---|
| CaDiS, parlato inglese, 48 kHz | 100 / 200 / 400 + 0 | 3,42 / 3,27 / 2,85 % (offline 3,11) | UTMOS 3,72 / 3,85 / 3,93 (offline 4,11); somiglianza ferma. M |
| StyleStream 2.0 | 160 / 300 / 600 + 80 | 14,0 / 12,0 / 10,9 % (offline 7,0) | somiglianza 0,860 / 0,866 / 0,870 (offline 0,879). M |
| X-VC | 120 + 120 | 3,14 % (offline 2,83) | somiglianza 0,62 (offline 0,63). M |
| MeanVC, cinese | 80 / 160 / 200 | 10,0 / 5,0 / 4,4 % dei caratteri | M |
| MeanVC 2, cinese | 40 + 40; poi 40 + 0 | 7,4 %; **20,7 %** | naturalezza 3,81; 3,54. M |
| [Conan](https://arxiv.org/html/2507.14534v4) | 80 + due pezzi; 20 + 0 | 6,0 %; 10,7 % | 140 e 37 ms in tutto, su A100. M |
| [StreamFlow](https://arxiv.org/html/2506.23986) | blocchi da 240, uno o due nel futuro | - | naturalezza 4,01 e 4,15 (offline 4,21). M |

Tre conclusioni: con 240-400 ms CaDiS e X-VC restano vicini all'offline, StyleStream 2.0 no: probabilmente **conta come ci si allena** [s]; la persona si conserva a ogni lunghezza, **le parole no**; con pezzi corti un piccolo anticipo vale più di tutto il resto.

### Quanto costa trasformare una rete già fatta

| Lavoro | Passi | Prima → dopo |
|---|---|---|
| CaDiS | 50.000 (solo i pezzi, lotti da 256, 32 A100) + 30.000 (quattro chiamate) + 1.000 (rifinitura) | parole 3,11 → 3,20 → 3,23 → 3,09 %; UTMOS 4,11 → 3,88 → 3,76 → 3,90. M |
| [FoleyStream](https://arxiv.org/html/2612.12604) (dicembre 2026) | 50.000 + 20.000 + 20.000 | nessun confronto con l'offline |
| StyleStream 2.0 | 400.000 su 32 H100 | vedi sopra. M |
| [Un codec a transformer](https://arxiv.org/pdf/2411.19842) | 200.000 | PESQ 3,09 → 3,09, SI-SDR 4,7 → 4,0 dB. M |
| [Whisper small](https://arxiv.org/html/2508.12301) | 10 giri di 960 ore | parole 3,4 → 5,9 % (pezzi da 40 ms), 4,9 % (200 ms). M |
| Il nostro orecchio curato ([risultati](../validation/results.md), punto 45) | 3.597, in 35 minuti | distanza −43 %. M, nostra |

**Nessuno dei lavori letti racconta una trasformazione su una sola scheda da gioco.** Un lavoro sul video dà una curva: a 10.000 passi 59, a 20.000 73, a 40.000 76 ([fonte](https://arxiv.org/html/2611.38678), M). Quasi tutto il guadagno arriva nella prima metà.

### Chi lo fa già, con ritardi misurati

| Sistema | Ritardo | Note |
|---|---|---|
| Seed-VC, rete piccola da 25 M | [430 ms](https://github.com/Plachtaa/seed-vc) su RTX 3060 portatile (M); [380 + 121 ms](https://arxiv.org/html/2604.12456) su RTX 3090 (T) | 22 kHz, GPL-3.0, deposito chiuso il 21 novembre 2025. Per la versione 2 e per la rete del canto non è documentato nessun modo dal vivo |
| StyleStream 2.0 | 521 ms, RTX 4060 (M) | 16 kHz |
| X-VC | 240 + 58 ms, RTX 3090 (M) | 16 kHz, [MIT](https://github.com/Jerrister/X-VC); ha imparato anche da 20.000 ore create con Seed-VC |
| CaDiS | 575 ms, A100 (M) | 48 kHz, parlato, codice non indicato |
| MeanVC 2 | 110 ms, un core EPYC (M) | 16 kHz, dati cinesi, [Apache-2.0](https://github.com/ASLP-lab/MeanVC2), con programma per Windows |
| [Un anonimizzatore](https://arxiv.org/html/2601.13948v3), ingresso a 44,1 kHz | 180 ms, RTX 3060 portatile (M) | 43 ms di calcolo ogni 46 |
| [Un sistema del 17 dicembre 2026](https://arxiv.org/html/2612.28111) | 65 ms, un Xeon (M) | 16 kHz, un esempio |
| [Zero-VC](https://arxiv.org/html/2606.20218v1) | 20 ms di algoritmo, più il calcolo (D) | 16 kHz, nessun codice |
| [Causal-Voice-Changer](https://github.com/ishine/Causal-Voice-Changer) | circa 53 ms (D) | 48 kHz, una rete per voce, pesi non commerciali |

**Ascolti fatti da altri.** Nella prova di CaDiS, naturalezza: CaDiS 3,79, MeanVC 2 3,58, X-VC 3,40, Seed-VC dal vivo 3,32 (T per gli ultimi tre). Nella prova di dicembre: voce vera 4,03, [StreamVC 3,67, RT-VC 3,16](https://arxiv.org/html/2612.28111) (T). Sotto i 100 ms la distanza dalla voce vera, per ora, si sente.

## C. Vocoder leggeri a 44,1 kHz

**Con pesi pubblici, il nostro spettrogramma (128 bande, 2048/512, da 0 a 22.050 Hz) lo accetta solo BigVGAN v2.** Lo conferma una [raccolta di oltre 40 modelli pubblici](https://github.com/lars76/minimal-vocoders). Il BigVGAN piccolo (14 M) esiste solo a 22 e 24 kHz, WaveNeXt a 22; di RingFormer non ho trovato pesi né velocità a 44,1.

| Vocoder | Ingresso | Peso, licenza | Velocità |
|---|---|---|---|
| [BigVGAN v2](https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x) | il nostro | 122 M, MIT | 39 volte il tempo reale su RTX 4090 per un [BigVGAN a 44,1 kHz](https://arxiv.org/html/2403.05010) (T); su processore 0,21 volte, a 24 kHz ([fonte](https://arxiv.org/html/2512.23278v2), T) |
| Vocos, 24 kHz | 100 bande | 13,5 M, MIT | **388 volte** sullo stesso processore (T) |
| **[Vocos a 44,1 kHz](https://huggingface.co/patriotyk/vocos-mel-hifigan-compat-44100khz)** | stessa finestra e stesso salto, ma 80 bande fino a 8 kHz | 14 M, MIT | non detta; 800 ore di letture ucraine, un mese su due RTX 3090 (D) |
| [NSF-HiFiGAN per il canto](https://github.com/openvpi/vocoders/releases) | 128 bande da 40 a 16.000 Hz, più l'altezza | CC BY-NC-SA 4.0 | non detta |
| [Wavehax, MS-Wavehax](https://arxiv.org/html/2506.03554v1) | 24 kHz, più l'altezza | 0,62 e 0,33 M | i più veloci a pezzi corti, un solo thread (M) |

- **BigVGAN pesa più di tutto il resto**: 230 miliardi di operazioni per secondo di voce a 16 kHz, Vocos 2,7 ([fonte](https://arxiv.org/html/2509.13667), M).
- **Usarlo a pezzi.** In teoria guarda fino a 17-24 fotogrammi per lato, 0,20-0,28 s [c]. Quanti ne servano davvero non l'ha pubblicato nessuno: si misura in dieci minuti tagliandogli il futuro.
- **Renderlo causale costa.** Una fonte non ci è riuscita: non convergeva ([fonte](https://arxiv.org/html/2509.13667), M). Un'altra sì, con un maestro e due milioni di passi: PESQ da 4,26 a 3,96 per la misura piccola ([fonte](https://arxiv.org/html/2408.11842), M). Vocos perde meno: UTMOS 3,91 → 3,87, errore d'altezza da 25 a 33 cent ([prima fonte](https://arxiv.org/html/2509.13667), M).
- **Con un solo fotogramma di futuro** MS-Wavehax arriva quasi alla versione che vede tutto (M, valori solo in figura).
- **Vocos segue l'altezza peggio di HiFi-GAN**: errore 33 cent contro 21, UTMOS 3,97 contro 4,21 a pari passi ([prova di un progetto aperto](https://github.com/nzxyin/Speech-Articulatory-Coding/issues/28), M). Per le note tenute è un rischio: conviene dargli anche l'altezza.
- **Tempi.** 800.000 passi di Vocos: 46 ore su una L40S, con poco guadagno dopo i primi 400.000 (stessa fonte, M). Lavori più corti: [50.000 passi](https://github.com/ysharma3501/LavaSR) per portare la voce a 48 kHz (D; il deposito dice da pesi di Vocos, l'articolo da zero); [40.000](https://github.com/kadirnar/drifting-tts/pull/22) per passare Vocos a un altro spettrogramma, con un voto sotto quello di un BigVGAN piccolo, 2,63 contro 2,91 (M). Un po' di rumore sullo spettrogramma durante le lezioni aiuta con quelli generati ([fonte](https://arxiv.org/html/2512.23278v2), M).

## D. L'orecchio che non aspetta

| Che cosa | Anticipo o pezzo → errori |
|---|---|
| **Italiano**, [Nemotron 3.5](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b), 600 M, licenza OpenMDW-1.1 | pezzi da 80 / 160 / 320 / 560 / 1.120 ms: **5,23 / 4,85 / 4,83 / 4,41 / 4,25 %** (M) |
| **Italiano**, [Voxtral Realtime](https://arxiv.org/html/2602.11298v2), ascoltatore da 970 M, Apache-2.0 | ritardo 240 / 480 / 960 ms: 4,41 / 3,27 / 2,46 %; Whisper offline 2,71 % (M) |
| Inglese, [Whisper small](https://arxiv.org/html/2508.12301) senza futuro | pezzi da 40 / 100 / 200 ms: 5,9 / 5,5 / 4,9 %; offline 3,4 % (M) |
| ContentVec reso causale, [CaDiS](https://arxiv.org/html/2611.38447v1) | errori sui fonemi 5,4 → 7,5 % (M) |
| Ascoltatore di [Conan](https://arxiv.org/html/2507.14534v4) | con due pezzi di futuro 6,0 %, senza 8,6 %; HuBERT usato a pezzi senza insegnarglielo 26,9 % (M) |
| [Zero-VC](https://arxiv.org/html/2606.20218v1) | se le lezioni cancellano bene chi parla, oltre 0-20 ms di futuro il guadagno è sotto il 3 %; altrimenti ne servono 40-60 (M) |

- **Nessun ascoltatore pubblico fa al caso nostro.** I due con l'italiano sono enormi e non dichiarano un costo sul processore; e la nostra rete capisce solo i numeri di Whisper small.
- **La strada è insegnare a Whisper small a non aspettare**, con lo stesso metodo che ha già curato l'orecchio del restauro in 35 minuti. Resta da 88 milioni di pesi. A pezzi, con la memoria, calcola solo i cinquantesimi di secondo nuovi: circa 5-7 miliardi di moltiplicazioni al secondo [c], poco anche per un processore.
- **Canto: nessuna prova pubblicata** di un ascoltatore senza futuro sulle parole cantate. Si misura in casa.
- **Altezza.** [AstraF0](https://github.com/KdaiP/AstraF0): 1,08 milioni di pesi, 246 volte il tempo reale su un thread, licenza MIT per codice e pesi. Sul canto dichiara 98,4 contro 94,9 di RMVPE (D). RVC lo ha adottato al posto di RMVPE [il 27 dicembre 2026](https://raw.githubusercontent.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/main/docs/en/Changelog_EN.md). Da provare sul nostro esame. Quanto futuro guardi non è scritto.

## E. Restauro generativo dal vivo

| Sistema | Ritardo, macchina | Qualità dal vivo contro offline |
|---|---|---|
| [Stream.FM](https://arxiv.org/html/2512.19442), 16 kHz, 28-53 M, codice [AGPL-3.0](https://github.com/sp-uhh/streamfm), licenza dei pesi non detta | 48 ms, RTX 4080 portatile; su un Ryzen 7 9800X3D regge una sola chiamata (M) | parole sbagliate, ingresso → dal vivo / offline: banda mancante 19,4 → 12,3 / 11,8 %; codec 13,6 → 16,3 / 16,1; rumore 32,8 → 21,8 / 18,4; **stanza 20,1 → 16,8 / 11,4** (M) |
| [La sua versione a 48 kHz](https://cmsworkshops.com/ICASSP2026/view_demosession.php?mid=55) | 48 ms, RTX 5090 portatile (D) | non detta |
| [Rete da 7,8 M a flusso medio](https://arxiv.org/html/2605.16251), maggio 2026 | 20 ms, 1,2 miliardi di operazioni | ascolto su registrazioni vere: com'erano 2,72, dal vivo 2,91, offline 3,20; a volte taglia le sillabe (M) |
| [RE-USE causale](https://arxiv.org/html/2606.25621) (non generativo), fino a 48 kHz | 60 ms più 18 di calcolo su A100 | caratteri giusti 84,6 %, ingresso 81,3 % (M). Pesi [solo per ricerca](https://huggingface.co/nvidia/Real-time_RE-USE): non usabili |
| [Diffusion Buffer](https://arxiv.org/html/2510.18744v1) | 32-176 ms, al limite su RTX 2080 Ti | pari o sotto una rete semplice sul materiale conosciuto, meglio su quello nuovo (M) |
| [NVIDIA Studio Voice](https://docs.nvidia.com/maxine/afx/latest/AboutTheEffects/AboutStudioVoiceEffect.html) | dal vivo fino a 110 ms, versione buona fino a 6 s (D); [almeno una RTX 3060](https://www.nvidia.com/en-us/geforce/broadcasting/broadcast-app/faq.md) | non detta |

**Che cosa rinunciano a fare**: su banda mancante e codec dal vivo si perde pochissimo (ma sul codec le parole peggiorano anche offline); sul rimbombo molto. È una buona notizia: rumore e stanze sono già assegnati a ZYGOTE REPAIR. Nessuno di questi rifà la voce da un esempio della stessa persona.

## F. Che cosa accetta chi la usa

| Situazione | Numero |
|---|---|
| Chi suona o canta e si riascolta | da 1,4 a 42 ms secondo strumento e ascolto ([letto qui](https://epub.uni-regensburg.de/59003/3/3678299.3678331.pdf), M). In cuffia un costruttore consiglia [non più di 5](https://www.shure.com/en-GB/insights/shure-whiteboard-digital-wireless-latency-explained) (D) |
| Accorgersi del ritardo fra un gesto e il suo suono | in media 49 ms, meno per chi è musicista ([37 persone](https://epub.uni-regensburg.de/59003/3/3678299.3678331.pdf), M) |
| Riascoltare la **propria** voce in ritardo | disturba il parlare fra 30 e 300 ms, soprattutto intorno a 200 (riferito [qui](https://apsipa.org/proceedings/2025/papers/APSIPA2025_P440.pdf)) |
| Riascoltare la voce **convertita** a 77 ms | nessun danno al parlare: le parole riuscivano meglio. Dieci persone non hanno voluto altro ritardo (stessa fonte, M; 8 partecipanti nel riassunto, 14 nel testo) |
| Conversazione | sotto 150 ms non si nota, oltre 400 non è accettabile ([ITU G.114](https://www.cs.columbia.edu/~andreaf/new/documents/other/T-REC-G.114-200305.pdf)). In laboratorio, fino a 400 ms nessun effetto significativo sul voto ([fonte](https://www.isca-archive.org/interspeech_2010/egger10_interspeech.html), M). La rete ne consuma una parte |

| Programma | Ritardo |
|---|---|
| [Vocoflex](https://www.pluginboutique.com/product/2-Effects/54-Vocal-Processing/17561-Vocoflex), plug-in, anche canto, [10-20 s di esempio](https://www.soundonsound.com/reviews/dreamtonics-vocoflex?amp) | **35 o 105 ms, processore** (D). È il riferimento da battere |
| [Beatrice 2](https://huggingface.co/fierce-cats/beatrice-trainer) | circa 50 ms, misurati con un registratore esterno (M), un thread; una rete per voce |
| [RVC](https://raw.githubusercontent.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/main/docs/en/README.en.md) | 170 ms, 90 con ASIO (D). Ora ha un [VST](https://raw.githubusercontent.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/main/RVCRealtimeVST/README.en.md): il doppio del pezzo, da 20 a 1.000 ms |
| [Krisp](https://krisp.ai/blog/accent-conversion-sdk/), cambio d'accento | circa 220 ms, processore, 16 kHz (D) |

Quindi: chi canta si ascolta **senza** conversione; 270 ms vanno bene per parlare con altri; 680 ms per trasmettere o registrare, dove il DAW compensa.

## Correzioni al riassunto del 26 dicembre

- **SynthVC**: la versione piccola ha 3,46, non 3,51. Il suo ritardo è 57,9 ms nella tabella dell'articolo e 71,9 nel testo.
- **RT-VC**: il 3,87 è degli autori; un ascolto altrui dà 3,16.
- **MeanVC 2**: 110 ms e 3,81 sono confermati, ma in cinese. In inglese, provato da altri e con pezzi più lunghi: 3,58, e somiglianza 2,37 su 5.
- **Zero-VC**: quanti core usi non è scritto.
- **Seed-VC**: i 430 ms sono della rete da 25 M a 22 kHz, non della nostra.

## Dove le prove sono sottili

- **Costi**: la maggior parte dei lavori non dice ore né schede. Nessuno di quelli letti usa una scheda da 6 GB.
- **Ascolti**: la regola della guida spenta sul rumore e l'allievo di Mureka-Synth sono giudicati solo da macchine. Da noi [21 chiamate invece di 60](../validation/results.md) (punto 27) toglievano già 0,23 di UTMOS e mezzo punto su dieci di qualità del suono: tre, senza training, probabilmente non bastano.
- **Fonti non aperte**: l'articolo AES sul riascolto (rifiuta la lettura; cifre prese da chi lo cita); le pagine di Vocoflex del produttore (cifre dal rivenditore); un vocoder su Hugging Face, `Respair/Voc`, che sembra avere 128 bande e salto 512 ma è chiuso. Voicemod non pubblica un ritardo per le voci neurali. Supertone Shift: 47 ms compaiono solo in un risultato di ricerca, la pagina di oggi non li riporta.
- **Riletti nel testo intero, non solo nel riassunto automatico**: CaDiS, StyleStream 2.0, X-VC, MeanVC 2, Conan (in parte), ZipVoice, SplitMeanFlow, guida sul rumore, X-Pred, Mureka-Synth (in parte), VPFD, Whisper a pezzi, il codec, la velocità dei vocoder in Flow2GAN, Stream.FM, G.114, le due ricerche sul ritardo. Le altre cifre vengono da una lettura automatica: ricontrollarle prima di pubblicarle.
- **Copertura**: ho scorso titoli e riassunti di quasi tutti gli articoli di conversione vocale segnalati da un [elenco automatico](https://github.com/tarepan/VoiceConversionLab/issues) dal 9 settembre al 23 dicembre 2026. Dal vivo e pertinenti: StyleStream 2.0, CaDiS e quello del 17 dicembre.

## Che cosa farei

### Una rete sola, tre regolazioni

| | Subito | Dal vivo | Qualità |
|---|---|---|---|
| pezzo | 3 fotogrammi, 35 ms | 12, 139 ms | 28, 325 ms |
| anticipo, orecchio e rete insieme | 1, 12 ms | 4, 46 ms | 14, 163 ms |
| vocoder | leggero, 23 ms | leggero, 23 ms | BigVGAN con 6 fotogrammi di futuro, 70 ms |
| tempo concesso al calcolo | 25 ms | 60 ms | 120 ms |
| **totale [c]**, più i buffer dell'host | **95 ms** | **268 ms** | **677 ms** |
| chiamate per pezzo | 2 | 2 | da 2 a 4 |
| dove gira [s] | scheda; processore da misurare | scheda, o sei core | scheda, o sei core con il vocoder leggero |
| che cosa aspettarsi, dalla letteratura | parole sbagliate fino al doppio | qualche parola in meno, voce uguale | vicino al motore dei file |

1. **Rete grande.** Quella di oggi, 184 M, con i pesi di `natural_v1`. Una maschera: l'esempio vede solo sé stesso; ogni pezzo vede l'esempio (10 s), l'ultimo secondo, sé stesso e l'anticipo. Il passato sta allo stesso punto della strada, con una memoria per passo (circa 50 MB ciascuna [c]); dopo l'esempio la numerazione riparte sempre. Nelle lezioni pezzo e anticipo si sorteggiano, quindi una rete sola serve tutte le regolazioni.
2. **Guida (`Guide`).** Ha quattro normalizzazioni calcolate su tutta la frase: dal vivo non si può. Si prendono i valori dell'esempio e si tengono fermi. Lei guarda 4 fotogrammi avanti, la finestra 2: entrano nell'anticipo o si spostano all'indietro.
3. **Due passi senza guida**: flow distillation, maestro la rete a pezzi del punto 1.
4. **Orecchio**: Whisper small a pezzi, maestro l'originale. **Altezza**: AstraF0 se passa il nostro esame, altrimenti RMVPE sull'ultimo secondo.
5. **Restauro**: la gemella con lo stesso procedimento e il suo orecchio. Dal vivo non può cercare l'esempio nel resto del file: lo dà l'utente, o si raccoglie nei primi dieci secondi e si aggiorna nelle pause.
6. **Vocoder leggero**: dal Vocos a 44,1 kHz, con un ingresso nuovo da 128 bande e l'altezza. Lezioni: 76 ore di voci vere e spettrogrammi usciti dal nostro motore.

### Ore di scheda (RTX 2060) [s]

| Fase | Ore | Perché |
|---|---|---|
| Prova di un'ora | 1 | sotto |
| Orecchio a pezzi | 1 | quello curato: 3.597 passi in 35 minuti |
| Rete a pezzi | 4 | 5.700 passi l'ora misurati, circa 23.000 passi, 41 ore di voce per ogni ora |
| Due passi, senza guida | 3 | circa 1,3 s a passo con il maestro accanto: 8.000 passi. ZipVoice ne ha usati 12.000, con lotti circa ottanta volte più grandi [c] |
| Gemella e suo orecchio | 6 | come sopra, partendo da quello che la prima ha imparato |
| **Dal vivo e Qualità, su scheda video** | **15** | |
| Vocoder leggero | 5-7 | 40-50.000 passi a lotti piccoli: la velocità va misurata prima |
| **Tutto** | **20-22** | appena sopra il tetto |

Senza vocoder leggero, «Dal vivo» usa BigVGAN e chiede una scheda più forte della 2060 [s].

### Alternativa meno cara

**La finestra che scorre, senza insegnare niente di nuovo.** A ogni pezzo da 325 ms si rifà tutto: 5-8 s di esempio, 2,5 s di passato, il pezzo, l'anticipo. Tre chiamate con la regola della guida spenta sul rumore, BigVGAN. Costa circa 1-1,4 mila miliardi di moltiplicazioni al secondo [c]: possibile su una 2060, con poco margine [s]. Dà solo la regolazione da 700 ms, solo su scheda video, in **zero ore** (tre se i passi vanno insegnati). X-VC mostra che regge: parole da 2,83 a 3,14 % (M). È anche il termine di paragone: se la rete a pezzi non la batte, si tiene questa.

### Il primo esperimento, 53 minuti

1. **Otto minuti, senza training.** Il grafo a pezzi con i pesi di oggi, forme fisse, DirectML e processore: per la velocità i pesi non contano. **Si boccia «Dal vivo»** se 12 fotogrammi con due chiamate superano 60 ms sulla 2060. Se avanza tempo: quanto futuro serve davvero a BigVGAN, e come suonano tre chiamate con la guida spenta sul rumore.
2. **Trentacinque minuti di lezioni** con la maschera, pezzi e anticipo a caso, parole prese dall'orecchio di oggi (così si giudica solo la rete).
3. **Dieci minuti di esame**: 16 letture italiane e 12 canzoni, a 325 + 163 e a 139 + 46 ms, contro la stessa rete offline con gli stessi passi.

**Si va avanti** se a 325 + 163 le lettere sbagliate crescono di 2 punti al massimo, NISQA scende meno di 0,2 e la somiglianza meno di 0,02. **Si boccia** se l'errore su persone mai studiate resta oltre il 15 % sopra quello offline e negli ultimi dieci minuti non scende più. Le soglie sono mie. Contiene un training: parte solo su ordine.

### Rischi

1. **Il calcolo.** Solo per la prima fase CaDiS ha fatto passare fino a 53.000 ore di voce; noi in quattro ore circa 500, contando i tre momenti di ogni lezione [c]. A nostro favore: una rete più piccola, lezioni già buone, e il primo pilot, che in 40 minuti ha dimezzato gli errori di italiano ([risultati](../validation/results.md), punto 22).
2. **Il canto.** Nessuna prova pubblicata a pezzi. Note tenute e vocoder leggero sono il punto debole.
3. **Le regole che oggi guardano tutta la frase**: tonalità e altezza dell'umore, scelta dell'esempio, colore medio, accenti, silenzi. Vanno decise prima o rifatte guardando indietro. Una parte della qualità dei file viene da lì.
4. **Le parole nel restauro.** Già offline si perdono perché la gemella sente male; senza futuro sentirà peggio.
5. **DirectML con pezzi di pochi fotogrammi.** Nessuna misura pubblica. RVC ha guadagnato fino a 4,7 volte solo togliendo i costi di avvio, ma con CUDA (D).
6. **95 ms** restano una promessa della sola aritmetica: chi sta sotto i 110 ms, negli ascolti degli altri, perde voti.

### Che cosa non farei

Una rete piccola da zero in queste ore: [SynthVC](https://arxiv.org/html/2510.09245) ha chiesto 700.000 passi su una RTX 4090D ed è rimasta a 3,46-3,68 contro 4,02 del maestro (M). Resta l'idea per dopo, se serviranno i 100 ms sul processore. Non ne farei una per ogni regolazione, né un vocoder da zero.

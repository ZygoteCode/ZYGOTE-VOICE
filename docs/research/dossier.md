# Dossier di ricerca

ZYGOTE VOICE è un plug-in VST3 pubblico (AGPL-3.0) che converte e clona la voce, parlata e cantata, in locale e con reti proprie. Questo dossier dice che cosa esiste già, quanto è provato, che cosa si può riusare e quali problemi restano aperti.

Data della ricerca: 24 dicembre 2026.

Documenti collegati: [registro dei dataset](../datasets/dataset_registry.md), [registro dei pesi pre-addestrati](../datasets/pretrained_registry.md), [consenso e provenienza](../legal/consent_and_provenance.md).

## Come leggere

- **[F]** letto nella fonte collegata. **[A]** affermato da autori o produttori, non misurato da noi. **[D]** deduzione nostra. **n.v.** non verificato. **†** visto solo nel riassunto di un motore di ricerca, pagina non aperta.
- Nelle tabelle il segno nell'intestazione vale per tutta la colonna.
- Le cifre di articoli diversi non si confrontano fra loro: cambiano le frasi di prova, il riconoscitore e il verificatore. Si confrontano solo le righe prese dalla stessa fonte.
- Le parti 1-7 riportano letture, salvo i conteggi dei nostri dati nella parte 5. Le nostre misure vanno nella parte 8.
- Una parte delle pagine è stata letta con un estrattore automatico di testo. Prima di riusare una cifra va riletta nell'originale.

| Sigla | Significato |
|---|---|
| F0 | altezza della voce |
| WER, CER | parole e caratteri sbagliati da un riconoscitore sull'uscita, in percentuale; basso = meglio |
| EER | errore del verificatore del parlante. Quando confronta la voce convertita con quella vera, alto = meglio: 50 % vuol dire che non le distingue |
| SECS, SIM | coseno fra le impronte di due voci; alto = più simili |
| MOS, SMOS | voto medio degli ascoltatori da 1 a 5, per la naturalezza e per la somiglianza |
| RTF | tempo di calcolo diviso durata dell'audio; sotto 1 = più veloce del tempo reale |
| HuBERT, WavLM | reti addestrate su parlato senza trascrizioni; qui estraggono il contenuto |
| trama | breve tratto di audio, l'unità su cui lavora la rete |
| PPG | probabilità dei fonemi, trama per trama, date da un riconoscitore |
| DDSP | sintesi con oscillatori e filtri calcolati, pilotati da una rete |
| VITS | famiglia di reti nata per la sintesi dal testo, usata da RVC e altri |
| diffusione, flow | metodi che generano lo spettrogramma a passi, partendo dal rumore |
| causale | che usa solo l'audio già arrivato, non quello futuro |
| M | milioni di parametri di una rete |

## 1 Stato dell'arte del voice cloning

### 1.1 Tre strade

Clonare una voce vuol dire ricavare dalle registrazioni di una persona un modello che produce altro audio con la sua voce. Convertire vuol dire cambiare la voce di un'esecuzione già registrata, tenendo parole, tempi e intonazione. Ogni conversione ha bisogno di un clone della voce bersaglio. Le strade si distinguono per come lo ottengono.

| Strada | Come funziona | Esempi | Che cosa chiede |
|---|---|---|---|
| Testo-voce con identità | la sintesi dal testo riceve la voce bersaglio | [OpenVoice](https://github.com/myshell-ai/OpenVoice), [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) | un riferimento; l'esecuzione la decide la sintesi, non chi parla [D] |
| Un modello per voce | la rete si riaddestra sulla voce bersaglio | [RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI), [so-vits-svc](https://github.com/svc-develop-team/so-vits-svc), [DDSP-SVC](https://github.com/yxlllc/DDSP-SVC) | registrazioni (RVC consiglia almeno 10 minuti puliti [A]) e un addestramento per ogni voce |
| Zero-shot | una sola rete per tutte le voci; la voce arriva da un riferimento breve | [Seed-VC](https://github.com/Plachtaa/seed-vc), [kNN-VC](https://github.com/bshall/knn-vc), [MeanVC](https://arxiv.org/html/2510.08392) | un riferimento; la somiglianza cala con le voci mai viste (parte 2) |

### 1.2 Che cosa porta l'identità di una voce

- **Altezza media e formanti sono i due assi principali.** Bastano a spiegare i giudizi di somiglianza fra 32 voci, maschili e femminili ([Baumann e Belin 2010](https://doi.org/10.1007/s00426-008-0185-z)). Il risultato torna con parole di tre sillabe ([Chhabra e altri 2012](https://doi.org/10.1016/j.neuropsychologia.2012.08.006), [2014](https://doi.org/10.1080/13546805.2013.865512)). [F, letti i riassunti]
- **La singola persona si distingue soprattutto dal condotto vocale.** Lo dice uno studio su 2.500 vocali di 125 parlanti ([Bachorowski e Owren 1999](https://doi.org/10.1121/1.427115)). [F, letto il riassunto]
- **I due assi contano insieme.** Se in una voce nota si alterano l'altezza o le formanti, l'effetto di adattamento sparisce ([Latinus e Belin 2012](https://doi.org/10.1371/journal.pone.0041384)). [F, letto il riassunto] Un timbro giusto su un'altezza media sbagliata resta quindi una voce sbagliata [D].
- **Anche la sola prosodia dice chi parla.** Una sinusoide che segue altezza e volume basta a riconoscere la persona giusta fra due nel 70,4 % dei casi, contro il 50 % del caso ([Helander e Nurminen 2007](https://www.isca-archive.org/interspeech_2007/helander07_interspeech.pdf); 16 parlanti finlandesi, 14 ascoltatori). [F] Chi conserva la prosodia della sorgente ha quindi un tetto di somiglianza, e va detto all'utente [D].

### 1.3 Quanto audio serve

| Riferimento | Che cosa succede [F] | Fonte |
|---|---|---|
| 1, 2, 3, 5, 10 s | un vettore globale satura fra 3 e 5 s: somiglianza 2,85; 3,17; 3,31; 3,28; 3,18 (±0,07) | [Jia e altri 2018](https://ar5iv.labs.arxiv.org/html/1806.04558), testo-voce |
| 5-10 s | la ricerca delle trame più vicine dà WER 32,29; una mappa lineare a blocchi 8,13 (ma vedi 2.5) | [MKL-VC](https://arxiv.org/html/2506.09709v1) |
| sotto 30 s | kNN-VC perde intelligibilità e somiglianza; i sistemi parametrici vanno meglio | [kNN-VC](https://arxiv.org/abs/2305.18975) |
| 2,7 minuti | una sola matrice vale quanto le trame più vicine: somiglianza 67,5±2,6 contro 67,2±2,7 su 100 | [LinearVC](https://arxiv.org/abs/2506.01510) |
| 5-8 minuti | kNN-VC non migliora più | [kNN-VC](https://arxiv.org/abs/2305.18975) |

Conta anche quante voci ha visto la rete. Con un encoder del parlante addestrato su 18 mila voci invece di 1,2 mila, la somiglianza per voci mai viste sale da 2,23 a 3,03 ([Jia e altri 2018](https://ar5iv.labs.arxiv.org/html/1806.04558)) [F]. È un lavoro sul testo-voce: che valga uguale per la conversione è una nostra ipotesi [D].

### 1.4 Quanto valgono le misure di somiglianza

- Il coseno fra impronte del parlante segue il giudizio umano con correlazione 0,77 e 0,75 (due verificatori) su voci vere. Su voci convertite scende a 0,51 e 0,44 ([VoxSim](https://arxiv.org/html/2407.18505v1)). [F]
- kNN-VC e LinearVC hanno EER diversi (38,9 e 33,6) e la stessa somiglianza all'ascolto (67,2 e 67,5) ([LinearVC](https://arxiv.org/abs/2506.01510)). [F]
- In un test d'ascolto in italiano la somiglianza delle voci convertite è 35,7 e 35,4 su 100, contro 75,9 della voce vera ([studio Amazon 2025](https://arxiv.org/pdf/2505.08278)). [F]

Conseguenza [D]: una misura automatica serve a confrontare versioni dello stesso sistema. Non dimostra che una voce somigli davvero.

### 1.5 In sintesi [D]

La naturalezza in condizioni pulite è vicina alla voce registrata. La somiglianza è il punto debole. Nelle fonti lette non c'è una prova d'ascolto in cui pochi secondi di riferimento bastino a rendere la voce convertita indistinguibile dal bersaglio.

## 2 Stato dell'arte dello zero-shot voice conversion

### 2.1 Sistemi

| Sistema | Idea [F] | Latenza e macchina [A] | Cifre degli autori [A] | Dati di addestramento [F] |
|---|---|---|---|---|
| [Seed-VC](https://arxiv.org/html/2411.09943v1) (2024) | tutto il riferimento come contesto di una rete generativa, più un vettore del parlante | circa 430 ms su RTX 3060 Laptop | WER 11,99; SECS 0,8676 | Emilia, circa 101.000 ore dal web |
| [kNN-VC](https://arxiv.org/html/2305.18975) (2023) | ogni trama della sorgente diventa la media delle 4 trame più vicine del riferimento | non in tempo reale [D] | WER 7,36; EER 37,15; MOS 4,03 | LibriSpeech (solo il vocoder) |
| [LinearVC](https://arxiv.org/abs/2506.01510) (2025) | una matrice per coppia di voci sulle feature di WavLM | n.v. | WER 4,9; EER 33,6; somiglianza 67,5 su 100 | LibriSpeech |
| [FreeVC](https://arxiv.org/html/2210.15418) (2022) | collo di bottiglia su WavLM dentro una rete VITS | non in streaming | voci mai viste: MOS 4,06, SMOS 2,83; voci viste: SMOS 3,80 | VCTK |
| [StreamVC](https://arxiv.org/html/2401.03078v1) (2024) | rete convoluzionale causale; F0 normalizzata ed energia dalla sorgente | 70,8 ms su un core di Pixel 7 | WER 6,22; somiglianza 77,81 % | LibriTTS, 555 ore |
| [RT-VC](https://arxiv.org/html/2506.10289v1) (2025) | tratti articolatori e F0 dalla sorgente, sintesi ad armoniche e rumore | 61,4 ms su CPU Apple M3 | WER 6,69; somiglianza 76,65 % | LibriTTS-R, 555 ore, 2.311 voci |
| [Vevo](https://arxiv.org/html/2502.07243) (2025) | contenuto ridotto a simboli, poi due reti generative da 463 M e 334 M | non in streaming [D] | Vevo-Timbre: WER 2,97; somiglianza 0,420 | 60 mila ore di audiolibri secondo l'articolo, Emilia (101 mila ore) secondo la [scheda](https://huggingface.co/amphion/Vevo) |
| [MeanVC](https://arxiv.org/html/2510.08392) (2025) | riconoscitore in streaming più rete da 14 M a un passo | 211,5 ms su un core EPYC 7542 | CER 5,01; SMOS 3,87±0,06 | circa 10.000 ore di Emilia in mandarino |
| [MeanVC 2](https://arxiv.org/html/2606.09050v1) (2026) | blocchi da 40 ms con un blocco futuro; banco di timbri appreso | 109,9 ms su un core EPYC 7542 | CER 7,44; SMOS 3,89±0,04 | 10.000 ore secondo l'articolo; la [scheda](https://huggingface.co/ASLP-lab/MeanVC2) non li indica |
| [Zero-VC](https://arxiv.org/html/2606.20218v1) (2026) | rete causale; contenuto addestrato contro audio reso anonimo | 20 ms algoritmici; RTF 0,063 su Xeon 8468V | WER 3,96; SMOS 3,88 | LibriTTS, circa 460 ore |
| [TVTSyn](https://arxiv.org/html/2602.09389) (2026) | timbro che cambia nel tempo, preso da una memoria di 48 elementi | 186 ms con blocchi da 100 ms (RTF 0,862 su due EPYC 7543) | NISQA 3,91 | LibriTTS |
| [X-VC](https://arxiv.org/html/2604.12456) (2026) | un passo solo nello spazio di un codec; 539 M parametri | 240 ms più 58 ms di calcolo su RTX 3090 | WER 3,14; SIM 0,62 | circa 10 mila ore reali e 20 mila di coppie prodotte con Seed-VC |
| [kNN-FM-VC](https://arxiv.org/abs/2609.27230) (2026) | una rete da 13,26 M imita la ricerca delle trame più vicine | n.v. | WER 23; somiglianza 0,29-0,30 al bersaglio e 0,55 alla sorgente | LibriSpeech |

Nel test degli autori di Seed-VC il convertitore di OpenVoice ottiene SECS 0,7547 e WER 15,46; CosyVoice 0,8440 e 18,98 ([articolo](https://arxiv.org/html/2411.09943v1)) [A].

### 2.2 Separare il contenuto dalla voce di partenza

È il nodo centrale. Le feature auto-supervisionate contengono ancora la voce di chi parla. Un lavoro ne misura il residuo ([arXiv 2507.17851](https://arxiv.org/html/2507.17851v2)) [F]: 5,2 % in ContentVec (strato 12), 7,46 % nei PPG di Whisper, 9,02 % in WavLM Base+ (strato 12), 13,7 % in HuBERT Base (strato 9), 18,65 % in HuBERT Large (strato 21).

Che cosa comporta si vede nell'ablazione di [Vevo](https://arxiv.org/html/2502.07243): stesso convertitore, cambia solo il contenuto in ingresso [F].

| Contenuto | WER | Somiglianza al bersaglio | Somiglianza alla sorgente | Correlazione F0 |
|---|---|---|---|---|
| HuBERT strato 18, grezzo | 5,32 | 0,250 | 0,505 | 0,824 |
| Probabilità dei fonemi (PPG) | 6,14 | 0,449 | 0,157 | 0,741 |
| Quantizzazione appresa, 4096 simboli | 6,91 | 0,403 | 0,236 | 0,797 |
| Quantizzazione appresa, 1024 simboli | 6,97 | 0,418 | 0,249 | 0,764 |
| Quantizzazione appresa, 32 simboli | 9,73 | 0,426 | 0,161 | 0,706 |
| Quantizzazione appresa, 8 simboli | 21,81 | 0,392 | 0,109 | 0,675 |
| K-means, 1024 simboli | 11,49 | 0,398 | 0,150 | 0,734 |

- Con le feature grezze il risultato somiglia più alla sorgente che al bersaglio. Le probabilità dei fonemi danno il compromesso migliore: meno sorgente, più bersaglio, WER poco più alto.
- Ridurre il numero di simboli toglie la voce di partenza, ma toglie anche le parole.
- Togliere in forma chiusa la parte lineare della voce aiuta. Nello stesso convertitore ([Eta-WavLM](https://arxiv.org/abs/2505.19273)) [F], con la voce LJSpeech, il WER è 3,81 e il MOS 4,00±0,05, contro 4,56 e 3,84±0,05 delle feature grezze. Il parlante però non sparisce: un classificatore lo indovina ancora nel 55,7 % dei casi su 10 voci (82,3 % prima), contro il 10 % del caso.
- Perturbare l'audio in ingresso è il metodo peggiore di quel confronto per parole e naturalezza: WER 6,29, MOS 3,45±0,06 [F]. Una perturbazione leggera delle formanti (0,85-1,15) invece alza la somiglianza da 3,50 a 3,80 per le voci viste e non cambia nulla per le altre (2,80 e 2,83) ([FreeVC](https://ar5iv.labs.arxiv.org/html/2210.15418)) [F].
- Le penalità di informazione mutua non reggono: VQMIVC ha WER fra 50,68 e 59,46 in tre valutazioni indipendenti ([kNN-VC](https://arxiv.org/abs/2305.18975), [StreamVC](https://arxiv.org/html/2401.03078v1), [FreeVC](https://ar5iv.labs.arxiv.org/html/2210.15418)) [F].

### 2.3 Usare il riferimento

- **Tutto il riferimento batte il solo vettore.** In Seed-VC la SECS scende da 0,8676 a 0,7948 se resta solo il vettore ([articolo](https://arxiv.org/html/2411.09943v1)) [A]. In X-VC servono entrambi: SIM 0,72 con tutto, 0,66 senza la condizione per trama, 0,61 senza quella globale ([articolo](https://arxiv.org/html/2604.12456)) [A].
- **Un vettore sommato è troppo povero, una matrice no.** Con la sola traslazione l'EER è 7,7; con una rotazione 27,7; con una matrice libera 31,8 ([LinearVC](https://arxiv.org/abs/2506.01510)) [F].
- **Mediare tutta la memoria rovina il suono.** Con 3-10 trame vicine il MOS automatico è 2,9-3,1, con tutta la memoria 1,7-1,9. Il trasporto ottimo non dà un vantaggio stabile sulle trame più vicine ([DOT-VC](https://arxiv.org/html/2505.04382v4)) [F].
- **Con riferimenti scadenti un banco appreso batte le trame vere**: somiglianza 0,643 contro 0,621, CER 6,55 contro 7,64 su 30 riferimenti ([MeanVC 2](https://arxiv.org/html/2606.09050v1)) [F].
- **L'attenzione sul riferimento non basta** se la domanda contiene ancora la sorgente: è il caso di kNN-FM-VC, il cui risultato somiglia più alla sorgente che al bersaglio ([articolo](https://arxiv.org/abs/2609.27230)) [F].

### 2.4 Latenza, blocchi e ascolto del futuro

| Sistema | Condizione | CER [F] | Somiglianza [F] |
|---|---|---|---|
| [MeanVC](https://arxiv.org/html/2510.08392) | blocchi da 80 ms | 9,97 | 0,619 |
| | blocchi da 160 ms | 5,01 | 0,687 |
| | blocchi da 200 ms | 4,42 | 0,700 |
| [MeanVC 2](https://arxiv.org/html/2606.09050v1) | 40 ms più un blocco futuro | 7,44 | 0,710 |
| | 40 ms senza futuro | 20,65 | 0,573 |

- Senza futuro l'errore quasi triplica. Sotto i 160 ms di blocco, nel primo sistema, raddoppia.
- Il costo su CPU non è solo il convertitore. In MeanVC l'RTF è 0,136 per il convertitore, 0,120 per il riconoscitore e 0,066 per il vocoder ([articolo](https://arxiv.org/html/2510.08392)) [A].
- Zero-VC sostiene di poter scendere a 0-20 ms di futuro grazie all'addestramento contro audio anonimo; senza ne servono 40-60 ([articolo](https://arxiv.org/html/2606.20218v1)) [A].

### 2.5 Dove le fonti si contraddicono

- **MKL-VC.** WER 8,13 nell'[articolo originale](https://arxiv.org/html/2506.09709v1), 72 (intervallo 61-82) nella prova di un [altro gruppo](https://arxiv.org/abs/2609.27230). La configurazione della seconda prova non è dichiarata. Il risultato va rifatto prima di fidarsi [D].
- **MeanVC a 80 ms.** CER 9,97 nel [primo articolo](https://arxiv.org/html/2510.08392) e 11,66 nel [secondo](https://arxiv.org/html/2606.09050v1); a 160 ms 5,01 e 5,11.
- **Perturbazione dell'ingresso.** Utile secondo [Zero-VC](https://arxiv.org/html/2606.20218v1), la peggiore nel confronto controllato di [Eta-WavLM](https://arxiv.org/abs/2505.19273). I sistemi sono diversi e le perturbazioni pure [D].
- **kNN-FM-VC.** Gli autori la presentano come migliore di FreeVC per WER e qualità. Gli intervalli del WER si sovrappongono (23, fra 22 e 24, contro 24, fra 23 e 26) e la voce resta vicina alla sorgente ([articolo](https://arxiv.org/abs/2609.27230)) [F].

### 2.6 Che cosa resta aperto

- Riferimenti sotto 30 s, voci mai viste, conversione fra sessi diversi.
- L'accento resta quello della sorgente se il contenuto è continuo [D]. In [OpenVoice](https://arxiv.org/html/2312.01479) ritmo, accento ed emozione della sorgente restano per scelta [F].
- Il rumore: in RT-VC il WER sale a circa 25 % con rumore bianco a 10 dB ([articolo](https://arxiv.org/html/2506.10289v1)) [A].
- L'italiano. Con un decodificatore che lo ha visto, encoder addestrati solo in inglese danno WER 14,4-14,8 contro 13,3 dell'audio originale; Whisper, multilingue, 15,8-16,0 ([studio Amazon 2025](https://arxiv.org/pdf/2505.08278)) [F]. Il caso di un decodificatore che non ha mai visto l'italiano non è stato misurato.

## 3 Stato dell'arte del singing voice conversion

### 3.1 Le due sfide pubbliche

**SVCC 2023** ([rapporto](https://arxiv.org/html/2306.14422v2)): 24 sistemi più 2 di base, un modello per voce bersaglio [F].

- Il sistema migliore di ogni prova non si distingue dalla voce vera per naturalezza. Nessuno raggiunge il bersaglio per somiglianza: circa 0,4 punti sotto.
- Con un bersaglio che ha solo parlato la prova è molto più difficile.
- Le metriche sulla F0 e la distanza spettrale per lo più non seguono il voto degli ascoltatori. L'errore sui caratteri di un riconoscitore arriva a -0,80 di correlazione con il voto. La distanza fra impronte del parlante è il miglior indicatore della somiglianza, ma non sempre in modo significativo.

**SVCC 2025** ([rapporto](https://arxiv.org/html/2509.15629v2)): conversione dello stile di canto [F]. Il rapporto parla di 33 sistemi valutati e altrove di 26: incoerenza della fonte.

- Naturalezza massima circa 3,7 contro 3,9 della voce vera. Stile riconosciuto circa 70 % contro 90 %. Per l'identità cinque sistemi sono pari alla voce vera.
- Gli stili più deboli:

| Stile | Riconosciuto [F] |
|---|---|
| soffiato | 37,3 % |
| glissando | 42,6 % |
| vibrato | 43,9 % |
| faringeo | 44,8 % |
| voce mista | 48,3 % |
| falsetto | 48,8 % |

### 3.2 Che cosa chiede il canto in più [D]

- **F0 fedele.** La melodia deve passare dalla sorgente, non essere reinventata. Una transizione di altezza si percepisce se dura almeno 20 ms; 1,5 semitoni in 50 ms non si sentono come portamento, in 200 ms sì; gli scivolamenti d'attacco durano di solito meno di 300 ms ([studio sul portamento](https://newt.phys.unsw.edu.au/jw/reprints/portamento.pdf)) [F]. Quindi: passo della F0 di 10 ms o meno e niente lisciatura aggressiva.
- **Acuti e note lunghe.** I sistemi addestrati sul parlato non li hanno visti.
- **Soffio esplicito.** Il soffiato è lo stile convertito peggio (3.1).
- **44,1 o 48 kHz.** Gran parte dei sistemi per il parlato della parte 2 lavora a 16 kHz.

### 3.3 Scelte con prove di ablazione

| Scelta | Effetto misurato [F] | Fonte |
|---|---|---|
| Eccitazione con tutte le armoniche in una rete da 0,62 M | sopra 499 Hz, fuori dall'intervallo di addestramento, MOS 3,86±0,04; HiFi-GAN da 13,8 M 3,34±0,04 con le stesse armoniche e 2,42±0,03 senza | [Wavehax](https://arxiv.org/html/2411.06807) |
| Sorgente e filtro separati nella rete | con F0 raddoppiata MOS 3,05±0,08 contro 2,69±0,08 di HiFi-GAN con un solo seno; una sola cantante | [SiFi-GAN](https://arxiv.org/abs/2210.15533) |
| Sintesi additiva a 50 armoniche, poi costo di continuità | MOS 3,56 senza, 3,92 con la prima, 4,10 con entrambe; somiglianza 1,98, 2,36 e 2,59 | [kNN-SVC](https://arxiv.org/html/2504.05686) |
| Diffusione dopo la sintesi DDSP | senza, SECS da 0,627 a 0,420 | [HQ-SVC](https://arxiv.org/html/2511.08496) |
| Cambio casuale del timbro in ingresso | piccolo: su voce con residui di armonie CER 15,70, senza 16,30 | [YingMusic-SVC](https://arxiv.org/html/2512.04793) |
| Timbro dipendente dalla F0 | piccolo: CER 15,70, senza 16,10 sullo stesso materiale; nessun effetto sulla somiglianza (0,802 con, 0,803 senza) | [YingMusic-SVC](https://arxiv.org/html/2512.04793) |
| Parlato e canto insieme | piccolo: naturalezza 3,71 e somiglianza 3,74; solo parlato 3,65 e 3,71; solo canto 3,70 e 3,61 (10 ascoltatori) | [DurIAN-SC](https://arxiv.org/pdf/2008.03009) |

Lettura [D]: il canto è indispensabile nei dati per gli acuti, le note tenute e il vibrato. Un profilo fatto con solo parlato va dichiarato di qualità inferiore fuori dal registro registrato.

### 3.4 Misurare il canto

I predittori automatici nati sul parlato valgono poco sul canto: per singola frase UTMOS ha correlazione 0,36, DNSMOS 0,33. Un predittore riaddestrato sul canto arriva a circa 0,51 per frase e 0,79 per sistema. SingMOS, fuori dal suo dominio, cade da 0,70 a 0,09 ([SingMOS-Pro](https://arxiv.org/html/2510.01812v1)) [F]. Per vibrato e transizioni non abbiamo trovato una misura pubblica condivisa. L'ascolto resta obbligatorio [D].

### 3.5 Problemi aperti

- Somiglianza al bersaglio sotto il reale, in conflitto con la naturalezza (SVCC 2023).
- Soffio, vibrato e glissando appiattiti (SVCC 2025).
- Ingresso sporco: con residui di armonie la correlazione della F0 passa da 98 a 84-86 ([YingMusic-SVC](https://arxiv.org/html/2512.04793)) [F].
- Conversione fra sessi diversi e canto lirico peggiori ([Everyone-Can-Sing](https://arxiv.org/html/2501.13870v1)) [A].
- Su CPU in tempo reale ci sono due precedenti: RT-VC per il parlato ([61,4 ms](https://arxiv.org/html/2506.10289v1)) [A] e un plug-in per il canto a sorgente e filtro, sotto i 60 ms ([DAFx 2023](https://www.dafx.de/paper-archive/2023/DAFx23_paper_21.pdf)) †.

## 4 Analisi dei modelli disponibili

### 4.1 RVC v1 e v2, Applio

[RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) è il punto di riferimento aperto: un modello per voce, codice MIT, latenza dichiarata 170 ms, 90 ms con ASIO [A]. [Applio](https://github.com/IAHispano/Applio) è un'interfaccia e una derivazione dello stesso sistema, non un modello nuovo [D].

Come lavora la versione 2, letta nel codice di Applio ([rete](https://github.com/IAHispano/Applio/blob/main/rvc/lib/algorithm/synthesizers.py), [catena](https://github.com/IAHispano/Applio/blob/main/rvc/infer/pipeline.py)) [F]:

1. Un encoder di contenuto dà 768 numeri per trama, dallo strato 12; nella versione 1 sono 256. Il file si chiama `hubert_base.pt`, ma ha la stessa impronta del ContentVec di Applio: è ContentVec, non HuBERT ([registro dei pesi](../datasets/pretrained_registry.md), sezione 4).
2. Ogni trama viene mescolata con le 8 più vicine della voce bersaglio, in proporzione al comando "index rate".
3. RMVPE stima la F0. La catena la taglia fra 50 e 1100 Hz e, per una parte della rete, la riduce a 255 gradini.
4. Una rete VITS produce una variabile interna a 192 canali, e un decodificatore di tipo HiFi-GAN la trasforma in audio.

La base è addestrata su quasi 50 ore di VCTK, cioè parlato inglese, niente canto [A]. Il decodificatore legge la variabile interna, non uno spettrogramma: da solo non è un vocoder riutilizzabile [D].

Da dove vengono i difetti noti [D]:

| Difetto | Parte | Motivo probabile |
|---|---|---|
| fonemi e accento di altre lingue | base | addestrata solo in inglese; un encoder solo inglese basta se il decodificatore ha visto la lingua (2.6) |
| voce di partenza che trapela | encoder di contenuto | residuo del 5,2 %; "index rate" lo attenua e aggiunge artefatti |
| errori d'ottava, sonoro scambiato per sordo | stima della F0 | poi amplificati dal decodificatore |
| falsetto e acuti | rete centrale e decodificatore | base senza canto, taglio a 1100 Hz, 255 gradini |
| voce roca, sibilanti metalliche | rete centrale e decodificatore | rumore fisso nella rete, nessun ingresso per il soffio |
| dinamica piatta | rete centrale | il volume non è un ingresso; correzione su finestre di 0,5 s |

Un indizio che il difetto stia nella parte centrale viene da [HSVC](https://github.com/IAHispano/HSVC), degli stessi autori di Applio: tiene gli encoder di RVC e cambia rete centrale e sintesi. Contro RVC riaddestrato sulla stessa voce, la F1 dell'altezza passa da 0,779 a 0,838 in inglese e da 0,908 a 0,943 nel canto; il WER spagnolo da 21,22 a 17,85. RVC resta migliore nella somiglianza [A].

Licenze: il codice di RVC è MIT, ma il file di licenza dei [pesi](https://huggingface.co/lj1995/VoiceConversionWebUI) aggiunge una clausola in cinese che limita il pacchetto alla ricerca [F]. Applio dichiara MIT codice e pesi e aggiunge condizioni d'uso [A]; fra i pesi ridistribuisce però FCPE, che gli autori danno in CC BY-NC-SA 4.0 (4.5).

### 4.2 Conversione del parlato: licenze e riuso

"Riuso" vale per un plug-in pubblico AGPL-3.0 ed è una nostra deduzione [D].

| Sistema | Codice [F] | Pesi [F] | Dati | Riuso |
|---|---|---|---|---|
| [Seed-VC](https://github.com/Plachtaa/seed-vc) | GPL-3.0, archiviato il 21/11/2025 | GPL-3.0 ([scheda](https://huggingface.co/Plachta/Seed-VC)) | Emilia, non commerciale | codice compatibile; pesi a rischio per i dati; serve una GPU |
| [OpenVoice](https://github.com/myshell-ai/OpenVoice) v1 e v2 | MIT | MIT [A] | non pubblici, circa 20 mila persone | permesso dalla licenza; provenienza ignota |
| [LLVC](https://github.com/KoeAI/LLVC) | licenza non trovata | licenza non trovata | LibriSpeech e una voce | no finché non chiarito |
| [MeanVC](https://arxiv.org/html/2510.08392) e [MeanVC 2](https://huggingface.co/ASLP-lab/MeanVC2) | Apache-2.0 | Apache-2.0 | Emilia per la prima, non indicati nella scheda della seconda | pesi a rischio per i dati |
| [kNN-VC](https://github.com/bshall/knn-vc) | [MIT](https://raw.githubusercontent.com/bshall/knn-vc/master/LICENSE) | vocoder n.v.; usa WavLM, licenza in conflitto (4.7) | LibriSpeech | codice sì, pesi non chiari |
| [MKL-VC](https://github.com/alobashev/mkl-vc) | n.v. | n.v. | LibriSpeech per le prove | solo l'idea |
| [FreeVC](https://github.com/OlaWod/FreeVC) | MIT | n.v. | VCTK | codice sì, pesi non chiari |
| [Vevo](https://huggingface.co/amphion/Vevo) | n.v. | CC BY-NC 4.0 | Emilia o audiolibri | no |
| [CosyVoice-300M](https://huggingface.co/FunAudioLLM/CosyVoice-300M) | Apache-2.0 | Apache-2.0, con un avviso che parla di soli scopi accademici | non descritti | non chiaro; troppo grande |
| [X-VC](https://github.com/Jerrister/X-VC) | n.v. | n.v. | Emilia, LibriTTS, coppie da Seed-VC | no finché non chiarito |
| StreamVC, RT-VC, Zero-VC, TVTSyn | nessun codice ufficiale trovato o indicato | RT-VC dichiara di non rilasciarli; gli altri n.v. | LibriTTS o LibriTTS-R | solo le idee |

LLVC ([articolo](https://arxiv.org/html/2311.00873v1)) è il precedente più chiaro di conversione su CPU a bassa latenza: 19,7 ms, 2,769 volte più veloce del tempo reale su un i9-10850K [A]. È una rete per una sola voce, a 16 kHz, ottenuta imitando un modello RVC v2: circa 3 giorni su una RTX 3090 [F].

### 4.3 Conversione del canto: licenze e riuso

| Sistema | Come lavora [F] | Codice e pesi [F] | Note |
|---|---|---|---|
| [Seed-VC canto](https://github.com/Plachtaa/seed-vc) | 44,1 kHz, 200 M; Whisper, F0, rete generativa, BigVGAN | GPL-3.0 | CER 19,70 contro 28,46 di RVC v2 riaddestrato per voce; SECS 0,7405 contro 0,7264; correlazione F0 0,9375 contro 0,9404 ([EVAL](https://github.com/Plachtaa/seed-vc/blob/main/EVAL.md)) [A] |
| [so-vits-svc 4.1](https://github.com/svc-develop-team/so-vits-svc) | ContentVec, VITS, NSF-HiFiGAN, diffusione facoltativa | AGPL-3.0; nessun peso ufficiale | archiviato l'11/11/2023; una voce per modello |
| [DDSP-SVC](https://github.com/yxlllc/DDSP-SVC) | ContentVec, RMVPE, DDSP più flow, vocoder OpenVPI | codice MIT; il vocoder è non commerciale (4.6) | per gli autori il solo DDSP non è ideale senza il vocoder a valle [A] |
| [DiffSVC](https://arxiv.org/abs/2105.13871) | probabilità dei fonemi, F0 e volume, poi diffusione | n.v. | una voce per modello; articolo non riletto |
| [kNN-SVC](https://arxiv.org/html/2504.05686) | trame più vicine, sintesi additiva, continuità | n.v. | MOS 4,10±0,13; so-vits-svc 3,66±0,15 e DDSP-SVC 3,31±0,15 in un confronto parziale [A] |
| [HQ-SVC](https://github.com/ShawnPi233/HQ-SVC) | FACodec, DDSP, diffusione, NSF-HiFiGAN; 44,1 kHz | nessuna licenza nel README | meno di 80 ore di canto, circa 11 ore su RTX 3090 [A] |
| [YingMusic-SVC](https://github.com/GiantAILab/YingMusic-SVC) | Seed-VC riaddestrato e robusto alle armonie | codice MIT; pesi non dichiarati; la base è GPL-3.0 | 2000 ore di parlato e circa 230 di canto aperto, più materiale interno [A] |
| [R2-SVC](https://arxiv.org/html/2510.20677) | Seed-VC con dati sporchi e bersaglio pulito | nessun codice citato | tabelle con incoerenze interne |
| [NeuCoSVC](https://github.com/thuhcsi/NeuCoSVC) | trame più vicine e generatore armonico, 24 kHz | nessuna licenza | OpenSinger |
| [SaMoye](https://github.com/CarlWangChina/SaMoye-SVC) | Whisper e HuBERT, circa 4000 voci | nessuna licenza | non riusabile |
| [FreeSVC](https://arxiv.org/html/2501.05586v1) | VITS con encoder reso indipendente dal parlante | [CC BY-NC-SA 4.0](https://huggingface.co/alefiury/free-svc) | non riusabile |
| [Everyone-Can-Sing](https://arxiv.org/html/2501.13870v1) | diffusione e BigVGAN, 22,05 kHz | codice non trovato | 6262 ore di canto; il misto 1:1 con il parlato aiuta [A] |
| [HSVC](https://github.com/IAHispano/HSVC) | encoder di RVC, rete centrale da 21,80 M, sintesi armoniche e rumore a 48 kHz | codice MIT; per gli autori la licenza dei pesi non dimostra i diritti su tutto l'audio | 729,8 ore, 597 voci, 15 lingue; nessun dato su CPU [A] |

HSVC è il lavoro aperto più vicino a questo progetto [D]. La classifica che lo mette primo ([vc-benchmark](https://github.com/IAHispano/vc-benchmark)) è fatta dai suoi stessi autori: non la usiamo come prova.

### 4.4 Famiglia CycleGAN-VC e filtraggio diretto

- **CycleGAN-VC, VC2, [VC3](https://ar5iv.labs.arxiv.org/html/2010.11672), [MaskCycleGAN-VC](https://ar5iv.labs.arxiv.org/html/2102.12841).** Un modello per ogni coppia di voci, senza frasi parallele, a 22,05 kHz. Circa 16 M parametri (VC2 e Mask) e 27 M (VC3); 81 frasi, circa 5 minuti, per voce [F]. Codice e pesi ufficiali non trovati. Per un plug-in che accetta voci qualsiasi non sono adatti [D].
- **[sprocket](https://github.com/k2kobayashi/sprocket)** (MIT, archiviato il 07/10/2026) filtra direttamente la forma d'onda, senza vocoder. Chiede frasi parallele [F]. Nella sfida [VCC 2018](https://arxiv.org/abs/1804.04262) solo un sistema lo batte in modo significativo per naturalezza, ma fra sessi diversi cala molto [F].
- **Limite del filtraggio diretto.** Da voce maschile a femminile gli ascoltatori preferiscono il filtro nel 16,9 % dei casi, contro l'83,1 % del vocoder; da femminile a femminile nel 76,3 % ([arXiv 1907.11898](https://ar5iv.labs.arxiv.org/html/1907.11898)) [F]. Funziona quando la F0 cambia poco [D].

### 4.5 Stimatori di F0

| Stimatore | Parametri [F] | Campo e passo [F] | F1 a 50 cent, velocità su un core [F] | Licenza di codice e pesi [F] | Riuso [D] |
|---|---|---|---|---|---|
| [SwiftF0](https://github.com/lars76/swift-f0) | 95.842 nell'articolo, 14.386 nel README | 46,9-2093,75 Hz; 16 ms | 0,781; 180x | MIT e MIT; l'autore avverte che parte dei dati non consente uso commerciale | sì, con riserva |
| [RMVPE](https://github.com/Dream-High/RMVPE) | 90,4 M | 32,7-1975,5 Hz; 10 ms | 0,768; 13,6x | codice Apache-2.0; pesi in uso [rifatti da terzi](https://github.com/yxlllc/RMVPE/releases), senza licenza | solo uso interno |
| [FCPE](https://github.com/CNChTu/FCPE) | 10,64 M | 80-880 Hz predefinito; 10 ms | 0,728; 27,8x | codice MIT; pesi [CC BY-NC-SA 4.0](https://huggingface.co/ChiTu/FCPE) | no |
| CREPE | 22,2 M | n.v. | 0,689; 0,4x | MIT, non riverificata | superato |
| [PESTO](https://github.com/SonyCSLParis/pesto) | 0,13 M | n.v.; 5-20 ms | 0,680; 20x | LGPL-3.0; pesi senza licenza separata | sì, di riserva |
| Harvest, DIO, pYIN | algoritmi, nessun peso | n.v. | 0,600, 0,560, 0,506; 18x, 212x, 9,6x | n.v. | da verificare |

- F1 a 50 cent, da 0 a 1: quanto spesso l'altezza è giusta entro mezzo semitono. 180x vuol dire 180 volte più veloce del tempo reale. Le due cifre vengono da [pitch-benchmark](https://github.com/lars76/pitch-benchmark): 8 degradazioni, 10 raccolte. È dell'autore di SwiftF0, quindi l'indipendenza è parziale [D].
- Per il tempo reale stretto non c'è un peso pronto convincente [D]. SwiftF0 dichiara 176 ms di anticipo [F]. RMVPE lavora su segmenti di 2,56 s in entrambe le direzioni del tempo [D]. PESTO lavora in flusso continuo [F], ma in quel confronto è l'ultimo delle reti.
- Non abbiamo trovato studi del 2025 su falsetto e vocal fry nel canto. Errori di dimezzamento sono documentati su voci patologiche o cricchiolanti ([arXiv 2501.04789](https://arxiv.org/html/2501.04789v1)) [F].

### 4.6 Vocoder

Il vocoder trasforma lo spettrogramma in audio. BigVGAN v2 e i due Pupu-Vocoder leggono lo stesso spettrogramma: 44,1 kHz, FFT 2048, salto 512, 128 bande fino a 22.050 Hz, logaritmo naturale. La formula è stata confrontata nei codici ([BigVGAN](https://github.com/NVIDIA/BigVGAN/blob/main/meldataset.py), [Pupu](https://github.com/sizigi/AliasingFreeNeuralAudioSynthesis/blob/main/utils/mel.py)) [F]. Si può quindi cambiare vocoder senza riaddestrare la rete che lo precede [D].

| Vocoder | Parametri | Licenza dichiarata dei pesi [F] | Dati [F] | Riuso [D] |
|---|---|---|---|---|
| [BigVGAN v2](https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x), 44 kHz, 128 bande, salto 512 | 122 M | MIT | raccolta ampia, non elencata per nome | sì |
| [Pupu-Vocoder](https://huggingface.co/spellbrush/AliasingFreeNeuralAudioSynthesis) small e large | 15,23 M contati (14 M dichiarati) e 122 M | MIT | anche raccolte solo per ricerca o non commerciali | non chiaro |
| [MioVocoder](https://huggingface.co/Aratako/MioVocoder) | 15,23 M | MIT | parte da Pupu small; audiolibri e insiemi giapponesi non elencati | non chiaro |
| [RiFornet](https://huggingface.co/Respair/RiFornet_Vocoder), con F0 in ingresso | n.v. | MIT | oltre 1.100 ore private | non chiaro |
| [NSF e PC-NSF-HiFiGAN](https://github.com/openvpi/vocoders/releases) di OpenVPI, con F0 in ingresso | circa 14 M [D] | CC BY-NC-SA 4.0 | circa 72-93 ore di canto | no |
| [HSVocoder](https://github.com/IAHispano/HSVocoder), 48 kHz | 5,57 M e 16,10 M | codice MIT; pesi non trovati | - | solo la ricetta |
| [HiFi-GAN](https://github.com/jik876/hifi-gan) | 14,0 M (V1) | codice MIT; pesi n.v. | LJSpeech, VCTK | no: 22,05 kHz |

Prova d'ascolto dell'[articolo di Pupu-Vocoder](https://arxiv.org/abs/2512.20211) [A]. I voti vanno da 0 a 100; sono due insiemi di prova. Solo 4 campioni per dominio e 20 ascoltatori esperti: prova di forza media [D].

| Sistema | Parlato | Canto | RTF su CPU (Xeon 8581C) |
|---|---|---|---|
| naturale | 80,6 e 89,7 | 86,1 e 89,3 | |
| Vocos, 14 M | 52,2 e 66,4 | 49,8 e 42,9 | 0,0163 |
| HiFi-GAN, 14 M | 50,9 e 67,4 | 56,3 e 57,7 | 0,405 |
| BigVGAN small, 14 M | 57,7 e 66,5 | 51,3 e 49,2 | 1,028 |
| BigVGAN large, 122 M | 63,4 e 68,2 | 58,3 e 53,1 | 4,234 |
| Pupu small, 14 M | 64,8 e 74,3 | 68,3 e 65,7 | 3,617 |
| Pupu large, 122 M | 67,7 e 76,4 | 70,1 e 70,8 | 18,80 |

- I vocoder migliori all'ascolto stanno sotto il tempo reale su CPU. Per il tempo reale serve una rete propria e leggera [D].
- Una sintesi leggera può bastare. Un sintetizzatore a impulsi e rumore, senza parametri propri, passa da MOS 3,38±0,10 a 4,39±0,07 cambiando solo l'addestramento della rete che lo guida; HiFi-GAN è a 4,44±0,07 ([arXiv 2401.10460](https://arxiv.org/html/2401.10460)) [F]. Vale per una voce femminile da studio; su quella maschile il divario è più largo (4,33±0,08 contro 4,49±0,07).
- Le velocità su CPU di articoli diversi non si confrontano. Per BigVGAN da 14 M un articolo dà 0,40 volte il tempo reale ([Vocos](https://ar5iv.labs.arxiv.org/html/2306.00814)), un altro RTF 1,028 ([Pupu](https://arxiv.org/abs/2512.20211)).

### 4.7 Encoder di contenuto

L'errore ABX dice quanto le feature confondono i fonemi (basso = meglio). Viene dall'articolo di [SPIN](https://ar5iv.labs.arxiv.org/html/2305.11072); il residuo del parlante da [arXiv 2507.17851](https://arxiv.org/html/2507.17851v2).

| Encoder | Licenza dei pesi [F] | Dati [F] | ABX [F] | Residuo del parlante [F] | Riuso [D] |
|---|---|---|---|---|---|
| [HuBERT base](https://huggingface.co/facebook/hubert-base-ls960) | Apache-2.0 | LibriSpeech, inglese | 4,22 (strato 11) | 13,7 % (strato 9) | sì |
| [ContentVec](https://github.com/auspicious3000/contentvec), 500 classi | gli autori non la dichiarano; un [porting di terzi](https://huggingface.co/lengyue233/content-vec-best) scrive MIT | non indicati nel README | 4,64 (strato 12) | 5,2 % (strato 12) | non chiaro |
| HuBERT riaddestrato con [SPIN](https://github.com/vectominist/spin) | propria, se rifatto | LibriSpeech, inglese | 3,00 (strato 12) | un po' sotto ContentVec (solo figura) | sì, se rifatto |
| WavLM base+ | due licenze in conflitto | Libri-Light, GigaSpeech, VoxPopuli | 3,58 per WavLM base (strato 11) | 9,02 % (strato 12) | non chiaro |
| wav2vec2 XLS-R 300M | Apache-2.0 | 436 mila ore, 128 lingue | n.v. | n.v. | sì, pesante per la CPU |
| w2v-BERT 2.0 | MIT | 4,5 milioni di ore | n.v. | n.v. | troppo grande |
| Whisper tiny, base, small | MIT | non dichiarati nel dettaglio | n.v. | 7,46 % (come PPG) | sì; lavora su finestre di 30 s |
| mHuBERT-147 | CC BY-NC-SA 4.0 | 147 lingue | n.v. | n.v. | no |
| HuBERT-soft | non dichiarata (codice MIT) | LibriSpeech | n.v. | n.v. | non chiaro |
| Wav2Vec2 CommonPhone, fonemi | CC0 | 6 lingue; errore sui fonemi italiani 9,1 % | n.v. | n.v. | sì; grande |

- **WavLM.** Le schede dei pesi rimandano a un [file di licenza](https://github.com/microsoft/UniSpeech/blob/main/LICENSE) che è CC BY-SA 3.0; il deposito del codice è MIT. Conflitto non risolto.
- **SPIN** mostra che si può togliere gran parte della voce riaddestrando solo gli ultimi due strati di HuBERT, in 45 minuti su una scheda ([articolo](https://ar5iv.labs.arxiv.org/html/2305.11072)) [A]. Che aggiungere italiano e canto migliori il risultato è una nostra ipotesi [D].
- Non abbiamo trovato misure di ContentVec e SPIN su canto e sussurro.
- Per le righe senza collegamento abbiamo annotato la scheda del modello ma non l'indirizzo: la licenza va riletta prima dell'uso.

### 4.8 Encoder del parlante

Le schede sono state lette, gli indirizzi non sono stati annotati: la licenza va riletta prima dell'uso.

| Encoder | Licenza [F] | Dati [F] | Uso possibile [D] |
|---|---|---|---|
| ECAPA-TDNN (SpeechBrain) | Apache-2.0 | VoxCeleb 1 e 2 | sì, con la riserva su VoxCeleb |
| CAM++, ERes2Net (3D-Speaker) | codice Apache-2.0; pesi non dichiarati nella pagina letta | 200 mila voci in mandarino e altro | solo addestramento o giudizio |
| WeSpeaker | i pesi seguono la licenza dei dati; VoxCeleb: CC BY 4.0 | VoxCeleb, CN-Celeb, VoxBlink2 | sì per i modelli su VoxCeleb, con attribuzione |
| ReDimNet | codice MIT; pesi non separati | VoxCeleb2, VoxBlink2, CN-Celeb | solo giudizio |
| TitaNet-L | CC BY 4.0 | VoxCeleb e raccolte a pagamento | sì con attribuzione, con riserva |
| Resemblyzer | Apache-2.0 | non dichiarati | solo giudizio |
| WavLM base+ SV | come WavLM | VoxCeleb1 | solo giudizio |
| pyannote/embedding | MIT, accesso con registrazione | n.v. | solo giudizio |

VoxCeleb è dichiarato CC BY 4.0, ma raccoglie audio di persone famose da YouTube senza un consenso esplicito [F, indirizzo non annotato]. La licenza non azzera il rischio [D]. Per il prodotto è preferibile un encoder proprio su dati chiari, giudicato da un verificatore di famiglia diversa da quello usato in addestramento [D].

### 4.9 Giudici automatici

Servono a misurare, non entrano nel plug-in. Indirizzi non annotati, salvo dove c'è il collegamento.

| Strumento | Licenza [F] | Limite |
|---|---|---|
| Whisper, per WER e CER | MIT | inventa testo su silenzio e canto |
| UTMOS, UTMOSv2 | codice MIT; pesi n.v. | nati su sintesi del parlato, poco affidabili su italiano e canto |
| NISQA | codice MIT; pesi CC BY-NC-SA 4.0 | non commerciale: dubbio anche come metro di un prodotto |
| DNSMOS | CC BY 4.0 alla radice; pesi non specificati | tarato sulla pulizia del rumore |
| [SingMOS-Pro](https://arxiv.org/html/2510.01812v1) | dati CC BY 4.0; predittore non dichiarato | canto cinese e giapponese |
| VERSA | il README dice MIT, la pagina Apache-2.0 | ogni metrica ha la sua licenza |

## 5 Analisi dei dataset

Il dettaglio, voce per voce, è nel [registro dei dataset](../datasets/dataset_registry.md). Qui il quadro.

### 5.1 Che cosa si usa per i pesi distribuiti

Voci e ore sono contate sui file in uso, non prese dalle pagine.

| Raccolta | Che cosa dà | Voci | Ore | Licenza [F] |
|---|---|---|---|---|
| [VCTK 0.92](https://datashare.ed.ac.uk/handle/10283/3443), sottoinsieme | parlato inglese letto, 48 kHz | 110 | 23,65 | CC BY 4.0 |
| [LibriVox](https://librivox.org/pages/public-domain/), estratti | lettura in 17 lingue, italiano compreso, MP3 | 750 | 51,77 | pubblico dominio negli USA |
| [AISHELL-3](https://www.openslr.org/93/), sottoinsieme | mandarino letto, 44,1 kHz | 107 | 5,63 | Apache-2.0 |
| [TSP](https://mmsp.ece.mcgill.ca/Documents/Data/) | frasi inglesi in camera anecoica, 48 kHz | 23 adulti e 2 bambine | 0,95 | BSD a 2 clausole |
| [VocalSet 1.1](https://zenodo.org/records/1442513) | vocalizzi e tecniche di canto | 20 | 8,79 | CC BY 4.0 |

Tolte le voci di minori note (5.3) restano 1.009 voci, prima dei controlli di qualità. Il numero conta: nel testo-voce la somiglianza per voci mai viste cresce con le voci viste in addestramento (1.3) [D].

### 5.2 Che cosa manca

- **Canto con licenza pulita.** È il vero limite. Di sicuro ci sono solo VocalSet e [vocadito](https://zenodo.org/records/5578807), e vocadito resta come prova. Le raccolte di canto più usate dai sistemi della parte 4, come OpenSinger e M4Singer, sono non commerciali.
- **Sussurro con licenza commerciale.** Non trovato.
- **Italiano a banda piena.** Solo LibriVox, 39 estratti. Le altre raccolte italiane utilizzabili risultano a 16 kHz.
- **Alte frequenze.** LibriTTS (24 kHz) e MLS (16 kHz) danno molte voci ma non insegnano la parte alta dello spettro [D].

### 5.3 Tre cautele

- **Nessuna licenza letta parla in modo esplicito di pesi addestrati.** "Si può usare" vuol dire: la licenza permette uso commerciale e opere derivate, senza clausole contrarie.
- **La licenza di un file non è il consenso a clonare una voce.** La [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en), sezione 2(b)(1), tiene fuori i diritti di immagine, di riservatezza e della personalità [F].
- **Ci sono voci di minori.** TSP contiene due bambine di 12 e 10 anni ([documentazione](https://mmsp.ece.mcgill.ca/Documents/Data/TSP-Speech-Database/TSP-Speech-Database.pdf)). AISHELL-3 dichiara due lettori sotto i 14 anni ([tabella](https://huggingface.co/datasets/AISHELL/AISHELL-3/raw/main/spk-info.txt)) [F]. Queste voci vanno tolte dai dati dei pesi distribuiti [D].

## 6 Analisi delle licenze

Non è un parere legale.

### 6.1 Come le leggiamo

1. Codice, pesi e dati hanno licenze separate. Si guardano tutte e tre.
2. La licenza scritta da chi ridistribuisce non cambia quella dell'autore. Caso provato: FCPE. Gli [autori](https://huggingface.co/ChiTu/FCPE) la danno in CC BY-NC-SA 4.0; [Applio](https://github.com/IAHispano/Applio) distribuisce lo stesso file, con la stessa impronta, sotto una dichiarazione MIT [F].
3. "Non commerciale" e AGPL-3.0 non stanno insieme: l'AGPL lascia a chiunque l'uso commerciale [D].
4. Una licenza permissiva su pesi addestrati con dati non commerciali resta un rischio. Se i pesi siano un'opera derivata dei dati è una questione aperta.
5. Licenza non chiara vuol dire non usabile nel pacchetto.

### 6.2 Codice

| Licenza | Esempi [F] | Con un plug-in AGPL-3.0 |
|---|---|---|
| MIT | [RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI), [FreeVC](https://github.com/OlaWod/FreeVC), [OpenVoice](https://github.com/myshell-ai/OpenVoice), [DDSP-SVC](https://github.com/yxlllc/DDSP-SVC), [BigVGAN](https://github.com/NVIDIA/BigVGAN), [HSVC](https://github.com/IAHispano/HSVC) | compatibile (elenco FSF, letto in una copia); si conserva l'avviso |
| Apache-2.0 | [RMVPE](https://github.com/Dream-High/RMVPE), [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) | compatibile con la versione 3 della GPL (elenco FSF, non riletto) |
| LGPL-3.0 | [PESTO](https://github.com/SonyCSLParis/pesto) | compatibile [D] |
| GPL-3.0 | [Seed-VC](https://github.com/Plachtaa/seed-vc) | si può unire: lo dice la sezione 13 dell'[AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.en.html) [F]; quella parte resta GPL-3.0 |
| AGPL-3.0 | [so-vits-svc](https://github.com/svc-develop-team/so-vits-svc) | stessa licenza |
| nessuna | [SaMoye](https://github.com/CarlWangChina/SaMoye-SVC), [NeuCoSVC](https://github.com/thuhcsi/NeuCoSVC), [HQ-SVC](https://github.com/ShawnPi233/HQ-SVC) | no: senza licenza non c'è permesso |

Unire codice GPL o AGPL di altri impedisce di offrire in futuro lo stesso plug-in anche con una licenza diversa [D].

### 6.3 Pesi

L'elenco per file, con byte e impronte, è nel [registro dei pesi](../datasets/pretrained_registry.md). In breve:

- **Si possono spedire per licenza:** [BigVGAN v2](https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x) (MIT), [HuBERT base](https://huggingface.co/facebook/hubert-base-ls960) (Apache-2.0), [SwiftF0](https://github.com/lars76/swift-f0) (MIT, con la riserva del suo autore sui dati).
- **Non chiari:** Pupu-Vocoder (MIT, ma addestrato anche su raccolte non commerciali), ContentVec (gli autori non dichiarano la licenza), WavLM (due licenze in conflitto), pesi base di RVC (MIT più una clausola "solo ricerca").
- **No:** FCPE e i vocoder di OpenVPI (CC BY-NC-SA 4.0), Vevo (CC BY-NC 4.0), FreeSVC (CC BY-NC-SA 4.0), mHuBERT-147 (CC BY-NC-SA 4.0).
- **Solo uso interno:** RMVPE. I pesi che tutti usano sono stati addestrati da terzi, senza licenza, anche con materiale ricavato da M4Singer, che è non commerciale.

### 6.4 Dati

| Condizione | Conseguenza | Esempi |
|---|---|---|
| CC0, pubblico dominio, CC BY 4.0, Apache-2.0, BSD | possono entrare nei pesi, con attribuzione | VCTK, LibriVox, AISHELL-3, TSP, VocalSet, LibriTTS-R |
| ODbL | solo valutazione: non è chiaro se i pesi siano un'opera prodotta o un database derivato | PTDB-TUG |
| condividi allo stesso modo | fuori dai pesi, per regola del progetto | PJS |
| non commerciale, solo ricerca | fuori dai pesi; anche l'uso come metro di un prodotto va confermato | Emilia, M4Singer, GTSinger, Expresso |
| raccolta dal web | fuori anche se la licenza è permissiva: l'audio resta di terzi | Emilia-YODAS ([scheda](https://huggingface.co/datasets/amphion/Emilia-Dataset)) |

Emilia pesa su gran parte dello stato dell'arte: è CC BY-NC 4.0 ([scheda](https://huggingface.co/datasets/amphion/Emilia-Dataset)) [F] ed è alla base dei pesi di Seed-VC, MeanVC e X-VC.

### 6.5 Librerie di esecuzione

| Libreria | Licenza [F] | Nel pacchetto |
|---|---|---|
| [ONNX Runtime](https://api.github.com/repos/microsoft/onnxruntime/releases/latest) 1.32.0 | MIT | sì, con il file di licenza e gli avvisi di terzi |
| [JUCE 9](https://juce.com/legal/juce-9-licence) | AGPLv3 oppure commerciale | sì, sotto AGPLv3 |
| VST3 SDK 3.8.0, incluso in [JUCE](https://github.com/juce-framework/JUCE) | MIT dalla 3.8 | sì |
| [ANIRA](https://github.com/anira-project/anira) | Apache-2.0 | possibile |
| RTNeural | BSD a 3 clausole (indirizzo non annotato) | possibile |
| [Catch2](https://github.com/catchorg/Catch2) | BSL-1.0 | solo prove |
| CUDA e cuDNN di NVIDIA | [licenza NVIDIA](https://docs.nvidia.com/cuda/eula/index.html) | no |

Sulle librerie NVIDIA [F]: si possono distribuire solo i file elencati, solo dentro un'applicazione che aggiunge funzioni sue e che è l'unica ad accedervi (1.1.2). È vietato usarle in modo da assoggettarle a una licenza open source (1.2, punto 5). Con un plug-in AGPL-3.0 è un conflitto [D]. La GPU può restare un componente che l'utente installa da sé, dopo un parere legale.

### 6.6 Che cosa può stare in un plug-in pubblico AGPL-3.0 [D]

- Il codice proprio, JUCE sotto AGPLv3, VST3 SDK, ONNX Runtime.
- Le reti proprie addestrate solo sui dati della prima riga di 6.4. Vanno pubblicate con una licenza dichiarata, la ricetta di addestramento e l'elenco delle attribuzioni.
- I pesi di terzi del primo gruppo di 6.3, con il loro avviso.
- Niente pesi non commerciali, niente pesi senza licenza, niente librerie NVIDIA.

Da portare a un legale: se i pesi siano "sorgente corrispondente" ai sensi dell'AGPL; se un modello che imita le uscite di WavLM ne erediti la licenza; che cosa cambi per i pesi addestrati da altri su dati non commerciali.

## 7 Criticità dei concorrenti e degli utenti

### 7.1 Prodotti, per categoria

Le tre categorie fanno lavori diversi e non si confrontano fra loro. Le righe sono in ordine alfabetico, non di merito. Prezzi letti il 24/12/2026, spesso presso rivenditori o recensioni: vanno ricontrollati. Funzioni e requisiti sono dichiarazioni dei produttori o di chi li recensisce [A]. La frequenza di campionamento non è verificata per nessun prodotto.

**Plug-in e programmi per la DAW**

| Prodotto | Che cosa fa | Dove elabora | Prezzo | Riferimento o addestramento | Fonti |
|---|---|---|---|---|---|
| ACE Studio 2.0 | sintesi del canto, cambio voce, da voce a MIDI | n.v. | 22 USD al mese o 398 USD a vita (Artist) | n.v. | [listino](https://acestudio.ai/pricing), [rivenditore](https://www.pluginboutique.com/products/15411-ACE-Studio-Artist-Lifetime-License) |
| Antares MetaMorph 1.1 | trasformazione della voce cantata; adatta da sé l'estensione | locale | 200 USD (una fonte, listini variabili) | voci incluse; importa modelli RVC | [Sound On Sound](https://www.soundonsound.com/news/antares-update-metamorph), [Yahoo](https://tech.yahoo.com/audio/articles/metamorph-isnt-replacing-human-voice-162246432.html) |
| Controlla Voice | cambio voce, oltre 700 voci; solo macOS | n.v. | n.v. | clonazione via web | [NewVSTs](https://newvsts.com/plugins/controlla-voice/) |
| Dreamtonics Vocoflex | trasformazione e fusione di voci, parlato e canto, in tempo reale | locale | 199 USD (159,20 in promozione) | almeno 10 s puliti; verifica d'identità all'acquisto | [Sound On Sound](https://www.soundonsound.com/reviews/dreamtonics-vocoflex), [Thomann](https://www.thomann.co.uk/dreamtonics_vocoflex.htm), [Native Instruments](https://www.native-instruments.com/en/pricing/vocoflex), [Plugin Boutique](https://www.pluginboutique.com/products/17561-Vocoflex) |
| IK Multimedia ReSing, ReSing Max | modelli di voce e strumento; anche ARA; solo render | locale | 129,99 e 199,99 USD; versione gratuita | programma di addestramento a parte; importa modelli RVC | [Sound On Sound](https://www.soundonsound.com/reviews/ik-multimedia-resing) |
| Sonarworks SoundID VoiceAI | cambio di voce o strumento su tracce | locale o cloud; internet serve sempre | 99 EUR; pack 29 EUR; bundle 169 EUR; cloud 19,99 EUR per 120 minuti | nessun addestramento dell'utente documentato | [Sonarworks](https://sonarworks.com/soundid-produce/voiceai), [GearNews](https://www.gearnews.com/soundid-voice-ai/) |
| Synthesizer V Studio 2 Pro | non converte audio: ricava note e testo e li risintetizza | n.v. | circa 99 USD | voci del catalogo | [Dreamtonics](https://dreamtonics.com/?p=4669), [Sound On Sound](https://www.soundonsound.com/reviews/dreamtonics-synthesizer-v-studio-2-pro) |
| VocalNet | trasformazione e fusione di 3 voci | n.v. | da 5,99 USD al mese | 5-10 s consigliati | [sessionloops](https://sessionloops.com/vocalnet) |
| Voice-Swap | canto con voci di artisti che danno il consenso e ricevono un compenso | probabilmente cloud (fonti discordi) | plug-in gratuito; crediti da 6,99 GBP al mese (fonti discordi) | addestramento a pagamento | [MusicTech](https://musictech.com/products/voice-swap-vst-plugin/), [Techlaugh](https://techlaugh.com/voice-swap/) |
| Yamaha Vocalo Changer | dal canto a una voce VOCALOID, in tempo reale | n.v. | circa 180 USD (144 in sconto, 2025) | solo voci del catalogo | [Yamaha](https://www.vocaloid.com/en/vcplugin/), [Plugin Librarian](https://www.pluginlibrarian.com/2025/07/vocaloid-vocalo-changer.html) |

**Servizi cloud**

| Servizio | Che cosa fa | Prezzo | Fonti |
|---|---|---|---|
| Altered Studio | conversione da voce a voce | cifre discordi, 19-87 USD al mese | [AI Tools Atlas](https://aitoolsatlas.ai/tools/altered-studio/pricing) |
| Audimee | conversione del canto e armonie | gratuito; 12, 25 e 49 USD al mese (aggregatore, 12/2026) | [Toolsplorer](https://toolsplorer.com/tool/audimee/) |
| ElevenLabs Voice Changer | conversione da voce a voce | 1.000 crediti al minuto; API 0,12 USD al minuto | [Toolworthy](https://www.toolworthy.ai/tool/elevenlabs-voice-changer), [Stork](https://www.stork.ai/blog/elevenlabs-voice-changer-2026) |
| Kits AI | canto | da 10 USD al mese (fonti discordi) | [Makerstack](https://makerstack.co/reviews/kits-ai-review/), [Techpresso](https://academy.techpresso.co/reviews/is-kits-ai-worth-it) |
| LALAL.AI Voice Changer | conversione su file | gratuito 10 minuti; 9,99 e 19,99 USD al mese | [LALAL.AI](https://www.lalal.ai/voice-changer/) |
| Murf Voice Changer | voci preimpostate | n.v. | [Murf](https://murf.ai/voice-changer) |
| PlayHT | chiuso; secondo terzi il servizio è finito il 31/12/2025 e le voci clonate non erano trasferibili | - | [Stork](https://www.stork.ai/blog/playht-alternatives-2026), [Murf, concorrente](https://murf.ai/blog/play-ai-transition-guide) |
| Resemble AI | conversione da voce a voce, anche in tempo reale | circa 99 USD al mese (discorde) | [Fora Soft](https://www.forasoft.com/blog/article/elevenlabs-alternatives) |
| Respeecher | conversione per film e doppiaggio, con consenso | cifre discordi, 9-499 USD al mese | [Knowara](https://knowara.com/ai-tools/voice/respeecher-review/) |

**Cambia-voce in tempo reale per dirette e giochi**

| Prodotto | Latenza dichiarata [A] | Latenza secondo terzi | Fonti |
|---|---|---|---|
| Dubbing AI | meno di 30 ms | n.v. | [Dubbing AI](https://dubbingai.io/articles/en/list/best-free-ai-voice-changers-vs-voicemod) |
| Supertone Shift | 47 ms, su CPU | n.v. | [Supertone](https://supertone.ai/ja/shift) |
| Voicemod | "ultra bassa", senza cifra | circa 100 o 150-250 ms, stime senza metodo | [VoxBooster](https://voxbooster.com/blog/real-time-voice-changer/) |
| w-okada (aperto) | - | 25-200 ms, stime discordi | [Game Head](https://game-head.com/en/realtime-ai-voice-changer-obs-discord/) |

Non abbiamo trovato nessun banco di misura controllato sulla latenza. Per Vocoflex una recensione riporta fino a 35 ms di elaborazione, che non è la latenza completa ([Sound On Sound](https://www.soundonsound.com/reviews/dreamtonics-vocoflex)).

**Criticità riportate da terzi**

- Vocoflex: artefatti con rumori di gola e di labbra, salti d'ottava su materiale non vocale; con un registro diverso bisogna trasporre a mano. La stessa recensione lo giudica naturale ([Sound On Sound](https://www.soundonsound.com/reviews/dreamtonics-vocoflex)).
- ReSing: ogni modifica ai controlli principali chiede un nuovo render; un'intonazione sbagliata resta sbagliata; i modelli fatti in casa rendono meno di quelli inclusi. Con un ingresso pulito gli artefatti sono pochi ([Sound On Sound](https://www.soundonsound.com/reviews/ik-multimedia-resing)).
- SoundID VoiceAI: più utenti segnalano blocchi durante l'elaborazione e picchi di CPU (forum di supporto: [1](https://support.sonarworks.com/hc/en-us/community/posts/24902339088786), [2](https://support.sonarworks.com/hc/en-us/community/posts/21981914615954), [3](https://support.sonarworks.com/hc/en-us/community/posts/22551593416338)).
- ElevenLabs: accento, emozione esagerata o persa, parole sbagliate, ogni tentativo pagato per intero. Sono poche recensioni ([Alleyway](https://aialleyway.com/elevenlabs-voice-changer/), [Tom's Guide](https://tomsguide.com/how-to/elevenlabs-now-lets-you-use-ai-to-change-your-voice-heres-how-to-sound-like-a-different-person)).
- MetaMorph: nessuna lamentela trovata; il prodotto è recente.

### 7.2 Problemi ricorrenti negli strumenti aperti

La frequenza riguarda le fonti lette (issue pubbliche, guide, recensioni), non tutti gli utenti. Reddit non era accessibile. Le segnalazioni non sono state riprodotte da noi. Il segno † vale per tutti i collegamenti fino al punto e virgola precedente.

| Problema | Quanto spesso | Dove | Causa tecnica probabile [D] | Che cosa comporta per il progetto [D] |
|---|---|---|---|---|
| Suono metallico, soprattutto su "s" e respiri | molto comune | RVC [119](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/issues/119), [2689](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/issues/2689) | il decodificatore tratta male le trame non sonore; rumore fisso nella rete; ingresso sporco | percorsi separati per sonoro, sordo e respiro, con la possibilità di tenere la sorgente; una misura solo per le sibilanti |
| Installazioni rotte: CUDA, dipendenze, schede nuove | molto comune | RVC [2745](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/issues/2745); Seed-VC [198](https://github.com/Plachtaa/seed-vc/issues/198), [203](https://github.com/Plachtaa/seed-vc/issues/203), [218](https://github.com/Plachtaa/seed-vc/issues/218) | versioni fissate di librerie esterne | tutto dentro il plug-in, niente Python |
| Non somiglia al bersaglio, trapela la sorgente | comune | OpenVoice [43](https://github.com/myshell-ai/OpenVoice/issues/43), [339](https://github.com/myshell-ai/OpenVoice/issues/339) †; Seed-VC [220](https://github.com/Plachtaa/seed-vc/issues/220) | il contenuto porta ancora la voce; riferimento corto; sessi diversi | contenuto ripulito, riferimento usato per intero, indicazione della qualità del riferimento |
| Latenza, scatti, gracchi | comune | Seed-VC [194](https://github.com/Plachtaa/seed-vc/issues/194); [RVC-Realtime-GUI](https://huggingface.co/niel-blue/RVC-Realtime-GUI) †; [guida](https://rentry.co/RVCRealtimeGuide) † | blocchi troppo piccoli, scheda video condivisa, driver audio | calcolo fuori dal thread audio; latenza dichiarata sul caso peggiore misurato |
| Serve una GPU, su CPU è lento | comune | Seed-VC [202](https://github.com/Plachtaa/seed-vc/issues/202), [210](https://github.com/Plachtaa/seed-vc/issues/210); per [w-okada](https://github.com/w-okada/voice-changer/blob/master/README_en.md) la CPU può bastare | reti grandi | un modo CPU vero, con reti piccole |
| Impostazioni confuse | comune | RVC [119](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/issues/119); [guida](https://rentry.co/RVCRealtimeGuide) † | parametri interni esposti | pochi comandi legati a ciò che si sente; il resto automatico |
| Accento della sorgente o accenti strani | da alcune fonti a comune | RVC [361](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/issues/361), [843](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/issues/843), [1082](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/issues/1082) † | il contenuto conserva l'accento; base in un'altra lingua | dichiarare il limite; prove in più lingue, italiano compreso |
| Acuti e falsetto: la voce sparisce, si arrochisce, salta d'ottava | da alcune fonti a comune | RVC [1012](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/issues/1012), [2266](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/issues/2266) †; [guida](https://github.com/mastermaiolo/rvc-dataset-studio/blob/main/docs/GUIDE.md) † | dati senza falsetto, errori d'ottava, taglio a 1100 Hz in RVC | F0 robusta, curva visibile e modificabile, trasposizione, avviso quando la nota è fuori dalla tessitura |
| Tremolio nelle transizioni cantate | alcune | Seed-VC [178](https://github.com/Plachtaa/seed-vc/issues/178), [197](https://github.com/Plachtaa/seed-vc/issues/197) | F0 instabile; forse il passaggio fra 44,1 e 48 kHz (non confermato) | F0 a passo fine; una prova dedicata alle transizioni |
| Raucedine; voci profonde trattate come rumore | alcune | w-okada [1562](https://github.com/w-okada/voice-changer/issues/1562) † | F0 che oscilla, rumore | periodicità e soffio come ingressi espliciti |
| Respiri e consonanti mute diventano voce | alcune | RVC [119](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/issues/119); [guida](https://xportstudio.com/blog/best-rvc-settings) † | decisione sbagliata fra sonoro e sordo | il sordo viene dalla sorgente |
| Interpretazione piatta | alcune, poche di utenti | [guida](https://thevocalmarket.com/blogs/how-to/ai-vocals-vs-human-vocals-what-producers-need-to-know-in-2026) †; [arXiv 2405.01730](https://arxiv.org/pdf/2405.01730) | energia e F0 semplificate | F0, energia e tempi passano dalla sorgente; misure prima e dopo |
| Progetti abbandonati | alcune | [so-vits-svc](https://github.com/svc-develop-team/so-vits-svc) (11/11/2023), [Seed-VC](https://github.com/Plachtaa/seed-vc) (21/11/2025) | manutenzione affidata a pochi | codice, ricetta e pesi propri e pubblici |
| Buchi su certe sillabe in tempo reale | un caso | Applio [28](https://github.com/IAHispano/Applio-App/issues/28) † | poco contesto; vocal fry | un minimo di ascolto del futuro; prove sul fry |
| Vibrato perso | n.v. come lamentela; misurato in [SVCC 2025](https://arxiv.org/html/2509.15629v2) | - | F0 lisciata | confrontare frequenza ed estensione prima e dopo |

### 7.3 Che cosa chiede chi lavora con la voce

Le prove sono deboli: nessuna intervista diretta a produttori o doppiatori.

- **Controllo.** Cambiare voce non corregge dizione, fraseggio o intonazione. Servono estensione e trasposizione ([ReSing](https://www.soundonsound.com/reviews/ik-multimedia-resing), [Vocoflex](https://www.soundonsound.com/reviews/dreamtonics-vocoflex)).
- **Due modi di lavoro.** Un ascolto a bassa latenza per provare e un render di qualità. Pochi concorrenti usano ARA [D].
- **Diritti.** Registrare una voce non autorizza a farne un modello; le guide di settore chiedono un consenso scritto ([Specifiction](https://specifiction.org/ai-fake-voice-generators-for-songs-in-2026-8-consent-and-rights-options/)) [A]. Il quadro è in [consenso e provenienza](../legal/consent_and_provenance.md).
- **Lavoro in locale.** Il cloud porta crediti, scadenze e servizi che chiudono, come PlayHT.

### 7.4 Quanto sono solide le prove

- **Forti:** sibilanti e respiri senza metallo; installazione semplice e senza GPU obbligatoria.
- **Discrete:** stabilità nella DAW; acuti e registri; somiglianza con riferimenti brevi; accento; due modi di lavoro; uso davvero scollegato dalla rete; pochi comandi chiari.
- **Deboli come lamentela, centrali come obiettivo:** esecuzione intatta (espressione, vibrato, dinamica); consenso e tracciabilità.

## Cosa non è stato verificato

**Sistemi e pesi**

- Licenze di LLVC, X-VC, MKL-VC, kNN-SVC, del codice di Vevo, dei pesi di FreeVC, kNN-VC, YingMusic-SVC.
- Quale delle due licenze valga per i pesi di WavLM.
- Se il file RMVPE in circolazione sia proprio quello pubblicato da chi lo ha riaddestrato.
- Se il BigVGAN large provato nell'articolo di Pupu-Vocoder sia il peso ufficiale NVIDIA o un riaddestramento.
- Dati di BigVGAN v2 nome per nome; dati e base di SPIN v2; dati di molti modelli di comunità per RVC.
- DiffSVC e CycleGAN-VC prima versione: articoli non riletti. Versioni 1-5 di DDSP-SVC.
- Per DDSP-SVC le letture del README citano due schede video diverse come configurazione di partenza (RTX 4060 e GTX 1660): non risolto.
- Per Seed-VC canto una lettura indica RMVPE come stimatore della F0, un'altra dice che il README non lo dichiara: non risolto.

**Comportamento**

- Vocoder e stimatori di F0 su falsetto, vocal fry e note sopra 600-1000 Hz.
- ContentVec e SPIN su canto e sussurro.
- Velocità su CPU: quasi mai pubblicata, e mai in condizioni confrontabili.
- Valori tipici di vibrato, registri, jitter e shimmer nel canto: visti solo in riassunti, quindi non riportati.

**Mercato e utenti**

- Latenze misurate da terzi, frequenze di campionamento, minimo di addestramento di quasi tutti i prodotti.
- Se VocalNet, Voice-Swap e ACE Studio elaborino in locale.
- Le issue segnate con †.

**Licenze e legge**

- L'elenco delle licenze compatibili della [FSF](https://www.gnu.org/licenses/license-list.html): il sito non rispondeva il 24/12/2026, ne abbiamo letto una copia.
- Indirizzi delle schede senza collegamento in 4.7, 4.8 e 4.9.

## 8 Benchmark preliminari

Tutto misurato su questo computer il 24 dicembre 2026, prima di qualunque addestramento. Materiale: registrazioni di VCTK, TSP, VocalSet e parlato italiano, voci mai usate per stimare qualcosa.

### 8.1 Quanto si perde senza convertire nulla

| Sistema | PESQ parlato inglese / italiano / canto | Errore mel | Velocità |
|---|---|---|---|
| Sintesi diretta (nostra), nessuna conversione | l'uscita è l'ingresso, errore −128…−137 dB | 0 | da misurare con le reti finali |
| BigVGAN v2 44 kHz (122 M pesi, MIT) | 4,18 / 4,13 / 3,87 | 1,09-1,79 dB | 5,2 volte il tempo reale su RTX 2060 |
| Pupu-Vocoder small (15,2 M, MIT) | 3,52 / 3,21 / 3,30 | 2,55-3,15 dB | 9,9 volte |
| Risintesi parametrica (parziali + rumore casuale) | 2,20 / 2,50 / 3,21 | - | - |
| La stessa, due volte con rumore diverso | 2,45 / 2,52 / 4,10 | - | - |

L'ultima riga dice perché la terzultima è bassa: quasi tutta la perdita è rumore *diverso*, non *peggiore*. Per questo il respiro si conserva campione per campione e non si risintetizza. Nessuno dei due vocoder è in tempo reale su CPU.

### 8.2 Che cosa porta il contenuto

Operatore in forma chiusa, voci mai viste, conversione da A a B su frasi che le due persone hanno detto davvero:

| Contenuto | distanza dal vero B | distanza da A |
|---|---|---|
| nessuna conversione (A contro B) | 10,1-10,2 dB | 0 |
| ContentVec, strato 12 | 7,45 dB | 8,73 dB |
| HuBERT base, strato 12 | 7,56 dB | 7,84 dB |
| HuBERT base, strato 9 | non migliore | |

HuBERT lascia passare un po' più della voce di partenza, ma la sua licenza è chiara (Apache 2.0); quella dei pesi di ContentVec no. La rete che ascolta impara da HuBERT mentre le voci che sente vengono deformate, quindi la parte che dipende dal corpo non può impararla.

### 8.3 Quanto riferimento serve

Tabella in `docs/mathematics/identity_operator.md`: 6,48 dB con 5 s, 6,31 con 10, 6,11 con 30, 5,99 con 60, 5,86 con 180 (ContentVec). La curva scende ancora dopo tre minuti: un vettore globale sarebbe piatto.

### 8.4 Trasposizione

Tabella in `docs/mathematics/representation.md`, capitolo 5: canto entro 1-2 cent con l'1-3 % di frame sbagliati; parlato entro 4-7 cent con il 5-7 %, quasi tutti ai bordi fra suono sonoro e sordo.

## 9 Architettura proposta

**Z-VISTA** come catena di otto parti. Dettaglio in `docs/architecture/overview.md`.

| Parte della specifica | Realizzazione | Rete? |
|---|---|---|
| Vocal Representation Engine | Z-REP, analisi sincrona al pitch | no |
| Content / Performance Disentanglement | Listener (contenuto) e otto numeri di esecuzione relativi alla norma della voce | sì, 6,4 M |
| Voice Identity Encoder | operatore lineare in forma chiusa più un vettore da 128 | nella rete centrale |
| Reference-Aware Synthesis | rete centrale, che risponde con inviluppi | sì, 4,8 M |
| Performance Preservation Engine | mappa dell'esecuzione: ogni controllo è una formula | no |
| Singing Continuity Engine | scomposizione del pitch in linea, vibrato e dettaglio; ottave intere; registro separato dall'altezza | no |
| Timbre Drift Monitor | due misuratori continui: strada fatta e distanza dal modello | no |
| Adaptive Model Routing | materiale riconosciuto con isteresi, cambio di trasposizione solo in pausa o su nota nuova, tre qualità con dissolvenza | no |

**La scelta di fondo.** I sistemi pubblici codificano la voce in poche caratteristiche e la rifanno da zero con un vocoder. Noi teniamo la voce vera di chi esegue, la dividiamo in parziali e resto, e cambiamo soltanto gli inviluppi. Vantaggi: a zero l'uscita è l'ingresso; tempi, respiri, attacchi e irregolarità restano; niente vocoder neurale nel percorso in tempo reale. Prezzo: ciò che del bersaglio non sta in inviluppi, altezza e respiro (forma dell'impulso glottale, raucedine tipica, abitudini di pronuncia) non viene imitato.

## 10 Analisi matematica

- Rappresentazione e sintesi: `docs/mathematics/representation.md`
- Identità come operatore: `docs/mathematics/identity_operator.md`
- Esecuzione e controlli: `docs/mathematics/performance_map.md`

**Massimo teorico.** Tre tetti che nessun addestramento supera con questa architettura:

1. *Prosodia.* Pitch e volume restano di chi esegue, e da soli portano identità: 70 % di riconoscimenti fra due persone note con una sinusoide che segue pitch e volume ([Helander 2007](https://www.isca-archive.org/interspeech_2007/helander07_interspeech.pdf)). Chi vuole la massima somiglianza deve recitare come il bersaglio.
2. *Informazione nel riferimento.* L'operatore ha 161 incognite per banda. Con 5 s di voce (circa 250 frame sonori, correlati fra loro) molte restano al valore comune; la curva 8.3 lo mostra.
3. *Variabilità della persona.* La stessa persona non dice due volte la stessa frase con gli stessi inviluppi. L'errore verso il «vero B» non può scendere sotto questa variabilità, che nei nostri dati non è misurabile (nessuna frase ripetuta dallo stesso lettore).

## 11 Piano di training

Dettaglio e comandi in `docs/machine_learning/training.md`. In breve:

1. Dati in cache con la stessa analisi del plug-in: 45 ore, 22.343 registrazioni, circa 790 voci adulte. Divisione per voce, fissata da un hash.
2. **Listener** (tre versioni secondo l'anticipo permesso): impara a dare le risposte di HuBERT mentre sente voci stirate, filtrate, coperte di rumore.
3. Le sue risposte si scrivono nelle cache: la rete centrale impara su ciò che riceverà davvero.
4. **Core** (tre versioni): ogni passo contiene 16 voci, ognuna con un riferimento e tre frasi da dire. Dove esistono frasi dette da più persone, la risposta giusta è quella vera dell'altra persona.
5. Ultimo quarto: un critico giudica se le immagini degli inviluppi sembrano vere.
6. Controlli prima di ogni avvio: `ML/tests/test_lab.py` e `ML/tests/preflight.py`.

L'addestramento vero parte solo su ordine del proprietario.

## 12 Piano ONNX

Le due reti di casa non usano ONNX Runtime: sono piccole (6,4 e 4,8 milioni di pesi), lavorano un frame alla volta con stato, e un lettore proprio di poche centinaia di righe evita una libreria da 15 MB e i conflitti di versione dentro il DAW (Windows ne porta una propria in `System32`, più vecchia). Ogni file di pesi contiene frame di controllo con le risposte dell'addestramento: se il calcolo non coincide, la rete viene rifiutata.

Per chi vuole usarle altrove le stesse reti si esportano anche in ONNX (`python -m zvista.export net.pt nome.onnx`): Listener, caratteristiche e vettore della voce, più l'operatore comune e la precisione del suo prior. Ogni file viene eseguito una volta in ONNX Runtime e confrontato: differenza massima 1,4·10⁻⁶.

ONNX Runtime 1.32 serve per il percorso Studio facoltativo, solo su file: HuBERT (95 M) e BigVGAN v2 (122 M). Regole: collegamento statico o DLL rinominata, un solo thread interno per sessione, mai nel thread audio, provider CPU garantito e DirectML facoltativo, nessuna DLL NVIDIA nel pacchetto (le condizioni non sono compatibili con AGPL). Stato: da fare, se le prove diranno che quel percorso suona meglio della sintesi diretta.

## 13 Piano di sviluppo VST3

| Fase | Contenuto | Stato al 24 dicembre 2026 |
|---|---|---|
| Fondazione | CMake, JUCE, VST3, stato di sessione, annulla, A/B, preset | fatto |
| Motore | tre qualità, due corsie, dissolvenze, nessuna allocazione nel callback | fatto, con test |
| Voci | creazione, conferma, libreria, esportazione, cancellazione definitiva | fatto, con test |
| File | render in alta qualità con metadati di provenienza | fatto, con test |
| Interfaccia | sei pagine, un solo pannello di controlli | fatto |
| Reti addestrate | Listener e Core per tre qualità | in attesa dell'ordine |
| Voci addestrate a lungo | messa a punto della rete su una voce | dopo il primo addestramento |
| Percorso Studio | HuBERT e BigVGAN su file | dopo il pilota |
| Prove nei DAW | REAPER, FL Studio e altri; ascolto | da fare |

## 14 Rischi tecnici

| Rischio | Segnale | Risposta |
|---|---|---|
| Il Listener piccolo capisce peggio di HuBERT | varianza spiegata bassa, consonanti confuse | più anticipo in Balanced e High; percorso Studio con HuBERT vero |
| Resta la voce di partenza | distanza da A bassa nel giudice, verificatori sotto 0,5 | contenuto livellato per parlante, più coppie vere, scambio delle statistiche |
| Voce «media» | dispersione degli inviluppi sotto 0,85 di quella vera | critico finale; peso alle variazioni |
| Pitch sbagliato di un'ottava | inviluppi assurdi per un frame | continuità del tracker; il livello non può salire oltre i limiti della mappa |
| Bersaglio molto più rauco della sorgente | rumore da alzare di oltre 15 dB | limite di guadagno; in futuro rumore sintetico modulato dal pitch |
| Carico sulla CPU | misura nel DAW | pesi a 8 bit, che stanno nella cache del processore |
| Abuso | voci usate senza permesso | conferma obbligatoria, metadati nei file, nessuna voce celebre inclusa |

## 15 Criteri di accettazione

Un traguardo è raggiunto solo se il numero è stato misurato su voci mai viste, con lo stesso programma per tutti i sistemi.

| Area | Criterio per la 0.1 | Traguardo |
|---|---|---|
| Integrità | a similarità 0 errore sotto −100 dB | come la 0.1 |
| Inviluppo, conversione A→B | almeno 1 dB meglio dell'operatore senza rete e 2 dB meglio dello spostamento medio | verso B sotto 6 dB |
| Identità (due verificatori) | media sopra 0,5 sulla scala 0 = due persone, 1 = la stessa | sopra 0,8 |
| Parole | distanza del contenuto sotto 0,5 di quella fra due persone | parole sbagliate non oltre 2 punti in più dell'originale |
| Pitch, canto | errore mediano sotto 5 cent, meno del 3 % oltre 50 | sotto 3 cent, meno dell'1 % |
| Latenza | Live sotto 80 ms, dichiarata esatta | Live sotto 60 ms |
| Tempo reale | nessuna allocazione, risultato indipendente dal blocco | come la 0.1 |
| Diritti | nessuna voce senza conferma, cancellazione vera, dichiarazione nei metadati dei file | lo stesso |
| Ascolto | prova alla cieca del proprietario | MUSHRA con almeno 10 persone |

«Meglio di tutti» non è un criterio: lo decide una prova alla cieca contro i prodotti citati nel capitolo 7, funzione per funzione. Finché non è fatta non lo scriviamo.

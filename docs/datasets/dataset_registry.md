# Registro dei dataset

Quali registrazioni addestrano le reti di ZYGOTE VOICE, quali servono solo a misurare, quali restano fuori e perché. Verifica del 24 dicembre 2026, italiano recitato aggiunto il 25, quattro raccolte di canto il 26. Non è un parere legale.

- **[D]** = deduzione nostra; **n.v.** = non verificato; **†** = visto solo nel riassunto di un motore di ricerca.
- **‡** = licenza letta il 22-23 dicembre 2026 e non riletta il 24.
- Voci, file e ore "in uso" sono contati sui file, non presi dalle pagine.
- Per le righe senza collegamento la pagina è stata letta ma l'indirizzo non è stato annotato.

I dataset non sono distribuiti con il plug-in né con questo repository.

## Regole

1. **La licenza di un file non è il consenso a clonare una voce.** La [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en), sezione 2(b)(1), non concede i diritti di immagine, di riservatezza e della personalità. La rinuncia che contiene riguarda solo i diritti di chi dà la licenza, non quelli della persona registrata. Per CC0 e pubblico dominio ci comportiamo allo stesso modo [D].
2. **Nessuna voce dell'addestramento viene mai offerta come voce bersaglio**, né con il nome né senza. Le raccolte servono ad addestrare reti generali.
3. **Ogni voce sta in una parte sola**: addestramento, validazione o prova. La parte si ricava dall'impronta SHA-256 di raccolta e nome della voce (circa 8 su 100 alla prova, 6 su 100 alla validazione) e non cambia più.
4. **Cantanti tenuti da parte.** Di VocalSet female7, female8, female9, male9, male10 e male11 servono solo alla prova; female6 e male8 alla validazione. Di GTSinger IT-Bass-2 serve solo alla prova fino al pilot 10 (nel definitivo restano fuori quattro canzoni, vedi in fondo); ZH-Alto-1 e ZH-Tenor-1, che hanno molte frasi in comune, alla validazione.
5. **PTDB-TUG e vocadito non entrano mai nell'addestramento.**
6. **Licenza non chiara vuol dire non usabile nei pesi.** Restano fuori anche le licenze senza opere derivate e di sola ricerca. Dal 24 dicembre 2026, per decisione del proprietario, sono ammesse le raccolte di canto non commerciali con condivisione allo stesso modo: il plug-in è gratuito, e le reti che ne imparano si pubblicano sotto **CC BY-NC-SA 4.0**, separate dal codice AGPL.
7. **Le voci di minori note restano fuori dai pesi**: CA e CB di TSP, SSB0393 e SSB1126 di AISHELL-3, i 14 attori sotto i 18 anni di Emozionalmente. Applicato in `ML/zvista/data.py` (`MINORS`).
8. **Con i pesi si pubblicano le attribuzioni**: titolo, autori, licenza, indirizzo, modifiche fatte; il testo della licenza Apache 2.0; l'avviso di TSP. Per ogni rete si conserva l'elenco dei file usati, con licenza, impronta e data di lettura.

Nessuna licenza letta parla in modo esplicito di pesi addestrati. "Usabile" vuol dire: la licenza permette opere derivate, senza clausole contrarie per un progetto gratuito e aperto.

## 1 Usati per i pesi distribuiti

| Raccolta | Titolare e contenuto | Licenza | Attribuzione | Come si ottiene | Limiti |
|---|---|---|---|---|---|
| **VCTK 0.92** (sottoinsieme) | University of Edinburgh, CSTR. Parlato inglese letto, 110 parlanti fra 18 e 38 anni, 48 kHz. In uso: 25.172 frasi, 23,65 ore | [CC BY 4.0](https://datashare.ed.ac.uk/handle/10283/3443) ‡ | Yamagishi, Veaux, MacDonald, University of Edinburgh, CSTR, [doi:10.7488/ds/2645](https://doi.org/10.7488/ds/2645) | letture parziali dell'archivio ufficiale (11.747.302.977 byte): solo il primo microfono, un numero limitato di frasi per voce | una lingua, solo lettura; testo del consenso dei parlanti n.v.; la versione a 96 kHz sullo stesso sito ha un'altra licenza (ODC-By 1.0) |
| **LibriVox** (estratti) | i volontari di LibriVox, che donano le letture al pubblico dominio. 17 lingue. In uso: 994 estratti di circa 3 minuti, 750 lettori, 51,77 ore, di cui 39 estratti in italiano; MP3 a 128 kbit/s | [pubblico dominio secondo il diritto USA](https://librivox.org/pages/public-domain/) | non richiesta; la pubblichiamo lo stesso: i volontari di LibriVox, [librivox.org](https://librivox.org) | catalogo dall'[interfaccia pubblica](https://librivox.org/api/info), estratti con letture parziali da archive.org | fuori dagli USA lo stato va controllato paese per paese; la pagina non parla né di clonazione né di addestramento; età dei lettori ignota; audio compresso; 719 estratti passano il controllo di qualità |
| **LibriVox in italiano** | gli stessi volontari. Pezzi di 3 minuti da 87 audiolibri italiani: 576 scaricati, 458 tengono il controllo di qualità. In uso: 23,85 ore di 88 lettori, 11 dei quali solo per l'esame; MP3 a 128 kbit/s | [pubblico dominio secondo il diritto USA](https://librivox.org/pages/public-domain/) | non richiesta; la pubblichiamo lo stesso | `ML/tools/librivox_it.py`: catalogo pubblico, letture parziali da archive.org, 1,67 GB, 26 dicembre 2026 | come sopra; la lingua di chi legge non è dichiarata, qualche lettore può non essere madrelingua |
| **AISHELL-3** (sottoinsieme) | Beijing Shell Shell Technology Co., Ltd. Mandarino letto. La raccolta ha 218 lettori, circa 85 ore e 88.035 frasi. In uso: 107 lettori, 6.469 frasi, 5,63 ore, 44,1 kHz | [Apache License 2.0](https://www.openslr.org/93/) | Shi, Bu, Xu, Zhang, Li, [arXiv 2010.11567](https://arxiv.org/abs/2010.11567), con il testo della licenza | file singoli dalla [pagina dei titolari](https://huggingface.co/datasets/AISHELL/AISHELL-3) | 2 lettori sotto i 14 anni, uno dei quali (SSB0393) fra quelli scaricati ([tabella](https://huggingface.co/datasets/AISHELL/AISHELL-3/raw/main/spk-info.txt)); 173 lettori stanno nella fascia 14-25, che non esclude altri minori; consenso n.v.; 79 lettori su 107 passano il controllo del fondo |
| **TSP Speech Database** | Peter Kabal, McGill University. Frasi di Harvard in inglese, camera anecoica, 48 kHz. 1.444 file, 0,95 ore: 12 donne, 11 uomini (la voce ME è andata persa) e 2 bambine | [BSD a 2 clausole](https://mmsp.ece.mcgill.ca/Documents/Data/), copyright 2018 Peter Kabal | avviso di copyright e liberatoria, per intero, nella documentazione | [archivio ufficiale a 48 kHz](https://mmsp.ece.mcgill.ca/Documents/Data/TSP-Speech-Database/48k.zip), 253.816.919 byte | CA (12 anni, 60 frasi) e CB (10 anni, 6 frasi) sono bambine: l'autore le considera aggiunte, fuori dalla raccolta principale ([documentazione](https://mmsp.ece.mcgill.ca/Documents/Data/TSP-Speech-Database/TSP-Speech-Database.pdf)); licenza nata per il software; consenso non descritto |
| **VocalSet 1.1** | Wilkins, Seetharaman, Wahl, Pardo. Canto di 20 professionisti (9 donne, 11 uomini): vocalizzi e tecniche. 3.613 file; 8,79 ore contate, 10,1 dichiarate | [CC BY 4.0](https://zenodo.org/records/1442513) ‡ | Wilkins, Seetharaman, Wahl, Pardo, VocalSet 1.1, Zenodo 1442513 | archivio ufficiale da Zenodo, 2.077.243.579 byte, SHA-256 `df3dbe37b3dd840dce4bf7a4d2545d36daf38abc63a368f0e2003764aa7fa124`, scaricato il 20 dicembre 2026 | poche voci; persone che hanno partecipato a uno studio, senza un consenso specifico alla clonazione |
| **GTSinger** (parte) | Zhang e altri, Zhejiang University. Canzoni in nove lingue di 20 cantanti professionisti, con tecniche (falsetto, voce mista, soffiata, faringea, vibrato, glissando) e versioni parlate; 48 kHz, 24 bit. In uso: 8.390 registrazioni, 23,97 ore, 554 canzoni; 1 GB per ognuno dei sei cantanti italiani e inglesi, 0,5 GB per gli altri | [CC BY-NC-SA 4.0](https://huggingface.co/datasets/GTSinger/GTSinger) | Zhang, Pan, Guo e altri, *GTSinger: A Global Multi-Technique Singing Corpus with Realistic Music Scores for All Singing Tasks*, NeurIPS 2024, [arXiv 2409.13832](https://arxiv.org/abs/2409.13832) | pagina dei titolari su Hugging Face, file singoli con SHA-256 controllato (`ML/tools/gtsinger_get.py`), 12,92 GB, 25 dicembre 2026 | non commerciale, stessa licenza per ciò che ne deriva; la pagina chiede a chi usa i dati di assumersene la responsabilità e di tenere indenni gli autori |
| **Emozionalmente** | Fabio Catania. Italiano recitato con sette emozioni da attori non professionisti, registrato con i loro telefoni e computer, 16 kHz. La raccolta ha 6.902 clip di 431 attori. In uso: 6.728 clip di 417 adulti, 6,15 ore; in 4.718 (4,30 ore) almeno metà degli ascoltatori ha riconosciuto l'emozione voluta | [CC BY 4.0](https://zenodo.org/records/12616095) | Fabio Catania, *Emozionalmente: a crowdsourced Italian speech emotional corpus*, Zenodo 12616095, 2024 | archivio ufficiale da Zenodo, 559 MB, 25 dicembre 2026 | niente sopra 8 kHz; stanze e microfoni qualunque: qui conta come si dice, non come suona; tenute solo le clip giudicate ben registrate da 6 ascoltatori su 10; consenso alla clonazione non citato |
| **URSing** | Li, Wang, Duan, University of Rochester. 65 canzoni pop inglesi e cinesi, studenti in cabina. Solo la voce sola: 4,13 ore, 3,17 senza le pause; fra voce e fondo 74 dB (mediana) | [CC BY 4.0](https://zenodo.org/records/6404999) | *University of Rochester Audio-Visual Solo Singing Performance Dataset*, Zenodo 6404999 | `ML/tools/free_singing.py`: solo i file della voce, letti a pezzi dall'archivio e controllati con il CRC-32 | molte sono cover: la licenza copre la registrazione, non la composizione; nessuna canzone viene ridistribuita |
| **N20EMv2** | Gu, Ou, Zeng, Zhang, Wong, Wang, National University of Singapore. 157 canzoni inglesi di circa 30 cantanti, **16 kHz**. Solo la voce: 8,37 ore, 6,65 senza le pause; 48 dB | [CC BY-SA 4.0](https://zenodo.org/records/10814703), che si può [portare nella GPL-3.0](https://creativecommons.org/share-your-work/licensing-considerations/compatible-licenses/) | *N20EMv2 dataset*, Zenodo 10814703 | lo stesso | sopra 8 kHz non insegna niente (`tune.py` lo salta); cover |
| **LM-SSD** | Schwär, Krause, Fast, Rosenzweig, Scherbaum, Müller, 2024. 12 canzoni, 4 cantanti (2 donne, 2 uomini). Solo le riprese senza chitarra nel microfono (C0): 3,5 ore, 2,56 senza le pause; 64 dB | [CC BY 4.0](https://zenodo.org/records/20287765) | [doi:10.5334/tismir.166](https://doi.org/10.5334/tismir.166), Zenodo 20287765 | lo stesso | alcune sono cover |
| **Jingju a Cappella** (parte) | Gong, Caro Repetto, Yang, Serra, Universitat Pompeu Fabra. Arie dell'opera di Pechino. Solo gli adulti con studi, ripresi in studio: 97 registrazioni | [CC BY 4.0](https://zenodo.org/records/6536490) | *Jingju a Cappella Recordings Collection*, Zenodo 6536490 | lo stesso, scelte dalla tabella dei titolari | fuori gli allievi, fra i quali ci sono bambini, e le registrazioni di dischi in commercio |

Controllo di qualità: LibriVox chiede almeno 44 dB fra voce e fondo e una banda oltre 9 kHz; AISHELL-3 almeno 42 dB fra voce e fondo.

## 2 Solo valutazione

In uso oggi ci sono solo le prime tre e DAPS. Le altre sono proposte: non scaricate. Per quelle non commerciali va confermato che si possa misurare con esse un prodotto pubblico.

| Raccolta | Contenuto | Licenza | Perché non nei pesi |
|---|---|---|---|
| **PTDB-TUG** | parlato inglese letto, 20 parlanti, 48 kHz, con altezza di riferimento. Pirker, Wohlmayr, Petrik, Pernkopf, TU Graz | [ODbL 1.0 con DbCL](https://www.spsc.tugraz.at/databases-and-tools/ptdb-tug-pitch-tracking-database-from-graz-university-of-technology.html) ‡ | non è chiaro se i pesi siano un'opera prodotta o un database derivato |
| **vocadito** | 40 estratti di canto solista. Bittner e altri | [CC BY 4.0](https://zenodo.org/records/5578807) ‡ | la licenza lo permetterebbe; resta fuori perché è la prova del canto |
| **EMOVO** | italiano recitato da 6 attori professionisti, 14 frasi per 7 emozioni, 48 kHz, 588 registrazioni, 0,51 ore. Costantini, Iaderola, Paoloni, Todisco, LREC 2014 | non trovata: la copia usata, indicata dal proprietario ([GitHub](https://github.com/irenemante/ser_emovo)), non ne dichiara una | solo esame interno: gli stessi testi detti da sei persone con le stesse emozioni permettono di confrontare una conversione con la persona vera |
| **DAPS** | venti lettori inglesi in studio, e la stessa lettura ripresa da un tablet o da un telefono in stanze vere; 16,1 GB. Mysore, Adobe Research. In uso dal 27 dicembre: 24 brani da 8 secondi, per l'esame del restauro (`ML/tools/real.py`) | [CC BY-NC 4.0](https://zenodo.org/records/4660670) ‡ | non commerciale; e un esame su danni veri vale solo se nessuna lezione li ha visti |
| EARS | parlato | CC BY-NC 4.0 ‡ | non commerciale |
| Expresso | 4 parlanti, 48 kHz, circa 40-46 ore, 79 minuti di sussurro | [CC BY-NC 4.0](https://speechbot.github.io/expresso/) | non commerciale |
| wTIMIT | 48 parlanti, 450 frasi dette e sussurrate | [ricerca e uso non commerciale](http://isle.illinois.edu/sst/data/wTIMIT/index.html) † | non commerciale |
| CREMA-D | 91 attori (numero n.v.), emozioni | ODbL e DbCL (fonti secondarie) | come PTDB-TUG |

## 3 Esclusi

| Raccolta | Licenza o condizioni | Motivo |
|---|---|---|
| Emilia | [CC BY-NC 4.0](https://huggingface.co/datasets/amphion/Emilia-Dataset) | non commerciale; raccolta dal web |
| Emilia-YODAS | [CC BY 4.0 dichiarata](https://huggingface.co/datasets/amphion/Emilia-Dataset) | l'audio resta dei proprietari originali; nessun consenso |
| M4Singer | [CC BY-NC-SA 4.0](https://m4singer.github.io) (uno specchio scrive MIT: è un errore) | non commerciale |
| OpenSinger, Opencpop | non commerciali secondo una [tabella di terzi](https://arxiv.org/abs/2401.17619); originali n.v. | non commerciale |
| ACE-Opencpop | [CC BY-NC 4.0](https://arxiv.org/abs/2401.17619) | non commerciale |
| PopBuTFy | [CC BY-NC-SA 4.0, su richiesta](https://github.com/MoonInTheRiver/NeuralSVB) | non commerciale |
| CSD | [CC BY-NC-SA 4.0](https://zenodo.org/records/4785016) | non commerciale |
| SingStyle111 | [accordo su richiesta](https://dsqvival.github.io/singstyle111) | solo uso non commerciale; la CC BY 4.0 dell'articolo vale per l'articolo |
| NHSS | [licenza firmata](https://hltnus.github.io/NHSSDatabase) | solo ricerca |
| NUS-48E | fonti secondarie | solo ricerca |
| Kiritan | [condizioni proprie](https://zunko.jp/kiridev) | non commerciale |
| JVS-MuSiC | condizioni proprie | ricerca e uso non commerciale; licenza commerciale a pagamento |
| jaCappella | [condizioni proprie](https://tomohikonakamura.github.io/jaCappella_corpus) | uso commerciale solo con permesso a pagamento |
| Dagstuhl ChoirSet 1.2.3 | [CC BY-NC-SA 4.0](https://zenodo.org/records/4618287); versioni vecchie diverse | non commerciale |
| Choral Singing Dataset | [CC BY-NC 4.0](https://zenodo.org/records/2649950) | non commerciale |
| Erkomaishvili | [CC BY-NC 4.0](https://zenodo.org/records/6900390) | non commerciale |
| Jingju a cappella | parte 1 [CC BY-NC](https://zenodo.org/records/1323561); parte 2 [contraddittoria](https://zenodo.org/records/842230) | non commerciale o non chiara |
| EmoV-DB | solo scopi non commerciali | non commerciale |
| ESD | modulo firmato | solo ricerca |
| RAVDESS | CC BY-NC-SA 4.0 (fonte secondaria); licenza commerciale acquistabile | non commerciale |
| DDS | n.v.; deriva da DAPS e VCTK | eredita il limite di DAPS |
| PJS | [CC BY-SA 4.0](https://sites.google.com/site/shinnosuketakamichi/research-topics/pjs_corpus); la pagina ammette l'uso commerciale | condividi allo stesso modo: escluso per regola del progetto |
| Gugak-VocalSet | CC BY 4.0 su [Zenodo](https://zenodo.org/records/25466017) e [arXiv](https://arxiv.org/abs/2610.15350); "termini non ancora definiti" nel deposito del codice; licenza governativa coreana sul sito | contraddittoria. 20 professionisti, 24,5 ore: è la prima da chiarire con gli autori |
| Cantoría | due versioni, [CC BY 4.0](https://zenodo.org/records/5851070) e [CC BY-NC 4.0](https://zenodo.org/records/5878677) | contraddittoria; serve una conferma scritta |
| Vocal92 | [CC BY 4.0 sulla pagina](https://ieee-dataport.org/node/10442), non commerciale nel riassunto dell'articolo | contraddittoria. 146,7 ore, 92 volontari |
| M-AILABS | BSD modificata secondo uno [specchio di terzi](https://github.com/i-celeste-aurora/m-ailabs-dataset); BY-NC-ND secondo un'altra fonte | contraddittoria |
| CHAINS | contraddittoria; sito non raggiungibile | non chiara |
| CLIPS, CSTR NAM TIMIT Plus, dati delle sfide SVCC | n.v. | non chiara |

## 4 Candidati per dopo

Non scaricati e non usati per i pesi di oggi. Prima dell'uso si rilegge la licenza originale e se ne conserva una copia.

| Raccolta | Contenuto | Licenza | A che cosa servirebbe | Riserve |
|---|---|---|---|---|
| LibriTTS-R | parlato inglese restaurato, 2.456 parlanti, 24 kHz | [CC BY 4.0](https://openslr.org/141/) | molte voci diverse | niente alte frequenze; una citazione su uno specchio porta un indirizzo BY-NC-ND, sembra un errore |
| LibriTTS | 585 ore, 24 kHz | [CC BY 4.0](https://openslr.org/60/) | come sopra | come sopra |
| MLS, italiano | audiolibri da LibriVox, 16 kHz (n.v.); 3,8 GB in Opus, 15 GB in FLAC | [CC BY 4.0](https://openslr.org/94/) | contenuto e pronuncia in italiano | niente alte frequenze |
| VoxPopuli, italiano | 91 ore trascritte, 306 parlanti, 16 kHz | [dati CC0 con avviso del Parlamento europeo](https://huggingface.co/datasets/facebook/voxpopuli); codice CC BY-NC | solo contenuto | persone pubbliche riconoscibili |
| Hi-Fi TTS | 291,6 ore, 10 parlanti, 44,1 kHz (banda reale n.v.) | [CC BY 4.0](https://openslr.org/109/) | alte frequenze | un solo archivio da 38,5 GiB |
| DR-VCTK | VCTK registrato di nuovo con 8 microfoni comuni, 109 parlanti | [CC BY 4.0](https://zenodo.org/records/6680539) | robustezza al microfono | licenza del sottoinsieme da 1,67 GB n.v. |
| Common Voice | registrazioni volontarie, MP3 | [CC0 con condizioni](https://mozilladatacollective.com): non identificare i parlanti, non ripubblicare | solo contenuto | termini completi n.v. |
| GLOBE V3 | 724 mila frasi inglesi ricavate da Common Voice | [CC0 sulla scheda](https://huggingface.co/datasets/MushanW/GLOBE_V3) | solo contenuto | consenso non trattato |
| EmoGator | risate, sospiri e altri suoni di 357 persone, fino a 16 kHz | [Apache-2.0 del deposito](https://github.com/fredbuhl/EmoGator) ‡ | suoni che non sono parole | nessuna licenza separata per l'audio |

## 5 Lacune

- **Canto.** Di sicuro ci sono solo VocalSet e vocadito. Vie d'uscita: chiarire per iscritto Gugak-VocalSet, Cantoría e Vocal92; registrare cantanti pagati, con un contratto che nomini addestramento, distribuzione dei pesi e uso commerciale; comprare licenze (JVS-MuSiC, jaCappella).
- **Sussurro.** Nessuna raccolta trovata con licenza commerciale. Va ricavato dal parlato o registrato con consenso scritto.
- **Italiano a banda piena.** Risolto per la lettura (LibriVox, 24 ore; altre 360 a disposizione). Il recitato di Emozionalmente si ferma a 8 kHz; il canto italiano c'è solo in GTSinger, nelle lezioni dal 26 dicembre sera.

## 6 Cosa non è stato verificato

- Il testo del consenso dato dai parlanti, per quasi tutte le raccolte.
- L'età dei lettori di LibriVox e, dentro la fascia 14-25, di AISHELL-3.
- I testi originali delle licenze di M-AILABS, OpenSinger, Opencpop, EMOVO, CLIPS, CHAINS, NUS-48E, CREMA-D, RAVDESS e del sottoinsieme di DR-VCTK.
- La banda reale di Hi-Fi TTS e LibriTTS-R; le dimensioni di LibriTTS-R, GLOBE, VoxPopuli italiano ed Expresso.
- Se misurare un prodotto pubblico con raccolte non commerciali sia permesso.

## Una riserva sul sito di LibriVox (letta il 26 dicembre 2026)

Le registrazioni di LibriVox sono donate al pubblico dominio e stanno su archive.org, che nel suo `robots.txt` non mette limiti all'addestramento. Il **sito** librivox.org invece, nel suo `robots.txt`, dichiara `ai-train=no`: una riserva sull'uso di ciò che si prende da lì per addestrare reti (testo standard di Cloudflare).

- L'audio in uso viene tutto da archive.org. Dal sito librivox.org veniva l'elenco dei lettori (chi legge quale capitolo), chiesto da `tools/librivox_it.py` il 25 dicembre, prima di leggere questa riserva.
- Da ora nessuno strumento interroga librivox.org per questo scopo. Archive.org dà le stesse informazioni (titolo «Read by ..» e descrizione).
- **Deciso dal proprietario il 26 dicembre 2026, conoscendo la riserva: le registrazioni restano, anche nel training definitivo.** Il pubblico dominio permette l'uso; la volontà del sito è un'altra cosa, e la documentazione pubblica la dice. I volontari di LibriVox sono citati in `THIRD_PARTY_NOTICES.md`. LibriVox pesa 34 % (italiano) e parte del 10 % (altre lingue) delle lezioni.

**Trovate e non prese**: circa mille poesie lette ciascuna da 9-20 persone (raccolta «Weekly Poetry»). Sarebbero coppie vere con centinaia di testi. Non prese per la stessa riserva, e perché il terzo pilot, con una lezione su cinque di coppie vere, non ha alzato la somiglianza nell'esame.

## Canto italiano: che cosa esiste (ricerca del 26 dicembre 2026)

Nelle lezioni ce ne sono 26 minuti su circa 23 ore di canto, tutti della stessa aria (VocalSet, «Caro mio ben»). Cercato su Zenodo, Hugging Face, archive.org, ccMixter e negli articoli.

| Raccolta | Canto italiano | Si può usare? |
|---|---|---|
| [GTSinger](https://huggingface.co/datasets/GTSinger/GTSinger) | 286 minuti, 3 professionisti, 48 kHz, voce sola; quasi tutto lirica e romanze, poco pop | **In uso nelle lezioni** dal 26 dicembre 2026, per decisione del proprietario. [CC BY-NC-SA 4.0](https://huggingface.co/datasets/GTSinger/GTSinger/blob/main/dataset_license.md); Seed-VC è GPL-3.0. I pesi si pubblicano: deciso dal proprietario il 28 dicembre 2026 |
| [SingStyle111](https://archives.ismir.net/ismir2023/paper/000091.pdf) | 88 minuti, opera | si chiede firmando un modulo; solo ricerca non commerciale |
| [Arie italiane, LREC 2026](https://aclanthology.org/2026.lrec-1.454/) | quasi 2 ore, 24 arie | fatta per allineare i testi; non trovato dove si scarichi, né se la voce è sola |
| ccMixter | 3 brani a cappella | MP3, CC BY-NC |
| archive.org | solo con accompagnamento o dischi a 78 giri | no |

Nessuna raccolta libera, di sola voce e a banda piena.

**Come entra** (`tune.py`, scaffale `italian_songs`): 1.535 frasi, 5,3 ore con i testi parlati dagli stessi cantanti; il 16 % delle lezioni. Quattro canzoni restano fuori da ogni lezione, per l'esame: «Pur dicesti» e «Tuca tuca» (soprano), «Ombra mai fu» (primo basso), «O cessate di piagarmi» (secondo basso). Nel pilot 10 resta fuori anche tutto il secondo basso; nel definitivo entrano tutti e tre (`python -m zvista.tune enrol`). Una rete che ha imparato da qui, o che nasce da una che l'ha fatto, porta un file `terms.txt`, e il file per il plug-in cita la raccolta nella licenza.

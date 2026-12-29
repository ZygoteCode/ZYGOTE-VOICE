# Insegnare l'italiano alla base

La base del motore dei file è Seed-VC ([risultati](../validation/results.md), punto 20). Suona come una persona, ma l'italiano non l'ha mai sentito. Qui c'è come glielo insegniamo. Codice: `ML/zvista/tune.py`, `ML/zvista/seedvc.py`; raccolta delle letture: `ML/tools/librivox_it.py`.

**L'addestramento vero parte solo su ordine del proprietario.**

```
python tools/librivox_it.py get --hours 30     # letture italiane, 1,67 GB da archive.org, pubblico dominio
python -m zvista.tune shelves                  # le registrazioni come numeri, circa 320 MB l'ora
python -m zvista.tune <nome> --minutes 40      # impara a tempo
python -m zvista.exam <nome>                   # esame: lettura, recitato, parlato, canzoni, vocalizzi
```

## 1. Una lezione

Due pezzi della stessa persona, mai sovrapposti: un **esempio** (2-9 secondi, uno su tre 14) e una **frase da dire** (4-10 secondi). La rete riceve l'esempio, le parole della frase dette *da un altro corpo* e l'altezza vera. Deve rifare la registrazione vera.

- **L'altro corpo** non chiede una rete. La registrazione si suona dal 15 al 32 % più veloce o più lenta, e altezza e corpo si spostano insieme; poi l'inviluppo dello spettro si allarga o si stringe dal 4 al 19 %, quattro volte su cinque nello stesso verso, e si colora. Il tempo rubato dalla velocità torna da solo, perché le parole vengono ridistese sui fotogrammi.

  Quanto deve essere forte lo ha detto un errore. Nella prima prova di 4 minuti il travestimento poteva essere debole, e in una lezione su otto mancava: la rete ha cominciato a prendere un po' di voce dalle parole, e le conversioni somigliavano di più a chi parla (+0,02-0,03 per ECAPA) e di meno a chi si voleva (canzoni −0,04). Misurato su 14 registrazioni:

  | travestimento | stessa persona per ECAPA (sconosciuti 0,12) | lettere sbagliate |
  |---|---|---|
  | primo: da niente a forte | 0,53, un decimo sopra 0,79 | 7,0 % |
  | **mai vicino a sé** | **0,28, un decimo sopra 0,41** | **5,3 %** |
  | solo il colore medio di un'altra persona | 0,98 | 0,7 % |
- **L'altezza** si dice al centro di ogni fotogramma e fra un gradino e l'altro della tabella: così può sparire il ritardo di 12 ms della rete pubblicata.
- **Il silenzio non si impara.** Emozionalmente finisce a 8 kHz, gli MP3 a 16: sopra, nessuna lezione.

## 2. Dove si decidono le parole

La rete va dal rumore alla voce lungo una strada retta. Errore sulla direzione, stessa frase, se le si dicono cose sbagliate:

| punto della strada | tutto giusto | parole di un'altra frase | nessun esempio | altezza +2 semitoni |
|---|---|---|---|---|
| 0 | 0,571 | 2,160 | 1,132 | 0,652 |
| 0,05 | 0,529 | 0,949 | 0,601 | 0,613 |
| 0,1 | 0,496 | 0,709 | 0,511 | 0,582 |
| 0,2 | 0,476 | 0,546 | 0,475 | 0,555 |
| 0,4 | 0,482 | 0,498 | 0,482 | 0,540 |
| 0,8 | 0,655 | 0,657 | 0,656 | 0,660 |

**Che cosa si dice e chi lo dice si decide nel primo decimo.** Il metodo pubblicato sparge le lezioni in modo uguale e ne mette lì una su dieci. Noi ne mettiamo più di una su tre (sette su dieci secondo u³, le altre ovunque): a parità di tempo le parole pesano 4,4 volte di più.

Usare passi più piccoli all'inizio quando si converte invece non aiuta (lettere sbagliate −1 % ± 1 %): non è un errore di calcolo, è che la rete non conosce la lingua.

Per l'uso vale il contrario di quello che credevamo: passi piccoli lì non cambiano le lettere, ma alzano la somiglianza, e in tutto ne bastano 12 invece di 30 ([risultati](../validation/results.md), punto 27).

## 3. Perché non dimentichi le voci

Il primo pilot ha imparato l'italiano e ha perso somiglianza (parlato −0,026, canzoni −0,043). Quattro rimedi, tutti in `tune.py`:

- **L'impronta della voce da più registrazioni**: l'esempio e altri otto secondi della persona, mai la frase da rifare (vedi sotto).
- **Più persone**: 651 lettori in sedici lingue, un minuto ciascuno (`voices`).
- **L'ancora** (`anchor()`): in un quinto delle lezioni una persona dà l'esempio e un'altra le parole. Nessuno sa come deve suonare, ma la rete pubblicata ha una risposta: la nuova non se ne allontana, ai punti della strada dove passa la vecchia.
- **La spinta** (`--push 0.7`): quella risposta si prende spostata di altri sette decimi verso la voce, cioè lungo la differenza fra la risposta con e senza l'esempio. Così non si tiene ferma la somiglianza vecchia ma una migliore, e quello che la guida costa a ogni uso si impara una volta.

**L'umore stava nel posto sbagliato** (26 dicembre). I pilot 2 e 3 tenevano meno emozione del primo: nel recitato 0,66 contro 0,76, sei errori standard. La causa sta nei 192 numeri che dicono chi parla (CAMPPlus). Dicono anche *come*: da soli, su persone mai viste, indovinano l'emozione nel 58 % dei casi (a caso 14 %) e la tecnica di canto nell'84 % (a caso 33 %). Il metodo pubblicato li calcola sulla registrazione che deve uscire, e così facevano i pilot 2 e 3. La rete impara allora a leggere lì umore e tecnica, e non ascolta più come lo fa l'esecutore. In uso quei numeri vengono dall'esempio, e portano l'umore dell'esempio.

- Nelle lezioni l'impronta viene ora solo da **altre** registrazioni della persona. Umore e tecnica restano da una parte sola: nelle parole e nell'altezza dell'esecutore.
- L'ancora chiede alla rete pubblicata come direbbe la frase, e la rete pubblicata cerca l'umore nell'impronta. Glielo si mette lì (`--moods 0.5`): all'impronta della persona voluta si aggiunge metà della differenza fra l'impronta dell'esecutore in questa frase e la sua di sempre. Tutta la differenza porta più emozione (+0,05) ma toglie somiglianza (−0,035); una parte scelta con la statistica (le direzioni che su persone mai viste sono di sicuro umore) non cambia niente.

In più la rete impara che cosa sono **le parole senza una voce** (7 % delle lezioni, né esempio né voce): la guida verso la voce si misura contro quella risposta, che la rete pubblicata non aveva mai imparato.

**La seconda domanda** (`--alike`, dal sesto pilot). A ogni punto della strada si può calcolare dove si arriverebbe andando dritti. Anche quello è uno spettrogramma, e deve avere l'impronta della registrazione vera: stessa persona, stesso umore, stessa tecnica. Vale tanto di più quanto più si è vicini alla fine. L'orecchio che la legge è lo stesso della rete (CAMPPlus); l'esame usa un altro giudice (ECAPA).

## 4. Lezioni con una verità vera

Le lezioni del punto 1 travestono la voce di uno e gli chiedono di tornare se stesso. Due altre dicono la verità su quello che si fa davvero.

**Coppie vere** (`Feeder.pair`, `--pairs`). La stessa frase, con la stessa emozione, detta da molti: diciotto frasi di Emozionalmente per sette emozioni (417 attori), le prime ventiquattro di VCTK, le tre canzoni che tutti i venti cantanti di VocalSet hanno cantato («Caro mio ben», «Dona nobis pacem», «Row, row»). In tutto 8.353 registrazioni di 547 persone. La rete riceve le parole *di un altro*, l'altezza e l'esempio della persona, e deve rifare la registrazione vera della persona.

I due non parlano alla stessa velocità. Le parole si posano le une sulle altre così (`along()`): per ogni ventesimo di secondo di lui si cerca il momento dell'altro, andando sempre avanti, di tre al massimo, con la minima distanza totale fra quello che Whisper sente. 10 ms a frase. Distanza media 0,15-0,35, contro 0,6-0,8 di una frase diversa. Dove i due non combaciano non si impara niente, e di queste lezioni si percorre solo la prima parte della strada: lì si decide chi parla, dopo si imparerebbero anche gli errori di tempo.

**Registrazioni rovinate** (`Feeder.spoil`, `--spoil`). Una registrazione buona passa per stanza, rumore, sovraccarico, pulizia eccessiva, telefono, chiamata, MP3 (`spoilt()`, con i codec veri di `damage.py`); la rete la sente rovinata e deve rifare quella buona. Metà delle volte è un restauro: esempio e parole vengono dalla stessa registrazione rovinata, nella bocca della persona. L'altra metà è una conversione da una sorgente scadente, con un esempio buono o cattivo.

Fino al 26 dicembre una rete sola faceva due mestieri, conversione e restauro. Non bastava: rifaceva la voce rovinata dalle sole parole, senza vedere la registrazione, e chi la provava sentiva una voce che sembrava mancare. Ora sono due reti gemelle, stessa forma e stessi pesi di partenza (punto 4 bis).

## 4 bis. La finestra

Whisper ha imparato a scrivere. Quanto è lunga una doppia, se in una b c'è voce, se prima di una t la bocca si chiude: lo indovina dalla parola, e nei suoi numeri si perde. La rete completa come nelle lingue che ha sentito di più, e l'italiano prende un accento. Allo stesso modo nessuno le dice quanto soffio c'è in una voce che canta, e le note escono troppo regolari ([risultati](../validation/results.md), punto 35).

**Per la conversione** (`--window`, `mouth.py`). Per ogni riga dello spettrogramma 51 numeri presi da chi parla: tre istantanee di 25 ms della forma dello spettro (16 coseni su 40 bande, tolte media e larghezza sue, quindi senza timbro né microfono) e tre numeri su quanto la voce si ripete da un periodo all'altro, in tre zone. Passano per una piccola rete (512 neuroni) il cui ultimo strato parte da zero: all'inizio non cambia niente. I suoi pesi imparano cinque volte più in fretta degli altri; in un settimo delle lezioni la finestra è chiusa, così la rete sa fare anche senza.

Il rischio era che dalla finestra passasse la voce di chi parla. Un giudice lineare, sessanta persone: dalla finestra nuda indovina chi è nell'85 % dei casi, con il travestimento delle lezioni nel 4 % (a caso 2 %).

**Si chiude dopo un terzo della strada** (`SHUT`), nelle lezioni e nell'uso. Che cosa si dice è deciso lì; lasciata aperta fino in fondo toglieva 0,03 di somiglianza.

**Provata e scartata: una seconda finestra sullo sforzo** (`--strain`, `--full`). Sette numeri per riga dicevano alla rete quanto chi parla spinge, e una domanda apposta le chiedeva di fare lo stesso. La diagnosi era sbagliata: la rete non appiattisce lo sforzo, è già più vicina a chi recita (0,67) di quanto lo siano fra loro due attori veri sulla stessa frase (0,59), e forzarla toglieva la persona ([risultati](../validation/results.md), punto 38). Il codice resta spento nel laboratorio; nel plug-in non c'è.

**L'ancora** chiedeva alla rete pubblicata come direbbe la frase, e le restava vicina: anche nell'accento. Una rete con la finestra ne segue solo l'andamento lento (21 righe per 5 bande). Provato a tenere anche ogni dettaglio delle vocali, perché restassero della persona voluta: stesse lezioni, stesso numero di passi, somiglianza 0,560 contro 0,572 (−3,4 errori) e lettere peggiori. Scartato: `--loose` è la regola giusta.

**Per il restauro** (`--mend`) la gemella vede nella finestra lo spettrogramma della registrazione rovinata, 128 numeri per riga, e solo quello: niente voce di altri, niente ancora. Impara a rifare quello che manca e a tenere quello che c'è. Chi parla glielo dice un'impronta guarita (`seedvc.healed`): i 192 numeri presi da una registrazione rovinata passano per una mappa lineare imparata in forma chiusa da 1.500 coppie, e tornano vicini alla persona (0,58 → 0,71; due registrazioni buone 0,78).

**L'orecchio curato** (`tools/heal_words.py`, 27 dicembre). Che cosa viene detto la gemella lo sa dai 768 numeri di Whisper small, e lui una registrazione rovinata la sente male: con le parole prese dalla registrazione buona la gemella non ne sbaglia quasi nessuna ([risultati](../validation/results.md), punto 45). Perciò una copia dell'ascoltatore impara a dare per il suono rovinato gli stessi numeri che l'originale dà per quello buono.

- **Lezioni**: mezzo minuto alla volta, due o tre registrazioni di persone diverse, ognuna con la sua sfortuna (la stessa delle lezioni della gemella). In due casi su cinque la fine resta vuota, come nell'uso. Quindici registrazioni su cento restano buone, perché non disimpari quelle.
- **Quanto è lontano**: la distanza si misura dopo il primo strato della guida, cioè in quello che la rete grande vede davvero delle parole (`Guide.into`), per la voce e per la gemella, e in tutti i 768 numeri. Conta la radice della distanza, così davanti a due suoni possibili sceglie invece di fare la media, e metà della distanza stessa, così le righe peggiori pesano di più.
- **Durata**: 35 minuti, 3.597 passi da quattro mezzi minuti, 4,2 GB. Su persone mai studiate la distanza scende da 0,359 a 0,204 (1 = lontano come dalla media di tutto), il decimo peggiore da 1,36 a 0,75. Sulle registrazioni buone si sposta di 0,04.

Lo usa solo la gemella: con chi recita lettere un po' meglio, ma toglieva un filo di emozione, perché chi impara a indovinare il numero giusto sta più vicino alla media. Una mappa lineare sugli stessi numeri, provata il 26 dicembre, toglieva il 17 % della distanza e non cambiava le lettere.

## 4 ter. L'orecchio che legge

`ML/tools/tell_words.py`, rete in `ML/zvista/told.py`. Il restauro sbaglia parole perché le sente male ([risultati](../validation/results.md), punto 45): qui l'orecchio impara ad ascoltare con il testo in mano. Parte dall'orecchio curato, che a ogni suo strato guadagna uno sguardo alle lettere vicine nel tempo (16,5 milioni di numeri nuovi; il primo giorno lo sguardo vale zero, quindi è l'orecchio di prima).

**Le lezioni.** Finestre di mezzo minuto, una lingua per finestra: metà italiano (letture, frasi recitate, canto), il resto inglese, canzoni e altre lingue. Whisper large scrive il testo della registrazione buona e di quella rovinata. Quattro casi, perché nell'uso capitano tutti:

| lezione | quante | il testo che riceve |
|---|---|---|
| sentito | 38 % | quello che Whisper large ha scritto **dalla registrazione rovinata**, errori compresi, con quanto era sicuro di ogni parola |
| corretto | 30 % | quello giusto, steso sulla registrazione rovinata: come se chi usa il plug-in l'avesse corretto |
| fresco | 27 % | quello giusto, con una rovina nuova ogni volta |
| niente | 5 % | nessun testo: un tratto in cui nessuno parla. Dove il testo manca del tutto lavora l'orecchio curato, che non ha mai imparato a leggere |

Così impara anche **quanto fidarsi**: di una parola sicura molto, di una dubbia poco, di una scritta a mano del tutto.

**Il voto.** Metà è la distanza dai numeri che l'orecchio originale dà per la registrazione buona, come nell'orecchio curato. L'altra metà: la parte di Whisper small che scrive, ferma, deve ritrovare in quei numeri le parole giuste. Pochi numeri sbagliati che cambiano una parola in un'altra costano poco nella prima metà e molto nella seconda.

**Quanto deve cambiare l'orecchio.** Quello che dicono le lettere serve tutto; quello che l'orecchio cambia di suo, in parte lo ha imparato a memoria. Alla fine si provano sulle persone mai studiate un quarto, metà, tre quarti e tutto il suo cambiamento, e si tiene la misura che porta i numeri più vicino a quelli della registrazione buona ([risultati](../validation/results.md), punto 49).

## 4 quater. Le reti dal vivo

**La rete a pezzi** (`ML/tools/teach_live.py`). Allieva di quella dei file: il maestro vede la frase intera, fa dodici passi e due o tre domande a ognuno; lei deve arrivare negli stessi punti con quattro passi, una domanda, e solo quello che dal vivo si sa. Il rumore di partenza è lo stesso, quindi non c'è niente da indovinare. Quattro lezioni su cinque hanno i pezzi del plug-in (24 e 12 righe), e in quelle le parole e le note sono quelle che **sente davvero** il motore dal vivo, errori compresi (`live.told`): così impara a non fidarsi di quello che lì si sente male. La meta resta quella del maestro, che ha sentito tutto.

**L'orecchio a pezzi** (`ML/tools/stream_ear.py`). Allievo di Whisper small: sente la voce come arriva, sette o quattordici valori alla volta e quattro o sei d'anticipo, ricorda dieci secondi, e deve dire quello che Whisper dice quando ha sentito tutto il mezzo minuto. Uno per le voci; uno per il restauro, che sente la registrazione rovinata e deve dire quello che si sentirebbe in quella buona.

## 5. Che cosa si ascolta

Raccolte libere, e dal 26 dicembre sera l'italiano cantato di GTSinger, per decisione del proprietario (licenza: [registro](../datasets/dataset_registry.md), ultimo punto). Persone di prova e di validazione mai usate per imparare.

| | lezioni | che cosa |
|---|---|---|
| LibriVox italiano | 30 % | 77 lettori, 21 ore |
| **canto italiano** (GTSinger) | 16 % | 3 professionisti, 4,8 ore di arie, romanze e poche canzoni, con sei tecniche; e gli stessi testi parlati. Prima del pilot 10 l'italiano cantato era 26 minuti di «Caro mio ben» |
| cantanti (`tools/free_singing.py`) | 14 % | 90 voci, 12,8 ore di canzoni e arie |
| VocalSet | 10 % | 12 professionisti, vocalizzi |
| Emozionalmente | 13 % | italiano recitato con sette emozioni; registrato con telefoni, quindi insegna solo che cosa si dice e chi lo dice, non come suona, e niente sopra i 4 kHz: i telefoni mangiano le consonanti |
| altre voci | 10 % | 651 persone, sedici lingue |
| VCTK | 7 % | inglese |

Il canto è circa metà delle lezioni, contando quelle fra due persone: chi ha provato a mescolare parlato e canto a metà ha trovato migliori tutti e due ([Everyone-Can-Sing](https://arxiv.org/pdf/2501.13870)). Dalle canzoni si tolgono le battute in cui la voce aspetta.

## 6. Tempi

RTX 2060 libera, 4,8 GB: 0,37 s le parti fisse di una lezione (parole, altezza, voce), 0,30 s ogni passata della rete. Ogni lezione si percorre tre volte, in tre momenti diversi.

**Se la scheda serve ad altro**, un file vuoto `pause` in `runs/<nome>` ferma tutto in pochi secondi; `python -m zvista.tune <nome> --on` riprende dallo stesso passo. Ogni venti minuti si salva comunque tutto (3 GB, buttati alla fine): un riavvio del computer costa al massimo venti minuti.

Si tiene la media degli ultimi mille passi circa. Quanto allontanarsi dalla base si può scegliere dopo, senza imparare di nuovo: `<nome>@0.5` nell'esame è metà strada.

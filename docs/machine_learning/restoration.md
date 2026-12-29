# Restauro della voce

> **Superato il 25 dicembre 2026.** Queste pagine descrivono il motore che *filtra* la voce, abbandonato dopo l'ascolto ([risultati](../validation/results.md), punto 19). Che cosa si fa ora: [come imparano le reti di oggi](tuning.md), [motore naturale](../architecture/natural_engine.md).

Codice: `ML/zvista/damage.py`, `restore.py`, `studio.py` (laboratorio); `Source/DSP/Neural/MenderNet.*`, `Source/DSP/Engine/Restorer.*`, `Source/DSP/Representation/PlainSpectrum.*` (plug-in). Prove: `Tests/Unit/MendingTests.cpp`, `ML/tests/check_mend.py` (C++ contro laboratorio), `ML/tests/e60_mended.py` (suono finito). Le fonti e le ricette lette altrove sono negli appunti di ricerca; qui c'è ciò che facciamo noi.

Rumore e riverbero restano a ZYGOTE REPAIR: qui si ridà alla voce ciò che microfono, compressori, codec e sovraccarico le hanno tolto.

## 1. Che cosa si ripara

La sintesi del plug-in parte dalla registrazione e ne cambia solo gli inviluppi. Quindi riparare vuol dire **trovare gli inviluppi che la voce aveva**. Se fossero noti, la sola ricoloritura riporterebbe colore, ovattamento e saturazione quasi del tutto (1,1 / 0,7 dB dalla registrazione buona, partendo da 2,1 / 2,6); sopra il taglio di un telefono non c'è niente da ricolorare e serve suono nuovo: parziali sulla fase che già corre, con le fasi minime di una gola di quella forma, e soffio ([representation.md](../mathematics/representation.md)).

```
analisi ──► rete di restauro ──► regole ──► Listener ──► Core ──► sintesi
               che cosa manca,    quanto crederle
               quanto ne è sicura
```

Tutto ciò che viene dopo (parole, esecuzione, conversione) sente la voce restaurata, non la registrazione. Restauro e cambio di voce sono in serie e ognuno ha il suo interruttore.

## 2. La rete

Stessi blocchi del Listener, d = 304, 8 blocchi, 5 M di pesi. Ritardo aggiunto: 0 in Live, 35 ms in Balanced, 116 ms in High, solo con il restauro acceso.

**Entra** il fotogramma (244 numeri, come al Listener) e un'**immagine lenta del danno**: media e dispersione di parziali e soffio negli ultimi 3 secondi, pesate sui fotogrammi forti. Un telefono si riconosce da ciò che non c'è mai.

**Esce** una correzione in decibel per 160 bande, volume compreso, e per ognuna quanto si aspetta di sbagliare (logaritmo della varianza). Chi non manca di niente resta com'è: la correzione parte da zero.

**Si misura** su sei cose, tutte in decibel e solo dove si sente:

| Termine | Peso | A che serve |
|---|---|---|
| forma di ogni fotogramma | 1 | il colore |
| variazioni da un fotogramma all'altro | 0,5 | il movimento |
| volume di ogni fotogramma rispetto a quelli forti | 0,5 | le consonanti perse tornano su; che cosa ha fatto un altro guadagno non si può sapere, quindi non si chiede |
| suono dove c'era silenzio | 0,5 | non si inventa nelle pause |
| verosimiglianza del proprio errore, senza toccare la risposta | 0,1 | sapere quanto è sicura |

Nessun avversario e nessun generatore: per reti piccole e causali non rendono, e cambiano le parole.

## 3. I danni

Fuori dalla rete, una volta sola (`damage.py`, 69 ore, gli stessi posti delle cache): sovraccarico, pochi bit, compressore, gate, pulizia eccessiva, ricampionamenti, telefono (G.711, AMR, GSM, G.726, AMR-WB), chiamata (Opus, G.722, SBC), file compressi (MP3, AAC, Vorbis, WMA), pacchetti persi. Un codec ritarda: ogni registrazione viene rimessa al suo posto per correlazione, e scartata se non si riconosce più. Il 13 % resta intatto.

Sulla scheda, ogni volta diversi: colore del microfono e bordi di banda (somme di decibel sugli inviluppi), un colore da studio uguale per rovinato e buono, un fruscio che appartiene alla registrazione e che deve restare.

## 4. Le regole, in forma chiusa

**Manopola Faithful / Clean, prima metà: due testimoni.** La registrazione dice x, la rete dice x + d con varianza v. Quanto credere alla registrazione lo decide la manopola a, con una varianza t:

$$y = x + \frac{t}{t+v}\,d,\qquad t = 12\ \mathrm{dB}^2\cdot\frac{2a}{1-2a}$$

A 0 non cambia nulla, a metà si crede alla rete. Nel mezzo le bande in cui è sicura si muovono prima.

**Nessun cambiamento senza prova.** In una banda sana la rete indovina attorno a zero, e quel tirare a indovinare è rumore. Una richiesta passa quindi solo per la parte che supera ciò che la rete stessa dice di poter sbagliare. Media m e varianza s delle richieste negli ultimi 3 secondi, V la varianza che dichiara:

$$d' = \frac{m^2}{m^2+V/10}\,m+\frac{s}{s+V}\,(d-m)$$

Un colore costante si dimostra prima di un movimento, perché in tre secondi il suo errore si media su una decina di suoni. Dove la registrazione non ha niente la regola tace: lì non c'è nulla da proteggere. Verso l'estremo «Clean» la prova si chiede sempre meno. Con una rete allenata 3 minuti la regola ha tolto metà dei danni alle voci sane (0,74 → 0,34 dB nei bassi, 1,54 → 1,03 negli acuti) e ha migliorato **ogni** danno, non solo quelli.

**Seconda metà: ridare il movimento.** Il valore più probabile si muove meno della voce, e si sa di quanto: per la legge della varianza totale la varianza vera è quella delle risposte più quella che la rete non poteva sapere. Il trasporto più corto fra due campane con lo stesso centro è

$$y' = m + \sqrt{1+\frac{v}{s}}\;(y-m)$$

con m ed s media e varianza della risposta negli ultimi 3 secondi, e il fattore al massimo 2. È lo stesso principio della [conversione](../mathematics/transport.md), ma qui la matrice la dà la rete stessa, banda per banda e istante per istante: non serve sapere di che danno si tratta.

**Missing Bands.** Livello di ciò che è fatto da capo (dove si chiedono oltre 24-36 dB in più di quanto c'è).

**Same Person.** La voce scelta è la persona della registrazione. Allora per ogni banda ci sono due testimoni della stessa voce: ciò che resta della registrazione, con la varianza della rete, e come quella persona dice quel suono altrove, con l'errore misurato dell'operatore (50 dB² parziali, 100 dB² soffio). Si pesano con l'inverso delle varianze: dove la registrazione è buona resta lei, dove non c'è niente parla il riferimento. L'altezza non si tocca.

**Enhance, senza rete.** Il colore medio della registrazione (vocali e consonanti separate) contro quello medio di 233 voci di cinque studi, alla stessa altezza e per parlato o canto (`studio.py`). Buone registrazioni di persone diverse differiscono fra loro di 4-5 dB: solo ciò che va oltre 0,7 volte quella dispersione è un difetto. Al massimo 9 dB, mezza ottava di finezza, mai dove non c'è suono. In più: bande che sporgono oltre il 95 % dei fotogrammi di uno studio vengono trattenute, forte e piano si avvicinano di un terzo.

I fotogrammi forti restano nel complesso forti com'erano.

## 5. Terzo spettro

Il Listener guarda anche uno spettro a finestra fissa. Una voce restaurata non l'ha mai avuto: si ricava dagli altri due (parziali contate una per una sotto i 2,5 kHz, larghezza della finestra compresa) e si applica solo la differenza a quello misurato. Dove non si ripara niente resta quello misurato.

## 6. Risultati

Vedi [results.md](../validation/results.md).

# Addestramento

> **Superato il 25 dicembre 2026.** Queste pagine descrivono il motore che *filtra* la voce, abbandonato dopo l'ascolto ([risultati](../validation/results.md), punto 19). Che cosa si fa ora: [come imparano le reti di oggi](tuning.md), [motore naturale](../architecture/natural_engine.md).

Regola del proprietario: **l'addestramento vero parte solo su suo ordine.** Prima si correggono tutti i difetti noti, poi un giro di controlli e un solo pilota.

## 1. Comandi (dentro `ML/`)

Le reti da distribuire si allenano **una per sessione**, con un programma che sa che cosa serve a ciascuna e quanto dura:

```
python -m zvista.session                     # il piano: passi, durata misurata, che cosa serve prima, che cosa è pronto
python -m zvista.session --time              # misura ogni rete su questa scheda, libera
python -m zvista.session listener-high --go  # UNA rete, con tutto ciò che le appartiene, fino al file .zvn in Models/
```

Una sessione interrotta (corrente, aggiornamento, un altro programma che vuole la scheda) riprende da dove era con lo stesso comando: lo stato si salva ogni cinque minuti.

I pezzi, per le prove:

```
python -m zvista.prepare                                                    # cache dei dati (una volta, circa un'ora)
python -m zvista.damage <archivi>                                           # gemelli danneggiati per il restauro (una volta, circa un'ora)
python -m zvista.studio                                                     # il colore medio di uno studio, 15 s
python -m tests.test_lab                                                    # risposte note, un minuto
python -m tests.preflight 170                                               # un batch a memoria, precisione, ripresa, memoria, velocità
python -m tests.trial <nome> [argomenti di zvista.train]                    # confronto fra idee: 2.200 passi e voto
python -m zvista.hear <cartella dei .zvn> 2                                 # conversioni del motore vero davanti ai giudici
python -m tests.e60_mended <cartella dei .zvn> nome="impostazioni"          # restauro del motore vero su dieci danni
```

## 2. Che cosa si impara

**Listener** (d = 320, 10 blocchi, 6,4 M). Bersaglio: 256 componenti principali sbiancate dello strato 12 di HuBERT base, con media e ampiezza di ogni parlante riportate a quelle del suo archivio e della sua lingua: ciò che una persona aggiunge a ogni suono non è ciò che dice. Ingresso: l'analisi del plug-in. Mentre impara, la voce che sente viene stirata sull'asse delle frequenze (±13 %), filtrata (cinque nodi, ±9 dB), coperta di rumore, tagliata in banda; le parole da riportare restano quelle vere.

*Travestimento.* Stirare una voce non la fa diventare un'altra. Ogni pezzo si sente quindi due volte: com'è, e **dal corpo di un'altra di 699 voci**, fatta dal nostro stesso motore (Core, operatore, trasporto) direttamente sulla scheda, senza generare suono (`disguise.py`). Dal travestimento la rete deve riferire le parole del maestro; dalla voce com'è, solo ciò che si trovava anche nel travestimento. Ciò che solo la voce vera poteva dire è chi parla. Spiega il 60 % di HuBERT sia al naturale sia travestita, e porta la somiglianza finale da 0,676 a 0,711.

**Core** (d = 256, 8 blocchi, 160 caratteristiche, 4,8 M). Ogni passo:

- 16 voci diverse; per ognuna un riferimento lungo da 1,2 a 14 s (uguale per tutto il passo: niente calcolo su zeri) e **tre** frasi da dire. Il riferimento è la parte cara: serve a tre risposte.
- Dalla voce si ricava l'operatore in forma chiusa, dentro il grafo del gradiente.
- Dove esistono, il 70 % delle frasi viene da un'altra persona che ha detto o cantato le stesse parole; la risposta giusta è ciò che il bersaglio ha fatto davvero, allineato nel tempo (14.661 coppie). Le frasi uguali di due cantanti della stessa canzone si trovano a orecchio: costo di allineamento 0,3-0,6 contro 0,7-1 di tutte le altre. La coppia si guarda nel tempo del **bersaglio**: i suoi movimenti restano veri, si piega il tempo di chi chiede. Per le altre il Listener ha sentito la frase **da un altro corpo e un altro microfono**: se lasciasse passare qualcosa della voce, il Core non deve poterlo copiare.
- Perdita: errore in dB dove si sente (soglia, mascheramento), errore delle variazioni fra frame, errore della sola mappa comune, contrasto fra voci. Le variazioni si confrontano anche nelle coppie, perché stanno nel tempo del bersaglio.
- Un cantante viene conosciuto tre volte su dieci solo da ciò che **dice**: chi dà un riferimento parlato deve poter cantare.
- Nessun avversario. La rete dice medie, problema facile e stabile; la vita la dà il trasporto, misurato alla fine su 49 lettori mai sentiti ([transport.md](../mathematics/transport.md)).
- Il vettore della voce passa per una normalizzazione sul gruppo: senza, per molto tempo tutte le voci hanno quasi lo stesso vettore.

**Restauratore** (d = 304, 8 blocchi, 4,7 M): [restoration.md](restoration.md).

**Prima High, poi le altre due.** Balanced e Live sono le stesse reti con meno pazienza. Invece di ripartire da zero prendono i pesi di High: ogni filtro nel tempo tiene le sue prese al loro posto, e ciò che voleva sentire più tardi lo prende dall'ultimo fotogramma che gli resta (`net.shortened`). Su un suono fermo la rete accorciata dice esattamente ciò che diceva quella lunga. Listener Live, varianza del maestro spiegata su voci mai sentite:

| passi | da zero | da High |
|---|---|---|
| 500 | 40 % | 51 % |
| 1.000 | 45,4 % | **53,1 %** |

(Passi ortogonali per le matrici dei blocchi, come nel Core: da soli valgono 3 punti a parità di passi.)

## 3. Dati

`docs/datasets/dataset_registry.md`. 69 ore, 30.733 registrazioni, 814 voci adulte, di cui 40 cantanti. Parlato e canto pesano uguale: metà delle voci di ogni passo canta. Divisione per voce con un hash del nome: circa 86 % addestramento, 6 % validazione, 8 % prova. PTDB-TUG e vocadito non entrano mai: servono solo per le cifre finali.

## 4. Velocità

Scheda RTX 2060, 6 GB, mezza precisione. Misure del 24 dicembre 2026 dopo le correzioni:

| | Passo | Lavoro per passo | Memoria |
|---|---|---|---|
| Listener | circa 100 ms | 40 brani di 4,2 s | 1,5 GB |
| Core | 137-145 ms | 16 riferimenti e 48 frasi | 2,8 GB |

La prima versione faceva 24 frasi in 288 ms. Il merito è di quattro cose: un riferimento serve a tre frasi, tutti i riferimenti di un passo sono lunghi uguali, la normalizzazione non tiene copie a precisione piena, non c'è più un critico.

Ciò che si ricava una volta per tutte (norme delle voci, esecuzione) resta accanto alle cache: un addestramento comincia dopo un secondo invece che dopo 1-4 minuti.

I numeri del disco diventano decibel sulla scheda e non sul processore, e ogni frase si legge in un pezzo solo invece che a pagine di memoria. Con altre sessioni che occupano dieci core un batch costa 61 ms invece di 245: la durata di un addestramento non dipende più da chi altro lavora sul computer, finché la scheda video è libera.

## 5. Giudici

| Giudice | Che cosa misura | Indipendenza |
|---|---|---|
| `judge.Exam` | distanza degli inviluppi dal vero bersaglio e dalla sorgente, dispersione | voci mai viste |
| `ears` «inside» | somiglianza di voce da uno strato basso di HuBERT, analisi discriminante in forma chiusa | nessun gradiente in comune con le reti |
| `ears` «outside» | la stessa cosa da coefficienti cepstrali | nessuna rete |
| `ears.words` | quanto cambia ciò che si capisce | HuBERT, strato 12 |
| `ears.Pitch` | altezza e sonorità con un secondo stimatore | SwiftF0 |

Confronti obbligatori in ogni tabella: nessuna conversione, spostamento medio, operatore senza rete.

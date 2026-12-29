# Risultati misurati

Ogni numero viene da un programma del progetto, su voci che nessuna rete ha sentito in addestramento. Accanto c'è il comando. Le righe segnate «pilota» usano reti addestrate pochi minuti per provare la catena: non sono reti da distribuire.

## 1. Integrità

| Prova | Risultato | Dove |
|---|---|---|
| Nessuna conversione, 22 registrazioni vere | errore −128…−137 dB | `ML/tests/e4_direct.py` |
| Passaggio senza rete a 32, 44,1, 48, 192 kHz, note da 76 a 150 Hz, tre qualità | errore massimo sotto 3·10⁻⁵ | test `[review][pipeline]` |
| Blocchi di 1, 17, 64, 512, 1000 campioni | uscita identica bit per bit | test `[pipeline]` |
| Allocazioni nel callback, anche cambiando voce e qualità | 0 | test `[rt]` |
| Secondo avvio | identico al primo | test `[review][engine]` |
| Plug-in contro laboratorio, conversione intera con memoria, accento e trasporto nel tempo | mediana 0,007 dB, 99,9 % entro 0,37 dB, peggiore 1,3 dB in un fotogramma quasi muto | `ML/tests/check_clone.py` |
| Plug-in contro laboratorio, restauro | correzione entro 0,0001 dB | `ML/tests/check_mend.py` |
| Grafi delle reti altrui contro PyTorch | 3·10⁻⁶ BigVGAN, 5·10⁻⁷ RMVPE, 8·10⁻⁵ HuBERT | `ML/tests/check_large.py` |

## 2. Risonanze nuove

Voce sintetica passata per due gole diverse. Con l'inviluppo della seconda la prima deve diventare la seconda, onda per onda. Con la fase minima l'errore sta sotto −12 dB a 90, 140 e 220 Hz (test «A new resonance rings after the pulse, not before it»).

## 3. Riconoscere canto e parlato

Prima taratura, solo su vocalizzi; quella in uso è nella parte 11. Quota di tempo giudicata male dopo i primi due secondi di voce:

| Materiale | Prima versione | 24 dicembre |
|---|---|---|
| Canto (VocalSet, 20 voci) | quasi sempre parlato: la quota di note tenute vale 0,37 in media contro una soglia di 0,62 | 0,4-0,8 % |
| VCTK | - | 0,1-0,2 % |
| LibriVox | - | 0,0-0,1 % |
| TSP | - | 0,0 % |

## 4. I giudici di identità

Due verificatori in forma chiusa, pezzi di 5 s, confronti solo dentro lo stesso archivio (stesso microfono). Errore a tassi uguali:

| Verificatore | Validazione (51 voci) | Prova (61 voci) |
|---|---|---|
| «inside», strato 5 di HuBERT | 6,0 % | 7,5 % |
| «outside», coefficienti cepstrali | 8,3 % | 8,7 % |

Sono giudici modesti: bastano per dire se una conversione va verso la voce giusta, non per certificare un'identità. Un verificatore pubblico (ECAPA o simile) va aggiunto quando il proprietario approva lo scaricamento.

## 5. Contenuto livellato per parlante

Operatore senza rete, 30 s di riferimento, conversioni fra voci mai viste:

| Contenuto | voce propria | da A verso B | distanza da A |
|---|---|---|---|
| HuBERT com'è | 4,96 / 5,79 dB | 7,31 / 9,02 | 7,62 |
| HuBERT livellato | 4,98 / 5,79 dB | 7,26 / 8,97 | 7,77 |
| spostamento medio | 4,81 / 4,38 dB | 9,39 / 10,82 | 7,89 |

Guadagno piccolo e gratuito. (Misurato prima della correzione della soglia del rumore: i valori del rumore non si confrontano con quelli successivi.)

## 6. Che cosa ha trovato la revisione indipendente

Due revisori hanno letto e provato il codice prima del pilota. Difetti confermati e corretti, ognuno con un test:

| Difetto | Effetto |
|---|---|
| Bande «mancanti» viste dove non mancavano | 72 % del canto senza operatore sopra 1,3-1,6 kHz |
| Soglia del rumore 25 dB troppo alta | soffio aggiunto fino a 13,7 dB negli acuti |
| Critico addestrato su frasi deformate | avrebbe imparato a chiedere gli errori di allineamento |
| Rumore del Listener contato sugli zeri | 18 dB troppo forte nel 23 % degli esempi |
| Posizioni a 32 bit | blocco del thread audio dopo 12,4 ore a 48 kHz |
| Pesi a 32 bit | attese della memoria: 130 microsecondi per blocco invece di 15 |
| Vibrato «0 %» | ne restava dal 26 al 48 % |
| Cambio di qualità e seconda corsia | clic |

## 7. Pilota del 24 dicembre 2026

Otto minuti per rete, pesi da buttare. Voci mai viste, 30 s di riferimento. Errore degli inviluppi armonici / del rumore in dB, conversione da A a B misurata su frasi che le due persone hanno detto davvero:

| Sistema | voce propria | da A verso B | distanza da A |
|---|---|---|---|
| nessuna conversione | - | 9,97 / 11,79 | 0 |
| spostamento medio | 4,15 / 4,22 | 9,06 / 11,04 | 7,46 |
| operatore senza rete | 4,79 / 5,78 | 7,52 / 8,73 | 7,26 |
| rete, AdamW | 3,98 / 4,70 | 5,77 / 7,22 | 8,24 |
| rete, passi ortogonali (Muon) | 3,91 / 4,62 | 5,72 / 7,07 | 8,24 |

- Il Listener spiega il 67,6 % della varianza di HuBERT (60,0 dopo 2 minuti, 65,2 dopo 4, 67,0 dopo 6).
- L'operatore ricavato dal riferimento vale 0,3-0,45 dB sulla voce propria, solo 0,1 dB nelle conversioni. Da 10 a 90 s di riferimento la conversione non migliora (5,86 → 5,79).
- Pesi a un byte: il contenuto cambia del 2,3 %, le caratteristiche dello 0,4 %.

**Suono finito, motore del plug-in, due verificatori** (0 = due persone, 1 = la stessa; dentro / fuori):

| | verso il bersaglio | il bersaglio stesso | verso la sorgente | pitch |
|---|---|---|---|---|
| Parlato, 24 conversioni | 0,42 / 0,94 | 1,17 / 1,30 | 0,87 / 0,67 | 5,7 cent, 0,2 % oltre 50 |
| Canto, 12 conversioni fra due sole voci | 0,53 / 0,90 | 0,64 / 0,95 | −0,08 / −0,12 | 3,9 cent, 0 % |

Nel parlato il criterio della 0.1 (media sopra 0,5 per ciascun verificatore) **non è raggiunto**.

## 8. Che cosa limita la somiglianza

Stesse 24 conversioni, senza addestrare nulla (`ML/tests/e9_leak.py`, `e10_revoice.py`):

| | verso il bersaglio | verso la sorgente |
|---|---|---|
| impostazioni iniziali | 0,42 / 0,94 | 0,87 / 0,67 |
| tutto verso il bersaglio (texture, articolazione, respiro, registro, calma a 0) | 0,50 / 0,94 | 0,67 / 0,47 |
| lo stesso, ripassato da BigVGAN | 0,54 / 0,96 | 0,66 / 0,46 |
| ridotto a pitch e inviluppi, ricostruito, BigVGAN | 0,46 / 0,94 | 0,43 / 0,41 |

Frasi **vere** del bersaglio sulla stessa strada (`ML/tests/e11_oracle.py`):

| | verso il bersaglio |
|---|---|
| come registrate | 1,20 / 1,33 |
| BigVGAN | 1,19 / 1,32 |
| pitch e inviluppi, ricostruite | 0,91 / 1,22 |
| pitch e inviluppi con la melodia di un altro | 0,83 / 1,20 |
| inviluppi ammorbiditi su 60 ms | 0,51 / 0,55 |

Conclusione: il vocoder non perde identità, la descrizione ne conserva circa tre quarti, la melodia conta poco. A perderla sono le **risposte troppo medie** della rete centrale. Un vocoder grande da solo non lo risolve.

La spiegazione era giusta a metà: la parte 9 misura il massimo raggiungibile e la causa con più precisione.

## 9. Quanto si può arrivare vicino (25 dicembre)

**Due esecuzioni della stessa frase dello stesso cantante distano 6,41 / 6,62 dB** dopo l'allineamento; parole diverse della stessa presa 12,05 / 14,37 (`ML/tests/e18_repeat.py`, 34 coppie di GTSinger). La rete sta a 5,7 dB dalla verità: in media sbaglia meno di una ripetizione vera. L'errore in dB non può più guidare da solo.

Banco di prova: coppie di lettori mai visti che dicono le stesse due frasi, 30 s di riferimento, tutto ricostruito da pitch e inviluppi. Somiglianza al bersaglio, «inside» / «outside»:

| 16 coppie, con BigVGAN (`e17_ceiling.py`) | verso il bersaglio |
|---|---|
| le frasi del bersaglio | 1,02 / 1,21 |
| **i suoni del bersaglio nel tempo e nella melodia della sorgente: il massimo** | **0,78 / 1,14** |
| rete, parole del bersaglio | 0,72 / 0,84 |
| rete, parole della sorgente | 0,65 / 0,70 |
| la sorgente al pitch del bersaglio | 0,15 / 0,24 |

Il ritmo e l'intonazione di chi esegue costano da soli un quarto della somiglianza: 1 non è raggiungibile, e il criterio 0,65 scritto nel piano equivale a quattro quinti del massimo.

## 10. Il trasporto

Formula e prove scartate in [transport.md](../mathematics/transport.md). 24 coppie, sintesi diretta, nessun addestramento in più (`e24`, `e25`, `e29`):

| | parlato | canto (16 coppie) | errore, parlato |
|---|---|---|---|
| la media, com'è | 0,60 / 0,72 | 0,59 / 0,74 | 5,96 dB |
| **con il trasporto** | **0,67 / 1,01** | **0,66 / 0,72** | 6,49 dB |
| il massimo | 0,71 / 1,16 | 0,71 / 0,75 | 0 |

Le parole capite non cambiano (0,33 prima e dopo).

**Suono finito, motore del plug-in, valori di partenza** (`zvista.hear`, 24 conversioni di parlato):

| | verso il bersaglio | verso la sorgente |
|---|---|---|
| pilota del 24 dicembre | 0,41 / 0,85 | 0,90 / 0,66 |
| trasporto | 0,49 / 0,99 | 0,86 / 0,69 |
| trasporto, Articulation 0, Consistency 20, Breath 30 (i nuovi valori di partenza) | **0,56 / 1,00** | 0,76 / 0,56 |

Il criterio del piano, «inside» 0,65 sul suono finito, **non è raggiunto** (0,56). Sul banco, dove il massimo si conosce, si è a 0,67 su 0,71.

Plug-in contro laboratorio con un trasporto casuale, catena intera: mediana 0,004 dB, peggiore 0,036 dB (`check_clone.py`).

## 11. Canzoni vere

Il riconoscitore di canto e parlato era stato tarato su vocalizzi. Sulle canzoni di GTSinger:

| | prima | adesso |
|---|---|---|
| tempo giudicato male dopo 2 s di voce | 12,7 % | 1,0 % |
| tempo in cui la tonalità può andare persa | 78 % dei primi 2 s, poi 12,7 % | 0,7 % |
| VCTK, LibriVox, AISHELL-3, TSP giudicati canto | 0-0,5 % | 0-1,2 % |

Voci di validazione e prova (`e36_material_fit.py`). Nel suono finito i frame oltre 50 cent dalla tonalità scendono dal 10 % allo 0,1 %. Versi recitati dai cantanti vengono presi per canto un quarto delle volte: conseguenza, la tonalità resta.

## 12. Secondo pilota

2.200 passi con le canzoni fra i dati, senza critico, stesse domande per i due (53 voci, `e34_compare.py`):

| | voce propria | parlato da A verso B | canto da A verso B |
|---|---|---|---|
| primo pilota | 3,96 / 4,69 | 5,49 / 6,98 | 6,96 / 7,82 |
| secondo pilota | 4,02 / 4,78 | 5,65 / 7,13 | 6,82 / 7,72 |

Con così pochi passi i dati nuovi spostano soltanto il peso dal parlato al canto. Somiglianza uguale entro 0,02.

Il guadagno sta altrove: in chi canta partendo da un riferimento **parlato**, il caso più comune per chi usa il plug-in. Tre cantanti mai sentiti, 48 frasi di canzoni, 30 s di riferimento (`e37_speaks_sings.py`):

| conosciuto da | primo pilota | secondo pilota |
|---|---|---|
| canzoni | 4,95 / 5,21 | 4,68 / 5,08 |
| **parlato** | 6,24 / 5,97 | **5,43 / 5,72** |
| tutti e due | 5,10 / 5,30 | 4,74 / 5,14 |

Con HuBERT originale al posto del Listener la stessa rete non migliora (parlato da A verso B 5,66 contro 5,65; `e38_hearing.py`): a questo punto non è l'ascolto a frenare.

## 13. Quanto vale il tempo di addestramento

La stessa rete per tre durate, ciascuna con il proprio ciclo completo (`zvista.train --steps`). Minuti a scheda libera, 145 ms a passo:

| passi | minuti | voce propria | parlato da A verso B | canto da A verso B | canto da riferimento parlato | somiglianza, parlato finito |
|---|---|---|---|---|---|---|
| 1.100 | 2,7 | 4,18 / 4,92 | 5,88 / 7,42 | 7,21 / 8,27 | - | 0,52 / 1,03 |
| 2.200 | 5,3 | 4,02 / 4,78 | 5,65 / 7,13 | 6,82 / 7,72 | 5,43 / 5,72 | 0,55 / 1,01 |
| 4.400 | 10,6 | 3,80 / 4,51 | 5,41 / 6,88 | 6,61 / 7,34 | **4,79 / 5,31** | 0,53 / 0,98 |

- Ogni raddoppio toglie ancora 0,2 dB senza rallentare: la rete non è vicina al suo limite.
- **I due giudici di somiglianza non se ne accorgono**: le differenze stanno dentro l'errore di misura (circa 0,05 con 24 conversioni). Sul banco si è già a 0,67 su 0,71. Non si può quindi promettere che un addestramento lungo suoni più simile: si può promettere che sbaglia meno, soprattutto quando si canta partendo da un riferimento parlato.
- Serve un giudice esterno, più fine e di altra origine, prima di decidere quanto addestrare; e l'ascolto del proprietario.
- Il trasporto misurato è lo stesso alle tre durate (guadagno massimo 2,27, 2,28, 2,33).

## 14. Un giudice esterno (25 dicembre)

ECAPA-TDNN di SpeechBrain, addestrato da altri su altre voci (coseno grezzo). Errore a tassi uguali sulle nostre voci mai viste: 1,4 % (validazione), 2,4 % (prova); sui vocalizzi cantati 28-37 %, quindi lì non vale. Da qui in avanti è lui a decidere per il parlato.

Scala, su 24 coppie di lettori che dicono le stesse due frasi:

| | verso il bersaglio |
|---|---|
| frasi vere del bersaglio | 0,904 |
| le stesse registrazioni passate da BigVGAN | 0,858 (vere: 0,861) |
| rifatte da pitch e inviluppi | 0,776 |
| con la melodia di un altro | 0,671 |
| **suoni veri del bersaglio nel tempo della sorgente: il massimo** | **0,746-0,749** |
| sorgente non convertita (`hear`) | 0,13 |

## 15. Dalla media alla voce, tutto in forma chiusa

Stesso banco, stesso Core da 2.200 passi. Nessun addestramento fra una riga e l'altra:

| | ECAPA |
|---|---|
| operatore, com'è | 0,475 |
| + trasporto sulle bande | 0,608 |
| + memoria dei singoli suoni | 0,660 |
| + trasporto nel tempo (filtro causale, 4 prese) | 0,679 |
| Listener nuovo, che riferisce le stesse parole anche quando le sente da un altro corpo | 0,711 |
| + accento | **0,729** |
| il massimo | 0,746-0,749 |

Canto, «inside» / «outside» / ECAPA (16 coppie): 0,68 / 0,71 / 0,564 prima, 0,73 / 0,79 / 0,577 dopo; suoni veri 0,70 / 0,76 / 0,496.

**Suono finito, motore del plug-in** (`tests.e44_engine`, 24 conversioni): 0,533 → 0,595 (memoria, movimento) → 0,616 (Consistency a 0) → 0,637 (Listener nuovo) → **0,667** (accento). Verso la sorgente 0,24.

Idee provate e scartate, con le stesse domande: generatori addestrati con energy score o flow matching (0,50-0,55: dettaglio casuale di nessuno), perdita sulla grana dei coseni (0,676-0,684, uguale), memoria mediata senza il proprio trasporto, addestramento più lungo.

## 16. Motore grande

Numeri e conclusione in [large_engine.md](../architecture/large_engine.md): con la superficie 0,744 su 0,758. Un primo giro di questa prova aveva dato il risultato opposto, perché i pezzi di LibriVox venivano letti dall'inizio del capitolo invece che dal loro posto. Lo stesso errore stava nei gemelli danneggiati del restauro: ora ogni costruzione controlla che le registrazioni intatte tornino uguali (0,19 dB, l'arrotondamento).

## 17. Restauro, pilota (25 dicembre)

Una rete High da 5.000 passi, 12,6 minuti, 57 ore di registrazioni danneggiate di cui un quarto LibriVox in 17 lingue, italiano compreso. Da buttare: serve a provare la catena.

**Suono finito, motore del plug-in** (`tests.e60_mended`): 60 registrazioni di 6 s, metà parlate e metà cantate, voci mai sentite, un danno alla volta. Distanza dagli spettri veri sotto e sopra 3,8 kHz (dB), voce (coseno ECAPA con l'originale), parole (distanza di HuBERT, 0 = uguali):

| Danno | come arriva | Faithful / Clean a 50 | + Same Person |
|---|---|---|---|
| nessuno | 0 / 0 / 1,00 / 0 | 0,29 / 0,53 / 1,00 / 0,03 | 0,55 / 1,20 / 0,99 / 0,06 |
| colore e bordi | 3,07 / 11,76 / 0,82 / 0,33 | 2,14 / 6,54 / 0,87 / 0,28 | 2,16 / 5,23 / 0,91 / 0,26 |
| sovraccarico | 1,87 / 1,67 / 0,92 / 0,23 | 1,91 / 2,00 / 0,91 / 0,22 | 2,03 / 2,25 / 0,92 / 0,22 |
| compressore | 3,26 / 2,67 / 0,93 / 0,20 | 2,83 / 2,52 / 0,95 / 0,18 | 2,95 / 2,75 / 0,94 / 0,18 |
| gate | 1,65 / 1,44 / 0,99 / 0,10 | 1,70 / 1,90 / 0,99 / 0,10 | 1,85 / 2,21 / 0,98 / 0,11 |
| pulizia eccessiva | 6,17 / 8,85 / 0,57 / 0,59 | 5,59 / 6,90 / 0,62 / 0,56 | 5,47 / 5,76 / **0,73** / 0,55 |
| ricampionamento | 0,38 / 5,00 / 0,97 / 0,07 | 0,76 / 4,02 / 0,95 / 0,09 | 1,02 / 3,57 / 0,96 / 0,11 |
| telefono | 3,68 / 14,35 / 0,70 / 0,35 | 3,51 / 6,92 / 0,76 / 0,32 | 3,56 / **5,56** / **0,80** / 0,32 |
| chiamata | 3,94 / 7,76 / 0,80 / 0,36 | 3,50 / 4,55 / 0,84 / 0,32 | 3,49 / 4,19 / 0,88 / 0,33 |
| file compressi | 1,68 / 2,87 / 0,98 / 0,10 | 1,79 / 2,95 / 0,97 / 0,11 | 1,95 / 2,92 / 0,96 / 0,12 |
| **media dei nove danni** | 2,86 / 6,26 / 0,85 / 0,26 | **2,64 / 4,26 / 0,87 / 0,24** | 2,72 / **3,83** / **0,90** / 0,25 |

- In media meglio dell'ingresso in tutte e quattro le misure, con dodici minuti di addestramento.
- **Dove il danno è leggero** (sovraccarico, gate, MP3 buoni) la rete toglie quanto aggiunge, o aggiunge 0,1-0,5 dB: è il primo punto da guardare dopo l'addestramento vero. Per questi casi la manopola va tenuta bassa.
- La propria voce come secondo testimone vale più di tutto dove manca molto, e costa qualcosa dove non manca niente.
- A 100 il suono è più mosso ma più lontano dal vero (2,81 / 4,52): è il prezzo dichiarato di quell'estremo.
- La rete sa quanto sbaglia: errore dichiarato 4,4-6,3 dB, vero 4,1-6,0; nelle bande perse 7,8-9,7 contro 7,7-10,8.
- Bande perse: errore sugli inviluppi da 28-32 dB a 8-11.

Confronti fra varianti, 1.500 passi: aggiungere alla perdita le parole sentite dal Listener avvicina le parole del 3-4 % in ogni danno senza costare decibel; una volta ogni tre passi basta. La regola «nessun cambiamento senza prova» ([restoration.md](../machine_learning/restoration.md)) porta la media da 3,06 / 4,91 a 2,88 / 4,68 con la stessa rete.

## 18. Meno pazienza, meno ore

Listener Live dopo 1.000 passi, varianza del maestro spiegata su voci mai sentite:

| | AdamW | passi ortogonali (`muon.py`) |
|---|---|---|
| da zero | 42,2 % | 45,4 % |
| dalla rete High accorciata (`net.shortened`) | 52,2 % | **53,1 %** |

Da zero con AdamW e quattro volte i passi (4.000): 53,8 %. Un quarto dei passi arriva quindi a meno di un punto da un addestramento intero; Balanced e Live ne ricevono un terzo.

Chiedere al Core, mentre impara, le parole già con l'accento del bersaglio non serve: 0,718 contro 0,717, stessa misura per i due (`tests.score`, errore 0,015).


## 19. Il motore che filtra non regge l'ascolto (25 dicembre, sera)

All'ascolto del proprietario le conversioni del motore dei punti 15 e 16 sono metalliche, aliene, senza persona, con fonemi persi. La somiglianza (0,667) non lo diceva. Da qui in poi decidono prima due giudici che hanno imparato da voti umani, UTMOS22 e NISQA-TTS (1-5, `zvista/opinion.py`), poi la somiglianza, poi l'orecchio.

**Dove nasce il difetto.** 40 coppie di parlato, UTMOS / NISQA-TTS:

| Versione | naturalezza |
|---|---|
| registrazioni vere | 4,05-4,10 / 4,20 |
| le stesse passate da BigVGAN | 4,05 / 4,22 |
| motore, com'era quando è stato ascoltato | 2,56 / 3,17 |
| + soffio che segue gli impulsi nuovi | 2,39 / 2,83 |
| altezza cambiata rifacendo i parziali, voce per il resto intatta | 3,11 / 3,14 |
| altezza cambiata spostando impulsi interi, voce per il resto intatta | 3,45 / 3,25 |
| impulsi interi + un solo filtro verso la persona | 2,71 / 2,84 |
| lo stesso, poi BigVGAN | 2,72 / 2,90 |

Anche con gli inviluppi veri della persona il filtro resta innaturale: il limite è il metodo, non il training. Il motore che filtra non riceve più correzioni.

**Generatore, tre versioni da 12 minuti** (`zvista/maker.py`), 24 coppie di parlato fra voci mai sentite:

| Versione | UTMOS / NISQA | ECAPA |
|---|---|---|
| persona vera | 4,19 / 4,05 | 0,845 |
| motore che filtra | 2,91 / 3,21 | 0,667 |
| generatore senza schizzo, avversario | 3,05 / 3,53 | 0,392 |
| generatore con schizzo in formula chiusa, avversario | 3,05 / 3,45 | 0,541 |
| ponte dallo schizzo, con canto e italiano | 1,47 / 2,77 | 0,31 |

- Prendere in prestito i suoni della persona costa poco: con le parole del bersaglio stesso 3,24 e 0,663, con i suoi suoni esatti 3,55 e 0,722. Il limite è ciò che viene dopo, imparato in 12 minuti.
- Il ponte tiene intonazione e tecnica (canzoni: 7,7 cent, 1 % di note sbagliate, vibrato 1,01 dell'originale) ma inventa dettagli a caso, che diventano rumore. Cambiare numero di passi o quantità di caso non lo salva (1,40-1,86).

**Riconoscitori di espressività** (`zvista/expression.py`), su persone che non hanno mai sentito: sette emozioni 81 % giuste su Emozionalmente e 45 % su EMOVO, dieci modi di cantare 54 %.

**Correzione al recitato del ponte.** Fino a questa sera l'esame sceglieva le frasi di EMOVO in un modo che dipendeva dai file già presenti: ogni giro ne prendeva altre. I numeri del recitato qui sopra valgono come stima, non per confronti frase per frase. Dal punto 20 le 42 frasi sono fisse.

## 20. Seed-VC sul nostro esame (25 dicembre, notte)

Rete pubblica per il canto a 44,1 kHz (`zvista/seedvc.py`: struttura riscritta da noi, pesi originali, ogni peso al suo posto; 30 passi, impostazioni consigliate dagli autori). Nessun addestramento nostro. 90 conversioni fra voci che non ci appartengono e che lui non dichiara di conoscere; di GTSinger e VocalSet non si sa se le abbia già sentite.

| Parlato inglese, 24 | naturalezza UTMOS / NISQA | somiglianza ECAPA | lettere sbagliate | cent | fuori di mezzo semitono | vibrato | dinamica |
|---|---|---|---|---|---|---|---|
| vera | 4,19 / 4,05 | 0,84 | - | - | - | - | - |
| motore che filtra | 2,91 / 3,21 | 0,67 | 4 % | 6 | 0 % | - | 0,99 |
| Seed-VC | 3,70 / 4,05 | 0,71 | 1 % | 22 | 19 % | 0,79 | 0,95 |

| Italiano recitato, 42 | naturalezza UTMOS / NISQA | somiglianza ECAPA | lettere sbagliate | cent | fuori di mezzo semitono | vibrato | dinamica |
|---|---|---|---|---|---|---|---|
| vera | 2,81 / 3,26 | 0,59 | 5 % | - | - | - | - |
| motore che filtra | 1,70 / 2,63 | 0,53 | 25 % | 7 | 0 % | - | 0,99 |
| Seed-VC | 2,87 / 3,60 | 0,60 | 17 % | 22 | 18 % | - | 0,89 |

| Canzoni, 12 | naturalezza UTMOS / NISQA | somiglianza ECAPA | lettere sbagliate | cent | fuori di mezzo semitono | vibrato | dinamica |
|---|---|---|---|---|---|---|---|
| vera | 2,46 / 4,30 | 0,62 | - | - | - | - | - |
| motore che filtra | 1,59 / 4,05 | 0,61 | - | 2 | 0 % | 1,02 | 0,99 |
| Seed-VC | 1,89 / 3,88 | 0,72 | - | 9 | 2 % | 1,07 | 0,91 |

| Vocalizzi, 12 | naturalezza UTMOS / NISQA | somiglianza ECAPA | lettere sbagliate | cent | fuori di mezzo semitono | vibrato | dinamica |
|---|---|---|---|---|---|---|---|
| vera | 1,39 / 3,62 | 0,54 | - | - | - | - | - |
| motore che filtra | 1,33 / 3,39 | 0,53 | - | 4 | 0 % | 1,02 | 0,99 |
| Seed-VC | 1,35 / 3,53 | 0,53 | - | 11 | 2 % | 1,07 | 0,93 |

Lettere sbagliate: quanto Whisper capisce di diverso fra originale e conversione. «Vera» è un'altra persona che dice la stessa frase.

**Che cosa sa fare.** Nel parlato supera la porta del [piano](../PLAN.md): naturalezza da voce vera per NISQA, a mezzo punto per UTMOS; somiglianza 0,71. Nel recitato italiano suona naturale quanto gli attori veri.

**Che cosa non sa fare.**

1. *Pronuncia italiana.* In inglese sbaglia l'1 % delle lettere, nell'italiano recitato il 17 %: in 11 frasi su 40 sono oltre il 30 % («Gli operai si alzano presto» diventa «io te l'ho e si alzano presto»).
2. *Intonazione che si muove in fretta.* Il suono nuovo segue l'altezza con circa 12 ms di ritardo: nel parlato il 15-19 % dei punti è fuori di oltre mezzo semitono, il 35 % dove la voce scivola veloce, il 5 % dove sta ferma.
3. *Dinamica.* Segue il volume di chi canta a 0,91; il nostro motore a 0,99.

**Correzioni nostre, senza addestramento.** L'altezza che la rete riceve era quella 11 ms prima del centro di ogni fotogramma, e a gradini di 15-25 cent. Presa al centro, 5 ms più avanti e fra un gradino e l'altro (`Guide.forward`, `fine`), stesse frasi:

| Parlato inglese, 24 | naturalezza UTMOS / NISQA | somiglianza ECAPA | lettere sbagliate | cent | fuori di mezzo semitono | vibrato | dinamica |
|---|---|---|---|---|---|---|---|
| com'è pubblicato | 3,70 / 4,05 | 0,71 | 1 % | 22 | 19 % | 0,79 | 0,95 |
| con la correzione | 3,75 / 3,93 | 0,71 | 1 % | 13 | 4 % | 0,75 | 0,96 |

| Italiano recitato, 42 | naturalezza UTMOS / NISQA | somiglianza ECAPA | lettere sbagliate | cent | fuori di mezzo semitono | vibrato | dinamica |
|---|---|---|---|---|---|---|---|
| com'è pubblicato | 2,87 / 3,60 | 0,60 | 17 % | 22 | 18 % | - | 0,89 |
| con la correzione | 2,76 / 3,62 | 0,59 | 15 % | 13 | 5 % | - | 0,90 |

| Canzoni, 12 | naturalezza UTMOS / NISQA | somiglianza ECAPA | lettere sbagliate | cent | fuori di mezzo semitono | vibrato | dinamica |
|---|---|---|---|---|---|---|---|
| com'è pubblicato | 1,89 / 3,88 | 0,72 | - | 9 | 2 % | 1,07 | 0,91 |
| con la correzione | 1,85 / 3,86 | 0,72 | - | 8 | 1 % | 1,04 | 0,91 |

| Vocalizzi, 12 | naturalezza UTMOS / NISQA | somiglianza ECAPA | lettere sbagliate | cent | fuori di mezzo semitono | vibrato | dinamica |
|---|---|---|---|---|---|---|---|
| com'è pubblicato | 1,35 / 3,53 | 0,53 | - | 11 | 2 % | 1,07 | 0,93 |
| con la correzione | 1,34 / 3,56 | 0,52 | - | 11 | 1 % | 1,05 | 0,93 |

Il volume di chi esegue si rimette alla fine, in formula chiusa: su sei canzoni dinamica da 0,92 a 0,98, su quattro vocalizzi da 0,91 a 0,99, naturalezza uguale entro l'errore.

**Autocontrollo.** La rete parte ogni volta da un caso diverso, e gli errori di pronuncia cambiano da un tentativo all'altro. Lo stesso orecchio che le dice le parole (Whisper) può confrontare ciò che è uscito con ciò che è stato detto: frasi rovinate 0,23 di distanza, frasi intere 0,14. Due tentativi, tiene il migliore senza chiedere ai giudici, sulle 40 frasi di italiano recitato:

| | lettere sbagliate, media | valore tipico | frasi con oltre il 30 % sbagliato |
|---|---|---|---|
| persona vera | 5 % | 0 % | 2 |
| Seed-VC com'è pubblicato | 17 % | 10 % | 11 |
| con la correzione, primo tentativo | 15 % | 8 % | 7 |
| con la correzione, secondo tentativo | 12 % | 7 % | 6 |
| **il migliore dei due, scelto da sé** | **11 %** | **4 %** | **5** |
| motore che filtra | 25 % | 24 % | 16 |

**È la lingua o la recitazione?** Lettura calma di audiolibri LibriVox, 12 coppie di lettori per lingua, stessa procedura: italiano 10 % di lettere sbagliate, inglese 1,5 %. È la lingua: Emilia, le circa 101.000 ore da cui Seed-VC ha imparato, contiene inglese, cinese, tedesco, francese, giapponese e coreano. Gli errori tipici sono consonanti scambiate («stare» → «spare», «cepi» → «cipri»).

**Che cosa ne segue.** Una base che suona come una persona c'è; le mancano l'italiano, la dinamica e l'ultima precisione dell'intonazione, cioè le cose che chiede il proprietario. Le ultime due si correggono in formula chiusa. L'italiano chiede un perfezionamento della rete: abbiamo 13 ore di italiano, LibriVox ne offre molte altre nel pubblico dominio. Il proprietario ha scelto di partire da questa base ([piano](../PLAN.md)).

Riserve: UTMOS e NISQA hanno imparato dal parlato e nel canto servono solo accanto alle voci vere (UTMOS dà 1,4-2,5 anche a quelle); il riconoscitore delle emozioni azzecca solo il 43 % degli originali di EMOVO, quindi nessuna conclusione sull'emozione; 12 casi per canzoni e vocalizzi sono pochi.

## 21. Prima di insegnare: che cosa non era un errore di calcolo (26 dicembre)

Altre due differenze fra come Seed-VC impara e come si usa, provate sulle 42 frasi di italiano recitato, stesso caso contro stesso caso:

| | lettere sbagliate | UTMOS / NISQA |
|---|---|---|
| con la correzione dell'altezza (punto 20) | 15,2 % | 2,76 / 3,62 |
| + ramo «senza indicazioni» come l'ha imparato | 16 % | 2,76 / 3,65 |
| + passi piccoli all'inizio della strada, stesso numero | 14,1 % (−1,1 ± 1,1) | 2,78 / 3,61 |

Nessuna delle due serve. Rimane una sola spiegazione: la rete non conosce la lingua.

**Prova generale di 4 minuti** (499 passi; 21,5 ore libere che avevamo già, 6,6 in italiano), errore su persone mai usate, prima e dopo:

| italiano letto | italiano recitato | canto | inglese | altre lingue |
|---|---|---|---|---|
| 0,604 → 0,543 (−10,1 %) | 0,681 → 0,657 (−3,6 %) | 0,662 → 0,655 (−1,1 %) | 0,526 → 0,488 (−7,3 %) | 0,532 → 0,509 (−4,3 %) |

Migliora tutto, nessuna lingua peggiora. Una parte può venire dall'altezza detta al momento giusto, che la rete impara a usare: lo dicono solo le conversioni.

**Conversioni vere con quei quattro minuti**, 42 frasi di italiano recitato, attori mai usati, stesso caso contro stesso caso:

| | base con la correzione | dopo 4 minuti | differenza |
|---|---|---|---|
| lettere sbagliate, media | 15,2 % | 11,5 % | −3,7 ± 1,5 |
| lettere sbagliate, valore tipico | 8,0 % | 3,5 % | |
| parole per HuBERT | 0,712 | 0,664 | −0,048 ± 0,005 |
| fuori di mezzo semitono | 4,6 % | 1,6 % | −3,0 ± 1,0 |
| somiglianza ECAPA | 0,592 | 0,613 | +0,021 ± 0,008 |
| dinamica | 0,898 | 0,917 | +0,019 ± 0,003 |
| naturalezza UTMOS / NISQA | 2,76 / 3,62 | 2,81 / 3,60 | +0,04 ± 0,05 / −0,03 ± 0,07 |

**Parlato inglese**, 24 coppie: naturalezza 3,75 → 3,85 (+0,10 ± 0,05), lettere sbagliate 0,7 % → 1,3 % (+0,6 ± 0,7), intonazione uguale, somiglianza 0,712 → 0,693 (−0,019 ± 0,007). L'inglese non si perde; la somiglianza è da sorvegliare nel pilot. Canzoni, vocalizzi e lettura italiana non provati con questi pesi.

**Prova del travestimento nuovo**, altri 4 minuti dall'inizio, con le letture nuove: lettere sbagliate nella lettura italiana 13 % → 10 % (16 casi, entro l'errore), inglese 1 %, canzoni 2 % di note fuori. Somiglianza con la persona chiesta: lettura +0,017, inglese −0,017, canzoni −0,029; con chi parla +0,02 nel parlato. Il travestimento più forte riduce il calo ma non lo toglie: è una delle cose che il pilot deve dire.

## 22. Pilot dell'italiano: 40 minuti (26 dicembre)

4.869 passi, 42 ore libere, 27 in italiano; mix: lettura italiana 40 %, recitato 15 %, canto 17 %, inglese 13 %, altre lingue 15 %. Errore su persone mai usate: lettura italiana −10,2 %, recitato −8,6 %, canto −17,3 %, inglese −11,8 %, altre lingue −11,8 %.

**Conversioni vere**, stesso caso contro stesso caso, base = Seed-VC con la nostra correzione dell'altezza:

| | lettura italiana (16) | italiano recitato (42) | inglese (24) | canzoni (12) | vocalizzi (12) |
|---|---|---|---|---|---|
| lettere sbagliate | 13,1 → **6,3 %** (−6,8 ± 3,7) | 15,2 → **7,3 %** (−7,8 ± 1,7) | 0,7 → 0,9 % | | |
| valore tipico | 9,4 → 6,1 % | 8,0 → 0,0 % | 0 → 0 | | |
| frasi oltre il 30 % | 1 → 0 | 7 → 3 (persona vera 2) | 0 → 0 | | |
| naturalezza UTMOS | 2,39 → 2,40 | 2,76 → 2,84 (+0,08 ± 0,04) | 3,75 → 3,80 | 1,85 → 1,93 | 1,34 → 1,36 |
| naturalezza NISQA | 3,14 → 2,95 (−0,18 ± 0,09) | 3,62 → 3,66 | 3,93 → 4,07 | 3,86 → 3,97 | 3,56 → 3,42 (± 0,26) |
| **somiglianza ECAPA** | 0,761 → 0,776 | 0,592 → 0,592 | 0,712 → **0,686** (−0,026 ± 0,006) | 0,719 → **0,676** (−0,043 ± 0,010) | 0,523 → 0,519 |
| fuori di mezzo semitono | 3,0 → 1,6 % | 4,6 → 4,1 % | 3,7 → 4,6 % | 0,5 → 0,8 % | 1,2 → 0,4 % |
| dinamica | 0,886 → 0,905 | 0,898 → 0,927 | 0,962 → 0,969 | 0,913 → 0,913 | 0,927 → 0,938 |
| vibrato, somiglianza | | | | 0,971 → 0,970 | 0,940 → 0,969 |

**Porta del piano:** recitato all'8 % o meno, superata; lettura al 5 % o meno, mancata di poco; «nel resto non peggio», mancata nella somiglianza di inglese e canzoni.

**Chi si sente.** Somiglianza con chi parla: +0,020 in inglese, +0,037 nel recitato e nella lettura, +0,004 nelle canzoni. Nelle canzoni quindi non passa la voce di partenza: si perde un po' di quella chiesta.

**Due rimedi senza imparare di nuovo**, somiglianza ECAPA con la persona chiesta (fra parentesi, con chi parla):

| | inglese (24) | canzoni (12) |
|---|---|---|
| base | 0,712 (0,189) | 0,719 (0,272) |
| pilot | 0,686 (0,209) | 0,676 (0,276) |
| pilot, spinta verso la voce 0,5 (`~0.5`) | **0,717** (0,199) | 0,698 (0,269) |
| pilot, solo il 60 % della strada dalla base (`@0.6`) | 0,708 (0,204) | 0,698 (0,274) |

Naturalezza uguale: 3,78 e 3,83 in inglese, 1,91 e 1,95 nelle canzoni. La **spinta verso la voce** (`seedvc.convert`, `voice`) fa alla rete una terza domanda a ogni passo, le stesse parole senza esempio, e va oltre nella direzione in cui l'esempio fa differenza: costa metà tempo in più.

## 23. Contro il calo di somiglianza: tre cure (26 dicembre)

Prova di 4 minuti dall'inizio, con le lezioni cambiate in tre punti: la carta d'identità della voce presa da tutto il pezzo e non solo dall'esempio; 651 persone in più, un minuto ciascuna, in sedici lingue; un **freno** ogni cinque lezioni, in cui la rete deve dare a due sconosciuti (la voce di uno, le parole e la melodia dell'altro) la stessa risposta della rete pubblicata.

| somiglianza ECAPA, differenza dalla base | inglese, persona chiesta | inglese, chi parla | canzoni, persona chiesta |
|---|---|---|---|
| senza cure, 4 minuti | −0,017 ± 0,007 | +0,016 ± 0,007 | −0,029 ± 0,008 |
| **con le cure, 4 minuti** | **−0,003 ± 0,005** | **+0,001 ± 0,006** | **−0,015 ± 0,004** |
| senza cure, 40 minuti | −0,026 ± 0,006 | +0,020 ± 0,006 | −0,043 ± 0,010 |

L'errore interno scende lo stesso: lettura italiana −6,2 %, recitato −4,1 %, canto −8,1 %, inglese −5,4 %, voci nuove −9,0 %.

## 24. Il canto era nell'ottava sbagliata (26 dicembre)

Il proprietario ha trovato debole la lirica cantata con una voce presa dal parlato. Causa: per scegliere l'ottava il motore confrontava l'altezza media di chi canta con quella di chi parla, e abbassava un soprano di un'ottava intera; un basso finiva due ottave più su, un altro a 83 Hz.

**Regola nuova** (`seedvc.octave`): una canzone si sposta solo se l'altra voce lì non arriva. Fin dove arriva lo dice il suo esempio: mezza ottava sopra ciò che si sente se canta, un'ottava abbondante se parla soltanto, perché cantando si sale. **Canta o parla** (`seedvc.held`) lo dice quanto a lungo l'altezza riposa, tolto il vibrato: su 100 esempi dell'esame chi parla arriva al massimo a 0,41, chi canta parte da 0,51.

**La dinamica** di chi canta (`seedvc.swell`) ora è dentro il motore.

| | vocalizzi (12) | canto italiano (12) | canzoni (12) |
|---|---|---|---|
| naturalezza NISQA: pilot, ottava vecchia | 3,42 | 3,30 | 3,97 |
| ottava giusta | 4,06 (+0,64 ± 0,26) | 3,62 (+0,32 ± 0,28) | 3,87 |
| + spinta verso la voce 0,5 e dinamica | **4,17** | **3,57** (chi canta davvero 3,19) | 3,90 |
| intonazione, cent | 9,3 → 7,4 | 9,8 → 7,7 | 8,1 → 8,5 |
| dinamica | 0,94 → 0,99 | 0,88 → 0,98 | 0,91 → 0,98 |
| somiglianza del vibrato | 0,97 → 0,97 | 0,91 → 0,94 | 0,97 → 0,97 |
| modo di cantare, come chi canta | 0,71 → 0,71 | 0,24 → 0,47 | 0,59 → 0,63 |
| lettere sbagliate | | 18 → 20 % | |

Nelle canzoni un solo caso su dodici cambia ottava. **Canto italiano** è un soggetto nuovo dell'esame: frasi di un basso di GTSinger che nessuna rete usa per imparare, sette modi di cantare, nelle voci di sei lettori e sei cantanti. Restano deboli le parole (20 % di lettere sbagliate) e la somiglianza (0,49).

**Quanto costa il vocoder da solo**, registrazioni vere rifatte da BigVGAN: stessa voce 0,98-0,99, 5-6 cent, naturalezza uguale nel parlato (4,14 → 4,09) e nei vocalizzi; nelle canzoni UTMOS 2,35 → 2,07 e NISQA uguale. Gli 8 cent delle conversioni sono quindi quasi tutti suoi.

**Nel canto ECAPA è saturo:** due canzoni della stessa cantante si somigliano 0,62, le nostre conversioni 0,68-0,70 con il loro esempio.

## 25. Giudici che conoscono il canto (26 dicembre)

`zvista/sung.py`: Audiobox Aesthetics (Meta) e SingMOS Pro, scritti dalla struttura pubblicata, pesi loro al loro posto. Il primo dà ragione all'orecchio del proprietario anche nel parlato.

| gradevole (Aesthetics CE, 1-10) | parlato | recitato | lettura | canzoni | canto italiano | vocalizzi |
|---|---|---|---|---|---|---|
| voce vera | 6,03 | 5,17 | 5,66 | 6,12 | 5,43 | 4,67 |
| motore che filtra | 4,75 | 4,13 | | 5,82 | | 3,41 |
| base con la correzione | 5,68 | 5,15 | 5,35 | 6,58 | 5,51 | 4,08 |
| **pilot** | **5,77** | **5,33** | **5,65** | 6,57 | **5,61** | 3,74 |

| naturale (SingMOS, 1-5) | canzoni | canto italiano | vocalizzi |
|---|---|---|---|
| voce vera / chi canta | 4,54 / 4,43 | 3,73 / 3,77 | 2,75 / 2,89 |
| motore che filtra | 3,79 | | 2,42 |
| base con la correzione | 4,01 | 3,71 | 2,49 |
| pilot | 4,06 | 3,63 | 2,21 |
| pilot + spinta verso la voce e dinamica | 4,12 | 3,59 | 2,21 |

Il pilot è al livello delle voci vere nel recitato, nella lettura e nel canto, e sotto di 0,26 nel parlato inglese. **Una regressione che gli altri giudici non vedevano: i vocalizzi.** Non è l'errore della rete, che dopo il pilot è uguale o più basso in ogni punto della strada su persone mai usate (da −16 % all'inizio a −0 % alla fine): succede solo quando la voce cambia persona.

## 26. Quattro ricerche e che cosa se ne prende (26 dicembre)

**Il convertitore del metodo pubblicato** (OpenVoice V2, MIT, `zvista/openvoice.py`) dice le parole con la voce di un altro prima che Whisper le ascolti. Contro il nostro travestimento in formula chiusa, 18 registrazioni, 910 voci da cui scegliere:

| | stessa persona per ECAPA (sconosciuti 0,12) | lettere sbagliate, parlato italiano | canto italiano |
|---|---|---|---|
| **il nostro** | **0,28**, un decimo sopra 0,39 | **5,0 %** | **40 %** |
| OpenVoice V2 | 0,31, un decimo sopra 0,47 | 17,2 % | 65 % |

Il nostro nasconde di più, rovina meno e costa meno. OpenVoice non si usa.

**La somiglianza si misurava in modo ingenuo**: contro la stessa registrazione data come esempio. Da ora l'esame dà anche `voice`, contro altre registrazioni della persona.

**Quando della persona ci sono minuti** (`seedvc.example`): ogni momento della frase cerca nella registrazione lunga il suono più vicino, per parole e per altezza, e si prendono uno dopo l'altro i pezzi che servono di più, fino a 20 secondi. Due minuti contro i primi 20 secondi, somiglianza con altre registrazioni della persona:

| | parlato inglese | lettura italiana | canzoni |
|---|---|---|---|
| base | 0,697 | 0,696 | 0,654 |
| pilot | 0,676 | 0,717 | 0,605 |
| pilot + spinta 0,5 | | | 0,614 |
| **+ i secondi giusti di due minuti** | **0,730** | **0,780** | 0,637 |

Le canzoni prendono anche il voto più alto finora (SingMOS 4,23, gradevole 6,73).

## 27. Passi piccoli all'inizio, abbastanza passi alla fine (26 dicembre)

Chi parla e che cosa dice si decide nel primo decimo della strada dal rumore alla voce; il dettaglio del suono, dopo. Il metodo pubblicato fa 30 passi uguali: solo 3 cadono in quel primo decimo. Provate altre divisioni, con i pesi del pilot, 24 conversioni di parlato inglese e 12 di canzoni; differenze caso per caso, * = oltre due errori standard:

| | domande alla rete | tempo a conversione | somiglianza | UTMOS | gradevole | ben fatto | altezza |
|---|---|---|---|---|---|---|---|
| **parlato**, 30 passi uguali | 60 | 5,8 s | 0,676 | 3,80 | 5,77 | 7,56 | 12,0 cent |
| 5 piccoli + 3 | 21 | 2,6 s | +0,047* | −0,23* | −0,49* | −0,56* | −1,2 |
| 5 piccoli + 12 | 34 | 3,8 s | +0,010* | +0,04 | +0,05* | +0,04* | 0 |
| **5 piccoli + 7, guida verso la voce 1,0** | 31 | 3,3 s | **+0,040*** | **+0,09*** | +0,06* | 0 | −1,4* |
| **canzoni**, 30 passi uguali | 60 | 5,8 s | 0,605 | 2,01 | 6,57 | 7,64 | 8,3 cent |
| 5 piccoli + 7, guida verso la voce 1,0 | 31 | 3,3 s | +0,010 | +0,03 | −0,13 | −0,08* | 0 |

SingMOS delle canzoni 4,06 → 4,15. Lettere sbagliate uguali in tutte (0,7-0,9 %). La guida verso la voce si chiede solo nel primo terzo: dopo non cambia più niente. Tre passi soli per il dettaglio, come pubblicato per il parlato da testo, i giudici del suono li sentono: non bastano.

**Le parole portano la firma di chi le dice.** La media di dieci secondi di quello che Whisper sente ritrova 105 persone su 144 mai viste. Spostarla verso la persona voluta con il miglior estimatore lineare (`seedvc.Whose`) però dà poco: +0,003 ± 0,002, e +0,008 ± 0,004 spostando due volte e mezzo. La somiglianza che manca non viene da lì; resta come opzione.

## 28. Secondo pilot: niente si perde più (26 dicembre, 40 minuti)

`pilot-2`, 5.087 passi. In più del primo: i tre rimedi contro la dimenticanza, la spinta, le parole senza voce, 104 cantanti nuovi, ogni lezione tre volte. Esame in sette materie (la settima, `choir`: 36 frasi di canzoni fra 20 cantanti in 9 lingue). Base = rete pubblicata **con gli stessi 12 passi e la stessa guida**, così si vede solo quello che ha insegnato il training. SMOS = SingMOS.

| | somiglianza¹ | UTMOS | NISQA | gradevole | SMOS | lettere sbagliate | altezza, cent |
|---|---|---|---|---|---|---|---|
| **parlato inglese**, base | 0,717 | 3,78 | 3,83 | 5,74 | | 1,2 % | 12,3 |
| pilot 2 | 0,724 | **3,91** | **4,15** | 5,75 | | 0,8 % | 13,0 |
| **lettura italiana**, base | 0,699 | 2,51 | 3,17 | 5,42 | | 10,6 % | 14,5 |
| pilot 2 | **0,731** | 2,49 | 3,10 | **5,62** | | **6,5 %** | **10,8** |
| **recitato italiano**, base | 0,599 | **2,99** | 3,66 | 5,17 | | 15,8 % | 16,2 |
| pilot 2 | **0,629** | 2,87 (attori veri 2,81) | 3,56 | 5,23 | | **10,2 %** | **11,8** |
| **canzoni**, base | 0,649 | 1,91 | 3,84 | 6,53 | 4,06 | | 8,6 |
| pilot 2 | 0,656 | 1,94 | **4,01** | 6,47 | 4,08 | | 8,1 |
| **arie italiane**, base | 0,473 | 1,44 | 3,64 | 5,50 | 3,73 | 27,0 % | 8,0 |
| pilot 2 | **0,496** | 1,48 | 3,60 | 5,52 | 3,66 | **18,4 %** | **7,5** |
| **coro**, base | 0,54 | 1,65 | 3,98 | 6,09 | 4,01 | 27 % | 8,6 |
| pilot 2 | 0,54 | 1,62 | 3,90 | **6,22** | 4,02 | **23 %** | **7,6** |
| **vocalizzi**, base | 0,461 | 1,31 | 4,19 | 4,02 | **2,54** | | 8,2 |
| pilot 2 | 0,447 | 1,32 | 4,23 | 3,92 | 2,28 | | 7,4 |

¹ ECAPA contro **altre** registrazioni della persona, mai date alla rete.

- Contro la rete come l'ha sentita il proprietario la prima volta (30 passi): parlato 0,712 → 0,742 di somiglianza con l'esempio e 3,75 → 3,91 di naturalezza; arie 0,493 → 0,530; lettere sbagliate della lettura 13,1 → 6,5 %, del recitato 15,2 → 10,2 %, delle arie 34,6 → 18,4 %.
- **L'unico calo è SingMOS nei vocalizzi** (−0,26 ± 0,07). Lo stesso giudice dà 2,75 alle registrazioni vere: è fatto per canzoni, non per scale su una vocale. Resta da guardare.
- Il recitato sbaglia più lettere del primo pilot (10,2 contro 7,3 %): meno lezioni di italiano, per far posto al canto. Nel training vero c'è posto per tutti e due.

**Tre ritocchi dopo la rete, senza training**, provati sulle stesse conversioni:

| | che cosa fa | voti |
|---|---|---|
| `swell()`, accenti dell'esecutore | la dinamica segue l'esecutore al 97-99 % (prima 88-91 %) | il resto fermo, UTMOS −0,05 nel recitato: **si tiene** |
| `tone()`, colore medio della voce | le conversioni di parlato avevano 4 dB in meno sopra 4 kHz di quanto ha la persona; ora 1,7 | tutti fermi: **si tiene** |
| colore dell'esecutore momento per momento | tilt e arco dello spettro, 120 ms | nessun guadagno, somiglianza −0,006: **tolto** |

**Coppie vere.** La stessa frase detta da due persone, allineata nel tempo, dà la verità di una conversione: quanto dista la risposta della rete dalla registrazione vera dell'altro. Tutti i pilot migliorano la base del 4-6 %, ma una prova di 4 minuti quanto uno di 40: con le lezioni travestite quel guadagno finisce subito. Da qui le lezioni con coppie vere del terzo pilot.

**Quanta strada è stata fatta.** Un coseno di 0,72 da solo non dice niente. Per ogni materia: 0 % è quello che l'esecutore ha già in comune con la persona voluta, 100 % quello che una frase vera della persona ha in comune con le sue altre registrazioni (`ECAPA`):

| | sconosciuto | lui stesso | base pubblicata | base, passi nuovi | primo pilot | **pilot 2** |
|---|---|---|---|---|---|---|
| parlato inglese | 0,123 | 0,850 | 78 % | 81 % | 76 % | **82 %** |
| lettura italiana | 0,123 | 0,853 | 77 % | 77 % | 80 % | **81 %** |
| recitato italiano | 0,131 | 0,604 | 91 % | 98 % | 92 % | **104 %** |
| canzoni | 0,262 | 0,655 | 101 % | 100 % | 88 % | **102 %** |
| vocalizzi | 0,273 | 0,430 | 103 % | 113 % | 99 % | 102 % |
| arie, voci di chi legge o canta | 0,129 | 0,710 | 56 % | 57 % | 54 % | **61 %** |

Nel canto e nel recitato questo giudice non distingue più la conversione da una frase vera: da lì in poi decidono le orecchie. Nelle arie metà delle voci è di persone che nelle registrazioni soltanto leggono, e il canto non somiglia mai al proprio parlato quanto un'altra frase parlata.

**Imparare una voce da sola** (200 passi, due minuti di registrazioni, 2 minuti di lezioni) porta poco: 0,682 → 0,693 in media su quattro voci, da −0,02 a +0,04. La rete copia già da un esempio quasi tutto quello che due minuti possono insegnare.

## 29. Difetti visti con gli occhi (26 dicembre)

I giudici danno un voto medio e non dicono dove. Guardando gli spettrogrammi, esecutore e conversioni uno sotto l'altro, se ne vedono quattro che nessun voto aveva segnalato. Sono comuni a tutta questa famiglia di reti.

1. **I respiri vengono cantati.** RMVPE, con la soglia usata da tutti (0,03), sente un'altezza anche in un respiro: 105 Hz con certezza 0,05-0,18, dove una voce ha 0,8. La rete ci mette un ronzio. Riguarda il 3-5 % di ogni frase, anche le consonanti. Rimedio: un'altezza conta da dove è certa (0,4), avanti e indietro finché non si perde e non salta (`rmvpe.sung`): il respiro resta un soffio, la voce che si spegne a fine frase resta voce.
2. **La guida verso la voce indebolisce le consonanti.** Dove l'esecutore fa una «s» la conversione la fa, ma più debole; se l'esempio è un vocalizzo, che di consonanti non ne ha, sparisce quasi. Nuovo voto dell'esame, `lost`: momenti in cui l'esecutore soffia o scoppia fra 4 e 10 kHz e la conversione è più di 8 dB sotto. Arie: 16 % senza guida, 33-40 % con. Rimedio: guida solo dove l'esecutore ha un'altezza; sulle consonanti un passo indietro, verso quello che direbbe chiunque (`consonants()`).
3. **Suoni nei silenzi.** Dove l'esecutore tace, la conversione del recitato aveva piccoli suoni nel 14 % del tempo (base 17 %, senza guida 4 %). Rimedio: dove lui tace da un decimo di secondo, la conversione non è più forte di lui di 6 dB (`hush()`): 0 %.
4. **Un colpo al primo istante.** Se l'esempio finisce a metà parola la rete ne continua l'ultimo suono per qualche centesimo: nel 74 % dei casi della base in cui l'esecutore comincia in silenzio, nel 25 % del secondo pilot. Rimedio: l'esempio finisce nel suo momento più quieto (`ended()`).

E una cosa che si temeva e non c'è: le alte frequenze del canto convertito sono periodiche quanto nel canto vero (correlazione a un periodo di distanza fra 6 e 9 kHz: 0,41-0,43 contro 0,37-0,40). Nessun fruscio artificiale da togliere.

**I rimedi alla prova**, pesi del terzo pilot, differenze caso per caso (* = oltre due errori standard). «Guida» è quella verso la voce, 1,0 nel parlato:

| | guida ovunque | guida solo dove c'è un'altezza | + consonanti mezzo passo indietro | + respiri non cantati, guida 0,3 nelle canzoni |
|---|---|---|---|---|
| consonanti perse, canzoni | 6,3 % | 3,0 % | 2,7 % | 4,6 % |
| consonanti perse, arie | 27 % | 23 % | 20 % | **12 %** |
| consonanti perse, parlato inglese | 5,8 % | | | **3,3 %** |
| suoni nei silenzi, parlato | 1,5 % | | | 0,6 %, poi 0 con `hush()` |
| canzoni: SingMOS, gradevole | 4,15 · 6,63 | 4,10 · 6,72 | 4,12 · 6,74 | **4,28 · 6,76** |
| arie: gradevole, ben fatto | 5,42 · 7,13 | 5,50 · 7,16 | 5,49 · 7,17 | **5,73* · 7,24*** |
| recitato: lettere sbagliate, gradevole | 11,2 % · 5,16 | | | **8,0 %* · 5,30*** |
| parlato: ben fatto, UTMOS | 7,47 · 3,77 | | | **7,53*** · 3,80 |
| somiglianza: parlato, recitato, canzoni | 0,73 · 0,63 · 0,65 | | | 0,71 · 0,60* · 0,64 |

Nel canto la guida verso la voce non serviva: senza, la somiglianza scende di 0,01 e il resto sale. Nel parlato e nel recitato costa 0,02-0,03 tenerla fuori dalle consonanti; sulle sole vocali si può alzarla.

## 30. Terzo pilot: coppie vere (26 dicembre, 40 minuti)

`pilot-3`, 4.986 passi: come il secondo, ma senza spinta, con una lezione su cinque di coppie vere e gli esempi lunghi quanto in uso. Contro il secondo, a parità di passi e guida: 6 voti meglio, 5 peggio, 74 uguali. Meglio le canzoni (gradevole +0,16*, SingMOS +0,07*) e il coro (gradevole +0,13*); peggio UTMOS nel parlato (−0,14*) e nel recitato (−0,13*). La somiglianza non cambia: 82 % della strada nel parlato, 104 % nel recitato, 100 % nelle canzoni.

**Errore contro la registrazione vera**, 56 frasi di persone mai sentite, parole prestate da altri; e 41 pezzi di canto travestito. Differenza dalla rete pubblicata nel punto 0,05 della strada, dove si decide chi dice che cosa:

| | coppie vere | canto |
|---|---|---|
| pilot 2 | −4,3 % | −10,3 % |
| pilot 3, 1.250 passi | −9,6 % | −4,6 % |
| 2.500 | −12,2 % | −4,7 % |
| 3.750 | −14,2 % | −10,3 % |
| 4.986 | **−14,9 %** | −11,4 % |
| media dei pesi dei due pilot | −10,8 % | **−12,2 %** |

- **Imparare di più paga ancora**: la curva non si è fermata a 5.000 passi.
- Il guadagno sulle coppie vere non si vede nell'esame: le frasi dette da tutti sono 42 e tre canzoni, e la rete impara soprattutto quelle. Nel training vero restano, ma una lezione su dieci.
- Le registrazioni di Emozionalmente vengono da telefoni e portatili. Insegnavano anche il loro suono: da qui il calo di UTMOS. Dal quarto pilot insegnano solo che cosa si dice e chi lo dice (la prima parte della strada), non come suona una voce.

## 31. Quarto pilot, e l'emozione persa (26 dicembre, 40 minuti)

**Un errore di metodo mio.** I pilot 2, 3 e 4 erano confrontati con la rete pubblicata, non con il primo pilot, cioè con quello che il proprietario ha sentito e approvato. Contro il primo, i pilot 2 e 3 con la guida guadagnano somiglianza (parlato +0,04-0,06, recitato +0,04-0,07, canzoni +0,03-0,04) ma tengono **meno emozione**: nel recitato 0,66-0,67 contro 0,76. Da ora il confronto è sempre anche con il primo.

**Di chi è la colpa?** Recitato, 42 frasi, quanto l'emozione sentita nella conversione somiglia a quella dell'esecutore:

| | emozione tenuta | contro il primo pilot |
|---|---|---|
| primo pilot, 30 passi | 0,755 | |
| 12 passi | 0,740 | −1,8 errori standard |
| 12 passi e guida verso la voce 1,0 | 0,711 | −3,0 |
| quarto pilot, 12 passi, **nessuna guida** | **0,653** | −3,1 |
| quarto pilot, guida 0,5 | 0,658 | −3,5 |
| la persona vera, stessa frase, stessa emozione | 0,57 | |

Non i passi, poco la guida: le lezioni. Fra il primo pilot e gli altri era cambiata una cosa sola che c'entri: l'impronta della voce (CAMPPlus, 192 numeri) veniva calcolata anche dalla frase da rifare. Quei numeri, da soli, su persone mai viste, dicono l'emozione giusta nel 58 % dei casi (a caso 14 %) e la tecnica nell'84 % (a caso 33 %). La rete impara a leggerle lì.

**Prova contraria.** Alla rete pubblicata si aggiunge nell'impronta la differenza fra come l'esecutore suona in questa frase e come suona di solito: l'emozione tenuta sale da 0,670 a 0,718 (oltre due errori standard), senza insegnarle niente. Costa somiglianza (−0,035) perché insieme all'umore si sposta anche il rumore della misura.

**Quarto pilot** (4.840 passi, dalla media dei pilot 2 e 3; in più registrazioni rovinate, respiri non cantati, la raccolta dei telefoni che insegna solo l'inizio della strada):

- L'errore su persone mai sentite **non scende più**: fra −0,2 % e +1,2 % contro la media da cui partiva. Altri 5.000 passi delle stesse lezioni non danno niente che una media dei pesi non dia già. Contano le lezioni, non le ore.
- Le consonanti del recitato escono più deboli e ne va persa una su cinque (22 %, primo pilot 15 %, terzo 13-14 %). La raccolta fatta con i telefoni insegnava solo l'inizio della strada, dove si decide quanto è forte ogni banda, e i telefoni tolgono le consonanti. Dal quinto pilot non insegna niente sopra i 4 kHz.
- Meglio di prima il «ben fatto» del recitato (7,35 contro 7,27) e UTMOS (2,95 contro 2,84).

**La misura delle consonanti perse era ingiusta.** Contava come perse anche quelle di chi le ha deboli per natura, o per microfono: nella frase peggiore (96 % «perse») la persona voluta ha «s» debolissime anche nelle sue registrazioni vere, e la conversione le somiglia. Da ora il confronto tiene conto di quanto sono forti di solito le consonanti della persona. Con la misura giusta: parlato 4 %, canzoni 5 %, recitato 13 %, arie 21 % con tutti i rimedi; con la sola guida 6, 5, 14 e 36 %.

**L'altezza dell'emozione.** Seconda causa, nell'uso e non nelle lezioni: il parlato veniva portato all'altezza solita della voce partendo dall'altezza media *della frase*. Chi dice una frase di gioia 5 semitoni sopra il suo solito tornava alla calma. Quanto parla alto di solito chi esegue si ricava ora dalla sua impronta (`height.py`, 2.450 registrazioni di 949 persone, un quinto alla volta tenuto fuori):

| semitoni sopra il proprio solito | anger | disgust | fear | joy | sadness | surprise | calmo |
|---|---|---|---|---|---|---|---|
| davvero | +2,4 | −0,3 | +3,8 | +5,4 | +1,2 | +3,8 | 0 ± 1,2 |
| prima | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| ora, media | +1,6 | +0,3 | +2,3 | +3,1 | +0,9 | +2,2 | +0,3 |
| errore, prima → ora | 4,7 → 2,8 in tutte le emozioni | | | | | | 1,2 → 1,4 |

Sulle voci dell'esame (attori di EMOVO, mai usati): con la formula la rabbia esce 7,8 semitoni sopra, l'attore vero nella stessa frase 6,6; gioia 5,1 contro 5,8; neutro −1,3 contro −2,2. Parlato inglese e lettura non si muovono (0,0 e +0,1).

## 32. Quinto pilot: l'emozione torna (26 dicembre, 40 minuti)

`pilot-5`, 4.786 passi dalla media dei pilot 1, 2 e 3. In più: l'impronta della voce mai dalla frase da rifare, alla rete pubblicata si dice l'umore, esempi da un altro brano metà delle volte, la raccolta dei telefoni muta sopra i 4 kHz. Tolte, perché il quarto aveva perso consonanti: registrazioni rovinate e altezza severa nelle lezioni.

**Recitato italiano, 42 frasi**, tutte con gli stessi rimedi nell'uso (12 passi, guida 1,0, respiri non cantati, consonanti lasciate stare, dinamica, colore medio):

| | emozione tenuta | emozione riconosciuta (originali 43 %) | lettere sbagliate | consonanti perse | somiglianza (persona vera 0,593) |
|---|---|---|---|---|---|
| quello che il proprietario ha sentito (primo pilot, 30 passi) | 0,755 | 36 % | 7,3 % | 13,0 % | 0,592 |
| quinto pilot | 0,680 | 29 % | 8 % | 10 % | 0,620 |
| **quinto pilot + altezza dell'emozione** | **0,745** | 33 % | 7,4 % | 7,6 % | 0,596 |
| primo pilot con i rimedi e l'altezza | **0,77** | **38 %** | 7 % | 7 % | 0,59 |
| media 1+2+3+5 con i rimedi e l'altezza | 0,74 | 33 % | 7 % | 8 % | 0,61 |

- L'altezza dell'emozione da sola vale +0,065 ± 0,02. Somiglianza −0,024: chi grida di gioia somiglia meno a se stesso calmo, anche dal vero (0,593).
- Contro quello che ha sentito, il quinto con tutti i rimedi è pari in ogni voto e meglio in dinamica (+5,7 errori standard) e consonanti (+2,8).
- **Parlato inglese**: somiglianza 0,686 → 0,719 (+3,7), gradevole 5,77 → 5,83 (+3,0), dinamica 0,97 → 0,98 (+5,0); niente peggio.

**Errore su persone mai sentite**, stessi pezzi, stesso caso, media di sei raccolte, contro la media 1+2+3:

| pilot 1 | media 1+2+3 | media 1+2+3+5 | media 2+3+4 | pilot 5 |
|---|---|---|---|---|
| 0,0 % | 0 | **−0,1 %** | +1,0 % | +1,4 % |

- Il primo pilot, 40 minuti dalla base senza ancora né spinta, è ancora il migliore ovunque tranne che nei cantanti, che non aveva mai sentito (+3,8 %). L'ancora alla rete pubblicata costa.
- La media dei pesi di più corse batte ogni corsa singola.

**L'impronta nello spettrogramma.** Per insegnare la somiglianza con una verità serve un orecchio che riconosca la persona da quello che la rete sta per dire, e da cui il gradiente possa tornare. Le 80 bande che CAMPPlus conosce sono la migliore combinazione lineare di tre righe delle nostre 128, risolta una volta (`seedvc.Voice.seen`): fra due impronte così la persona giusta su 40 è la prima nel 95 % dei casi (dal suono 98 %). La domanda nuova spinge in una direzione che l'errore sullo spettrogramma non vede (coseno fra i due gradienti 0,03), un quarto di quanto spinge l'altro. È il sesto pilot (`--alike 0.25`).

## 33. Sesto pilot, e la media dei due ultimi (26 dicembre, 40 minuti)

`pilot-6`, 4.109 passi dalla media dei pilot 1, 2, 3 e 5, con la seconda domanda (l'impronta, 0,25) e l'ancora all'8 % invece del 15. Tutte le versioni tranne «sentito» usano gli stessi rimedi: 12 passi, guida 1,0 (0,3 nelle canzoni), respiri non cantati, consonanti lasciate stare, dinamica e silenzi, colore medio, altezza dell'emozione, volume pareggiato.

| | | vero | sentito | pilot 6 | 5 + 6 | 1+2+3+5+6 |
|---|---|---|---|---|---|---|
| parlato inglese (24) | somiglianza | 0,845 | 0,686 | 0,697 | 0,717 | 0,727 |
|  | UTMOS | 4,19 | 3,80 | 3,80 | 3,86 | 3,84 |
|  | NISQA | 4,05 | 4,07 | 4,16 | 4,19 | 3,97 |
|  | gradevole | 6,03 | 5,77 | 5,86 | 5,87 | 5,87 |
|  | ben fatto | 7,69 | 7,56 | 7,65 | 7,66 | 7,66 |
|  | lettere sbagliate |  | 0,9 % | 1,4 % | 1,2 % | 1,1 % |
|  | consonanti perse |  | 3,7 % | 1,9 % | 1,8 % | 2,0 % |
|  | dinamica |  | 0,97 | 0,98 | 0,98 | 0,98 |
| lettura italiana (16) | somiglianza | 0,870 | 0,776 | 0,765 | 0,790 |  |
|  | UTMOS | 2,90 | 2,40 | 2,52 | 2,56 |  |
|  | NISQA | 3,16 | 2,95 | 3,25 | 3,17 |  |
|  | gradevole | 5,66 | 5,65 | 5,68 | 5,75 |  |
|  | ben fatto | 7,07 | 7,31 | 7,33 | 7,39 |  |
|  | lettere sbagliate |  | 6,3 % | 6,6 % | 5,6 % |  |
|  | consonanti perse |  | 9,3 % | 6,0 % | 5,5 % |  |
|  | dinamica |  | 0,91 | 0,96 | 0,96 |  |
| recitato italiano (42) | somiglianza | 0,593 | 0,592 | 0,584 | 0,604 | 0,617 |
|  | UTMOS | 2,81 | 2,84 | 2,73 | 2,78 | 2,83 |
|  | NISQA | 3,26 | 3,66 | 3,72 | 3,71 | 3,54 |
|  | gradevole | 5,17 | 5,33 | 5,35 | 5,40 | 5,39 |
|  | ben fatto | 6,90 | 7,27 | 7,32 | 7,31 | 7,26 |
|  | lettere sbagliate | 5,1 % | 7,3 % | 7,2 % | 7,3 % | 7,1 % |
|  | emozione tenuta | 0,57 | 0,76 | 0,74 | 0,74 | 0,74 |
|  | emozione riconosciuta | 31 % | 36 % | 38 % | 38 % | 33 % |
|  | consonanti perse |  | 13,0 % | 6,2 % | 6,1 % | 7,5 % |
|  | dinamica |  | 0,93 | 0,96 | 0,96 | 0,96 |
| canzoni (12) | somiglianza | 0,619 | 0,661 | 0,661 | 0,677 | 0,678 |
|  | NISQA | 4,30 | 3,87 | 4,15 | 4,03 | 4,15 |
|  | SingMOS | 4,54 | 4,06 | 4,28 | 4,26 | 4,25 |
|  | gradevole | 6,12 | 6,57 | 6,54 | 6,60 | 6,58 |
|  | ben fatto | 7,54 | 7,64 | 7,61 | 7,64 | 7,64 |
|  | consonanti perse |  | 4,1 % | 1,4 % | 1,1 % | 1,1 % |
|  | dinamica |  | 0,91 | 0,98 | 0,98 | 0,98 |
| arie italiane (12) | somiglianza | 0,688 | 0,475 | 0,483 | 0,482 |  |
|  | NISQA | 3,41 | 3,62 | 3,79 | 3,67 |  |
|  | SingMOS | 3,73 | 3,63 | 3,72 | 3,72 |  |
|  | gradevole | 5,43 | 5,61 | 5,73 | 5,74 |  |
|  | ben fatto | 7,34 | 7,20 | 7,22 | 7,25 |  |
|  | lettere sbagliate |  | 18,9 % | 25,0 % | 25,0 % |  |
|  | consonanti perse |  | 26,2 % | 16,6 % | 17,4 % |  |
|  | dinamica |  | 0,91 | 0,97 | 0,97 |  |

**Contro quello che il proprietario ha sentito**, caso per caso, due errori standard:

| | meglio | peggio | uguale |
|---|---|---|---|
| **media 5 + 6**, cinque materie | **14** | **1** | 42 |
| media 1+2+3+5+6, tre materie | 12 | 2 | 21 |

L'unico peggioramento della media 5 + 6 è `words` nel parlato inglese (0,341 → 0,362), la distanza fra quello che Whisper sente nei due; le lettere sbagliate non cambiano.

- **La seconda domanda pulisce il suono, non aumenta la somiglianza.** Contro il pilot 5 il sesto sale in NISQA (+0,21) e «ben fatto» (+0,08) e nelle parole; la somiglianza scende di 0,01-0,02, perché l'ancora era più leggera. È l'ancora che impedisce a chi esegue di trapelare dalle sue parole.
- **La media dei due prende il meglio di entrambi**: contro il pilot 6, 18 voti meglio, 1 peggio. Guida verso la voce 1,5 invece di 1,0: niente di più.
- La media di cinque corse dà ancora 0,01 di somiglianza, ma un suono meno pulito (NISQA −0,2). Si sceglie la media 5 + 6: `soup-56`.

## 34. Restauro: una registrazione rovinata rifatta dalla sua stessa voce (26 dicembre)

Trenta registrazioni di persone mai usate (inglese, italiano letto, vocalizzi, canzoni), 8 secondi ciascuna, passate per stanza, rumore, sovraccarico, pulizia eccessiva, telefono, chiamata, codec veri. La voce di riferimento sono altri 20 secondi della stessa registrazione rovinata: la rete non vede mai niente di buono di quella persona.

| | UTMOS | NISQA | gradevole | ben fatto | somiglianza con la registrazione buona | lettere sbagliate |
|---|---|---|---|---|---|---|
| registrazione buona | 2,56 | 3,54 | 5,89 | 7,43 | 1 | |
| **quello che entra** | 1,75 | 2,61 | 4,32 | 5,62 | 0,73 | 7 % |
| pilot 2, senza lezioni di restauro | 1,88 | 2,92 | 4,18 | 5,70 | 0,61 | 21 % |
| media 5 + 6, senza lezioni di restauro | 1,91 | 2,95 | 4,40 | 5,92 | 0,62 | 14 % |
| **pilot 4, una lezione su sette di restauro** | **2,18** | **3,48** | **5,41** | **7,03** | 0,62 | 14 % |

- **Il suono torna quasi quello buono**: il pilot 4 copre il 94 % della strada in NISQA, il 69 % nel gradevole, il 78 % nel «ben fatto». Senza lezioni apposta quasi niente.
- **Costa parole e somiglianza**: 14 % di lettere sbagliate contro il 7 % di quello che entra, e 0,62 di somiglianza contro 0,73. Chi rifà da capo può sbagliare; per questo la manopola «fedele - pulito» resta necessaria.
- Il pilot 4 aveva anche perso consonanti nella conversione (punto 31). Le due cose si dividono: **una rete gemella solo per il restauro**, usata prima del cambio voce, come il proprietario aveva deciso il 24 dicembre. È il settimo pilot (`pilot-7`: sette lezioni su dieci di registrazioni rovinate).

## 35. Quello che il proprietario sente e i voti non dicevano (26 dicembre, tarda mattina)

All'ascolto `soup-56` è molto meglio della versione di prima in canto, vibrato, emozione. Restano: nel restauro una voce che sembra mancare, e nella clonazione, soprattutto italiana, un accento un po' inglese, parole e note mancate, a volte qualcosa di alieno e metallico. Nessun voto dell'esame misurava queste quattro cose. Quattro giudici nuovi, nessuno dei quali ha a che fare con le orecchie del motore (`zvista/accent.py`, `opinion.NisqaDim`, `exam.Fine`):

| voto | che cosa misura |
|---|---|
| `spelt`, `gone` | lettere che un ascoltatore di italiano sente diverse o mancanti; scrive suono per suono, non indovina parole (XLSR-53 italiano) |
| `closed` | voce dentro la chiusura di b, d, g, in dB contro l'esecutore |
| `tongue` | quanto suona italiano e non inglese (107 lingue, VoxLingua) |
| `gaps`, `colour`, `noise` | interruzioni, colorazione, rumore (NISQA 2.0) |
| `regular` | quanto la voce fra 3,5 e 6 kHz è uguale a se stessa un periodo dopo: 1 una macchina, 0 soffio |

| | attore o cantante vero | ascoltato ieri | `soup-56` |
|---|---|---|---|
| recitato: lettere diverse | 3,7 % | 4,8 % | 5,0 % |
| recitato: voce nella chiusura di b, d, g | 0 | +1,3 dB | **−4,5 dB** |
| recitato: sonore sentite come sorde | 2,7 % | 5,5 % | **8,2 %** |
| lettura: suona italiano | 25,1 | 26,8 | 25,0 |
| arie: regolarità delle armoniche alte | **0,45-0,49** | 0,62 | **0,60** |
| canzoni: regolarità | 0,54-0,59 | 0,61 | 0,63 |
| note cantate che non escono | | 0-0,6 % | 0 % |

**Cause.**

1. **L'accento.** Nel complesso la lingua suona italiana quanto quella vera. L'accento sta nei dettagli: «sabato sera» → «sapato so rà», «vorrei» → «porrài», «muniti» → «munechi», «mattina» → «matina». Nello spettrogramma di «muniti» chi parla chiude prima della t; ogni conversione riempie la chiusura di fruscio, come una t inglese. Whisper ha imparato a scrivere: se in una b c'era voce, quanto è durata una doppia, lo indovina dalla parola, e nei suoi numeri «sabato» e «sapato» quasi si confondono. La rete completa il resto come nelle lingue che ha sentito di più.
2. **Il metallo.** Le note tenute escono con armoniche alte troppo regolari. Non è il vocoder (le stesse arie rifatte da lui: 0,36, più soffiate del vero) e non è la spinta (senza: 0,59). La rete non sa quanto soffio c'è nella voce di chi canta, perché nessuno glielo dice.
3. **Le note mancate** non mancano come altezza (0 su 346). Manca la continuità: su quattro esempi del proprietario la stessa rete **senza nessuno dei rimedi d'uso** prende 3,83 sulle interruzioni, con tutti insieme 2,88; colorazione 3,87 contro 3,36. Ognuno toglie 0,1-0,4: comandi che cambiano da un momento all'altro, e silenzio assoluto dove c'era una stanza.
4. **Il restauro** rifaceva la voce dalle sole parole, senza vedere la registrazione rovinata.

**Rimedi.**

- **Una finestra** (`mouth.py`, `seedvc.Window`): la rete vede come chi parla muove la bocca, tre istantanee ogni 12 ms, senza timbro né microfono, più tre numeri su quanto soffio c'è nella voce. I pesi della finestra partono da zero: una rete che non ci ha mai guardato va avanti come prima.
- Controllato prima di fidarsi: dalla finestra nuda la persona giusta su 60 si riconosce nell'85 % dei casi, con il travestimento delle lezioni nel 4 % (a caso 2 %). La finestra è a tempo con la voce: 0 righe di ritardo in 16 lezioni su 16, al massimo una nelle coppie vere.
- **L'ancora** trattiene solo il corso lento dello spettro (chi parla), non l'articolazione.
- **La gemella del restauro** (`--mend`) vede nella finestra lo spettrogramma della registrazione rovinata.
- **Nell'uso**: l'altezza continua dentro la chiusura di b, d, g se lì c'è voce (`bridged`), nelle pause resta la stanza della voce e le code si spengono da sole (`hush`), la guida verso la voce scivola invece di scattare (`glide`).

## 36. L'ottavo pilot: che cosa dà la finestra, che cosa costa, e quali comandi d'uso togliere (26 dicembre, primo pomeriggio)

`pilot-8`: 40 minuti da `soup-56`, con la finestra. Errore su persone mai sentite: lettura −3,0 %, recitato −5,3 %, il resto fra −0,5 e +1,2 %. È il primo pilot che scende sull'italiano di sconosciuti.

**Con i comandi di prima** (42 brani recitati, contro la versione ascoltata la mattina): consonanti perse 6,1 → 2,3 %, chiusure di b, d, g da −4,5 a −1,8 dB, ma somiglianza 0,604 → 0,574 e naturalezza 2,78 → 2,64. A finestra chiusa la somiglianza c'è (0,602) e le lettere sbagliate salgono da 4,7 a 6,3 %: la rete è sana, il prezzo è quello che vede.

**Cinque rimedi a confronto**, 21 brani recitati, stesse frasi, stesso caso:

| nell'uso | somiglianza | lettere sbagliate | UTMOS | NISQA |
|---|---|---|---|---|
| finestra aperta, nessun comando | 0,571 | 3,4 % | 2,84 | 4,04 |
| la spinta non spinge la finestra | 0,581 | **2,6 %** | 2,96 | 4,04 |
| la finestra si chiude dopo un terzo della strada | 0,587 | 3,4 % | 2,95 | **4,17** |
| **le due insieme** | **0,590** | 3,4 % | **2,99** | 4,02 |
| i movimenti portati nella bocca della voce voluta (mappa di Monge fra due nuvole gaussiane) | 0,572 | 4,4 % | 2,71 | 3,95 |
| il corpo di chi parla allungato fino al più vicino | 0,578 | 3,6 % | 2,82 | 3,98 |
| la versione della mattina, con tutti i suoi comandi | 0,609 | 4,0 % | 2,82 | 3,71 |

La mappa di Monge partiva dall'ipotesi che dalla finestra passasse il corpo di chi parla. Falsa: la distanza fra le due bocche andava da 4,12 a 0,03 e la somiglianza non si muoveva. Respinta. La prima cura è invece un errore mio trovato: nelle lezioni la domanda «senza niente» vedeva la finestra, nell'uso no.

**Un comando alla volta**, sopra le due cure:

| comando | che cosa fa al parlato | deciso |
|---|---|---|
| altezza solo dove è certa (`strict`) | somiglianza −0,027, lettere 3,4 → 4,2 %: toglie voce debole ma vera | solo nel canto, dove non costa niente e i respiri restano puliti |
| guida verso la voce (1,0) e consonanti a metà strada | somiglianza +0,013, naturalezza −0,07 | tolta nel parlato; tre decimi nel canto |
| colore della registrazione (`tone`) | niente | tolto |
| crescendo di chi esegue | niente nel parlato; nel canto la dinamica passa da 0,84 a 0,99 | resta |

**Contro la versione della mattina**: recitato 4,0 → 3,2 % di lettere sbagliate, NISQA 3,71 → 3,99, somiglianza 0,609 → 0,590; lettura NISQA 3,17 → 3,42, somiglianza 0,790 → 0,771; canzoni SingMOS 4,26 → 4,38 (vere 4,54), continuità 4,10 → 4,25 (vere 4,26), somiglianza uguale; arie, consonanti perse 17 → 6 %.

**Il metallo non è guarito**, e la finestra non c'entra: i tre numeri del soffio la rete li ignora (arie 0,608 con e senza). Si vede nello spettrogramma: il contrasto fra un'armonica e il vuoto accanto è troppo alto.

| canzoni, dB | 1-2 kHz | 2-3,5 kHz | 3,5-6 kHz |
|---|---|---|---|
| cantanti veri | 4,6-4,9 | 3,2-3,5 | 2,6-2,7 |
| noi | 5,7 | 4,3 | 3,1 |

Rimettere il soffio di chi canta, istante per istante, si può fare in forma chiusa: se una voce si somiglia per `p` da un periodo all'altro e la nostra per `q`, basta scambiare la parte `1 − p/q` con rumore dello stesso spettro. Le arie vanno da 0,608 a 0,460 (cantanti 0,489) senza cambiare intensità. Ma il giudice del canto dà 3,68 invece di 3,76 (vere 3,73). **Ha deciso l'orecchio del proprietario**, su un falsetto e un vibrato: meno metallica è la voce com'è, senza soffio aggiunto; l'altra non è male. Il soffio resta spento e si può aggiungere con il pomello Breath Preservation. E la misura `regular` non è quello che lui sente come metallo: sul canto conta SingMOS, che aveva detto come lui.

**Nelle lezioni che vengono** la finestra si chiude dopo un terzo della strada anche mentre la rete impara (`tune.SHUT`).

## 37. Quanto dura l'emozione: che cosa si sente, come si misura, quali cure reggono (26 dicembre, primo pomeriggio)

Verdetto sui dieci esempi del punto 36: metallo molto ridotto, qualcuno migliore, ma meno espressivi: in alcune parti la voce nuova copre l'emozione; nel canto si perde un po' di timbro; in qualche punto scoppietta; pronuncia da migliorare. E il difetto più difficile: l'emozione c'è, ma **non per tutta la sua lunghezza e pienezza**.

**La misura che mancava.** Il giudice delle emozioni guardava la frase una volta sola e diceva 0,77. Ora guarda finestre di 1,6 s ogni 0,4 s: quanta dell'emozione di chi parla resta (`full`) e per quanta parte del tempo ce n'è almeno due terzi (`long`). Versione della mattina: 55 % e 47 %.

**Che cosa si appiattisce** (curve lungo la frase, 21 brani recitati, contro quelle di chi parla):

| | intensità | **sforzo** (1,5-5 kHz contro 0,1-1 kHz) | brillantezza | soffio |
|---|---|---|---|---|
| resta, stamattina | 102 % | **67 %** | 98 % | 75 % |
| resta, `pilot-8` | 103 % | **72 %** | 99 % | 92 % |

Nelle arie la brillantezza si muove il 60 % del vero. Nel vibrato l'altezza oscilla come la sua (100 %), ma l'intensità solo al 41-77 % e la luce al 43-77 %: una voce vera pulsa in tutte e tre.

**Cure che reggono:**

| difetto | causa | cura | misura |
|---|---|---|---|
| la rabbia usciva calma | la regola dell'altezza toglieva 2 semitoni per prudenza | un rialzo di r semitoni vale r²/(r+1) | dell'altezza di un'emozione resta il 92 %, prima il 63; errore 2,64 → 2,29 semitoni; attori di EMOVO 73 → 94 % |
| scoppiettii | la rete ingigantisce i rumori di bocca: 0,004 → 0,013 | `clicks()`: nessuno scoppio più forte del suo, in quattro regioni | da 27 a 15 nei dieci esempi, il resto identico |
| meno emozione nei dieci esempi | l'esempio tagliato in un momento quieto (`ended`), messo alle 12:30 anche nel parlato | solo nel canto | 0,755 → 0,794 su quattro casi, 3,7 errori standard |
| timbro spento nelle arie | tolta la correzione del colore | rimessa (`tone` 0,8) | −3,4 dB sopra i 9 kHz; SingMOS 4,38 e 4,36: niente di perso |

**Una diagnosi sbagliata, corretta.** La tabella qui sopra sembrava dire che la rete appiattisce lo sforzo. Non è così: la sua ampiezza è uguale a quella di chi parla (4,9 e 5,0 dB sui singoli suoni, 2,5 e 2,7 sulle parole, 1,3 e 1,3 sulla frase); è la forma che combacia per 0,67. E due persone vere che leggono la stessa frase combaciano per 0,59. Ogni voce apre le vocali a modo suo: lì non mancava niente. Tutto quello che ho costruito per forzarlo (un filtro, una seconda passata, una guida a ogni passo della strada, una seconda finestra con la sua domanda nelle lezioni) ridà la curva e **toglie la persona**: somiglianza 0,574 → 0,542. Fuori dalla ricetta.

**Cure scartate dai numeri:** rimettere lo sforzo con un filtro sul suono finito (torna l'87 %, ma la qualità scende da 3,51 a 3,24); scegliere fra quattro tentativi il più vicino nello sforzo (emozione 0,80 contro 0,79); chiedere l'altezza solita anche a Whisper (errore uguale); la «r» che non vibra (vibra nel 95-97 % dei casi, 14-15 dB contro 14); l'ultima vocale mangiata (−0,3 dB).

**La pronuncia italiana**, cinque misure: lettere sbagliate 3,1 % (un attore vero 3,7), chiarezza di b, d, g dal 91,9 al 98,9 %, «r» vibrate, ultime vocali intere, lingua riconosciuta come fra madrelingua.

**Restauro.** `mend-1`, 40 minuti, la gemella che vede la registrazione rovinata: errore su sconosciuti −13 %; trenta registrazioni: NISQA 2,61 → 3,70 (stamattina 3,48, registrazioni buone 3,54), lettere sbagliate 12,4 % (stamattina 14,0, in ingresso 7,4). La persona però si allontana: 0,565 di somiglianza con la registrazione buona, quella rovinata ne ha 0,739. Guarire i 192 numeri dell'impronta (una mappa lineare da 1.500 coppie, 0,58 → 0,71) alza la qualità, non la somiglianza. Tenere l'originale dove è ancora buono (`believe`) è una vera scelta fra fedele e pulito:

| fiducia | persona | NISQA | lettere sbagliate |
|---|---|---|---|
| 0 | 0,561 | 3,79 | 11,2 % |
| 2 dB | 0,572 | 3,77 | 10,5 % |
| 4 dB | 0,593 | 3,52 | 10,7 % |
| 7 dB | 0,624 | 3,28 | 10,7 % |

## 38. Il banco serio, e dove siamo prima del nono pilot (26 dicembre, 15:15)

Un voto su ventuno frasi e un caso solo balla di 0,03. `panel`: 42 frasi recitate, due casi ciascuna, tutti i giudici insieme, differenze a coppie con il loro errore.

| | mattina (`soup-56`) | adesso (`pilot-8`, comandi corretti) | due attori veri |
|---|---|---|---|
| emozione che resta | 54 % | **68 %** (+2,0 errori) | 60 % |
| per quanta parte del tempo | 42 % | **54 %** (+1,8) | 39 % |
| lettere sbagliate | 5,0 % | **4,4 %** | 3,7 % |
| NISQA | 3,71 | **3,90** (+2,9) | 3,26 |
| rumore | 3,56 | **3,77** (+4,4) | 2,95 |
| somiglianza | **0,604** | 0,574 (−4,0) | 0,593 |

- **Inglese** (24 frasi): lettere sbagliate 1,1 %, NISQA 4,23 (vere 4,05), consonanti perse 1,5 %; somiglianza 0,696 contro 0,717.
- **Vibrato**: seguendo l'intensità di chi canta a 25 ms invece di 80 la pulsazione combacia per 0,86 (era 0,54) nelle canzoni e per 0,84 (0,55) nelle arie; qualità e SingMOS uguali entro l'errore.
- **Somiglianza**, l'unica voce rossa. Con la finestra chiusa è 0,602: la toglie quello che la rete vede. Nelle lezioni in cui uno dà la voce e un altro la frase la rete pubblicata, che è l'unica a dire come deve suonare, valeva solo per il corso lento dello spettro. Ora vale in ogni dettaglio per le righe con un'altezza, cioè per le vocali della voce voluta, e solo per il corso lento sulle consonanti, dove la finestra serve.

**La media dei pesi, di nuovo** (15:43). `half8`, metà fra `soup-56` e `pilot-8` (la finestra è quella di `pilot-8`), sullo stesso banco contro `pilot-8`: somiglianza 0,574 → 0,581 (+2,9 errori), continuità 3,87 → 4,04 (+2,4), naturalezza 2,86 → 2,88, emozione e lettere uguali, NISQA 3,90 → 3,80 (−3,1). È la base del nono pilot.

**Restauro, le parole.** Una mappa lineare guarisce anche quello che Whisper sente in una registrazione rovinata (distanza 0,141 → 0,117, il decimo peggiore 0,33 → 0,25), ma le lettere sbagliate restano 13,6 % contro 13,7: non vengono da lì. Scartata. (Conclusione sbagliata: vengono proprio da lì, punto 45.)

**Scartate dopo il banco e tolte dal codice del plug-in**: guida dello sforzo, seconda finestra, parole guarite.

**Quanto è simile alla persona, contro una sua registrazione vera** (16:04). Sul banco del recitato c'è anche la persona voluta che dice davvero la stessa frase con la stessa emozione. `half8` contro quella: somiglianza 0,581 contro 0,593 (−0,6 errori: non si distinguono), lettere sbagliate 4,5 contro 3,7 % (0,8 errori), emozione di chi recita 67 contro 60 % (un altro attore la fa a modo suo), qualità NISQA 3,80 contro 3,26, naturalezza 2,88 contro 2,81. I 0,604 della versione della mattina erano sopra quelli di una registrazione vera, perché restava vicina all'umore dell'esempio.

**L'ancora sulle vocali** (15:54). Stesse lezioni, stessi 529 passi da `pilot-8`: tenere ogni dettaglio delle vocali vicino alla rete pubblicata dà somiglianza 0,560, tenerne solo l'andamento lento 0,572 (3,4 errori); sforzo e lettere peggiori con la prima. Scartata.

**Italiano cantato** (`canto`: 36 brani, tre cantanti di GTSinger mai studiati, un'estrazione). La versione della mattina con le impostazioni di allora contro `half8` con quelle di adesso: canto (SingMOS) 3,875 → 3,927 (+1,9 errori), sforzo 0,609 → 0,640 (+3,3), brillantezza 0,508 → 0,587 (+4,6), pulsazione della luce nel vibrato 0,474 → 0,508 (+2,2), NISQA 3,73 → 3,81 (+1,6), lettere diverse da quelle di chi canta 30,7 → 29,9 %, somiglianza 0,454 → 0,451 (−0,8).

**La catena del plug-in dopo la pulizia** (16:06): voce con la finestra, gemella e fiducia, sul processore, dal file dei pesi al suono: esce con 0; PyTorch contro ONNX al più 7,1e-5.

## 39. Quanto di un training è caso (26 dicembre, 16:14-16:38)

**La misura.** Tre pilot da 40 minuti partiti dalla rete pubblicata, ognuno con le sue lezioni a caso, cambiano i pesi in direzioni che concordano per 0,23-0,25 (coseno su 98 milioni di pesi). I pilot 5, 6 e 8, partiti più avanti, concordano per 0,03-0,07.

**La cura che non ha funzionato.** Tenere, direzione per direzione, solo quello che una corsa ritrova nelle altre (`zvista/agree.py`: valori singolari pesati su una corsa che non li ha scelti; su un caso con la verità nota l'errore scendeva da 1,03 a 0,37). Sui pilot veri, su persone mai studiate: **+4,8 % di errore** contro la media semplice delle stesse tre corse. Quello che le corse non condividono non è solo caso: ognuna impara cose utili per strade sue. Scartata; resta la misura.

**Dove sta il punto migliore.** `tools/mixes.py` misura in mezzo minuto qualunque media di reti sugli stessi 72 gruppi di pezzi di persone mai studiate. Lungo la linea fra la rete pubblicata (+9,3 %) e la media dei primi tre pilot (0) il minimo cade a 1,04 volte la strada fatta: né troppo né poco. Fra `soup-56` (+0,5 %) e `pilot-8` (0) cade a 0,54: **la metà, `half8`, −1,35 %**. Una corsa sola dal punto di partenza vale in media +2,4 % rispetto alla media di tre.

**La velocità.** 529 passi da `pilot-8`: a 2e-5 +2,9 % (+3,9 sui pezzi della corsa), a 6e-6 +0,5 %, con lo stesso guadagno iniziale. Da qui in poi le lezioni della voce vanno a 1,2e-5, e alla fine di ogni corsa si tiene la migliore di quattro medie: la fine, quasi tutta la strada, e ognuna delle due a metà con la rete di partenza.

**L'impronta fra due persone** (`--person`): la persona voluta, nell'umore di chi recita, chiesta anche quando nessuno sa la verità. Emozione 64,6 → 73,2 % (+1,8 errori), umore +1,6; somiglianza secondo un altro giudice 0,572 → 0,561 (−2,6), naturalezza −2,0. Uno scambio, non un guadagno: spenta.

## 40. Pilot 9, e quanto vale il giudice delle lettere nel canto (26 dicembre, 16:52-17:40)

**Il nono pilot** (`pilot-9`, 3.590 passi da `half8` a 1,2e-5, finestra chiusa dopo un terzo della strada anche nelle lezioni). Sugli stessi 72 gruppi di pezzi di persone mai studiate, errore contro `half8` e, fra parentesi, errori standard: letture −0,4 % (2,7), recitato −0,8 (7,8), canto −0,7 (1,5 e 3,1), inglese −0,1 (1,6), altre voci 0,0. Contro `pilot-8`: −1,0, −1,4, −2,2, −2,5, −3,6, −2,0 %. Nessun gruppo peggiora; il passo è piccolo, la voce è vicina a quello che queste lezioni possono dare. Fra le quattro medie ha vinto quella a metà fra la fine e la partenza.

**Nel canto il giudice delle lettere non vale.** Su 36 brani italiani le lettere diverse da quelle di chi canta sono il 12 % per il solo vocoder e il 30 % per noi: sembrava un difetto di pronuncia. Ma lo stesso cantante vero che ricanta le stesse parole ne cambia il 40 % (mediana di 35 coppie). Il giudice ha studiato il parlato. Le nostre 30 % sono meno di quelle di una seconda ripresa vera; per il canto conta la nitidezza (81,6 contro 88,5 di chi canta e 84,9 del solo vocoder).

**Canzoni** (12, voci mai studiate), `soup-56` con le impostazioni della mattina contro `half8` con quelle di adesso: SingMOS 4,18 → 4,25, NISQA 4,05 → 4,26 (+2,3 errori), sforzo +3,3, pulsazione di volume +2,0, somiglianza 0,674 → 0,669 (−1,6).

**Plug-in contro laboratorio nel canto**, sulla scheda, quattro canzoni: altezza a 0,03 semitoni, volume a 0,08 dB, somiglianza 0,681 e 0,671, qualità 3,48 e 3,53.

## 41. Restauro: prima, non fare danni (26 dicembre, 17:00-18:10)

**Il difetto.** Distanza dalla registrazione buona, in dB dello spettrogramma, trenta casi. Le quindici registrazioni meno rovinate: 4,2 com'erano, **8,0 rifatte dalla gemella**. La peggiore metà: 17,4 → 10,9. La rete rifaceva anche il sano, e la regola di prima (credere al vecchio dove i due vanno d'accordo entro 2 dB) non se ne accorgeva.

**Il medico** (`doctor.py`, 2,6 milioni di numeri, 1.826 passi in 6 minuti). Legge lo spettrogramma e dice di ogni punto quanti dB disti da quello buono. Su persone mai studiate: detto sotto 1,5 dB, trovato 1,6; fra 1,5 e 3, 2,6; 3-6, 4,4; 6-12, 7,5; 12-24, 15,1; oltre, 21,0.

**Il colore del microfono** la gemella lo stima con 6 dB di errore. Toglierlo tutto allontana il sano (5,5 dB invece di 4,3): sotto 4 dB non ci si crede, del resto si tolgono 4 dB in meno.

**Quanto tenere.** a: quanto può essere rovinato un punto ed essere ancora creduto a metà. Trenta casi; lettere sbagliate su dodici letture italiane:

| | NISQA | naturalezza | persona | lettere, 12 letture italiane |
|---|---|---|---|---|
| rovinata | 2,61 | 1,75 | 0,735 | 7,7 % |
| tutta rifatta (`mend-1`) | 3,74 | 2,56 | 0,613 | 11,3 % |
| a = 7 dB | 2,98 | 2,12 | 0,76 | 7,9 % |
| a = 4 dB | 3,35 | 2,25 | 0,73 | 8,8 % |
| a = 2,5 dB | 3,53 | 2,34 | 0,70 | 9,7 % |
| registrazioni buone | 3,54 | 2,56 | 0,751 | |

Nel mezzo della manopola 3,5 dB. In dB il migliore sarebbe 7, ma il rumore fra un'armonica e l'altra si sente molto prima.

**L'onda resta l'onda** (`splice()`). Dove la registrazione è sana suona proprio lei, non una copia del vocoder: stessi voti, intonazione più vicina (6,9 centesimi invece di 11,6). Una canzone non rovinata esce dal plug-in quasi com'era: quello che cambia sta 21 dB sotto. Non identica, perché il medico non è mai certo del tutto. Provato e scartato: rimettere a posto il sano dopo ogni passo della strada; la rete continua il rumore che ci è rimasto (NISQA 2,66 invece di 2,94). Provato e scartato: tenere meno dove il vecchio suono è più forte.

**La gemella era già al fondo della sua strada**: lungo la linea dalla partenza a `mend-1` il minimo cade a 0,90. Altri 40 minuti delle stesse lezioni non avrebbero dato niente. Nelle nuove (`--where`) un punto conta quanto è rovinato, perché solo lì, nell'uso, si prende la sua risposta.

## 42. Esame dei due pilot, brani lunghi, paura e sorpresa (26 dicembre, 18:45-20:01)

**La voce, `pilot-9` contro `half8`** (stesse impostazioni; fra parentesi errori standard).

| Materia | Che cosa cambia |
|---|---|
| recitato italiano, 42 × 2 | lettere sbagliate 4,5 → 4,3 % (attore vero 3,7), NISQA 3,80 → 3,86 (+1,7), somiglianza 0,581 → 0,579 (vera 0,593), sforzo rimasto 0,745 → 0,731 (−2,3) |
| letture italiane, 16 | lettere 3,2 → 3,0 % (+2,2), NISQA 3,31 → 3,45 (+2,1), somiglianza 0,773 |
| inglese, 24 | pari: NISQA 4,24 → 4,27, somiglianza 0,704 → 0,702 |
| canzoni, italiano cantato, arie | pari: SingMOS 4,25 → 4,22, 3,927 → 3,931, 3,71 → 3,69; somiglianza 0,669 → 0,667, 0,451 → 0,456 (+2,1), 0,484 → 0,485 |

Contro la versione della mattina (`soup-56`), nel recitato: lettere 5,0 → 4,3 %, NISQA 3,71 → 3,86, emozione 54 → 66 %, per il 42 → 48 % della durata; somiglianza 0,604 → 0,579, cioè da sopra a dentro l'errore di una registrazione vera.

**Il restauro.** Trenta registrazioni rovinate. Con la regola del medico e, sulle consonanti, 2,8 volte più indulgenza:

| | NISQA | naturalezza | persona | lettere sbagliate | consonanti perse |
|---|---|---|---|---|---|
| in ingresso | 2,61 | 1,75 | 0,735 | 7,4 % | 24 % |
| `mend-1`, tutto rifatto | 3,74 | 2,56 | 0,613 | 13,7 % | 8 % |
| `mend-2`, tutto rifatto | 3,82 | 2,53 | 0,62 | 13,2 % | 8 % |
| `mend-2`, 3,5 dB ovunque | 3,40 | 2,28 | 0,72 | 11,5 % | 5 % |
| **`mend-2`, 2,5 dB, 7 sulle consonanti** | 3,45 | 2,30 | 0,71 | **10,6 %** | 5 % |

Sulle dodici letture italiane: in ingresso 7,7 %, tutto rifatto 11,3 e 10,4 %, ora **8,2 %**. Le nuove lezioni (`--where`) hanno tolto l'1,3 % di errore nei punti rovinati (6,3 errori standard); il resto del guadagno viene dall'uso. I danni dell'esame sono dello stesso tipo di quelli delle lezioni.

**Un difetto trovato confrontando plug-in e laboratorio**: nel canto rovinato il plug-in dava alla gemella solo le altezze certe, mentre nelle lezioni le sente tutte. Un quinto dell'altezza di un vocalizzo usciva sbagliato. Corretto.

**Brani lunghi, nel plug-in** (circa un minuto, prima volta). Tre monologhi di dodici frasi con l'umore che cambia ogni due, 36 frasi: somiglianza 0,575 (l'attore voluto, dal vero, 0,589), oscillazione fra una frase e l'altra 0,094 contro 0,110; stesso umore 0,78 contro 0,54; resta il 68 % dell'emozione di chi recita, come nelle frasi corte; niente cala verso la fine. Due letture di un minuto: somiglianza 0,77 e 0,78, oscillazione 0,02. Tempo: 62 s di parlato in 97 s su una RTX 2060.

**Paura e sorpresa.** Sul banco, sei frasi l'una, sembravano perdersi (44 e 16 %). Su altre quaranta: paura 77 % (l'attore vero 58), sorpresa 54 % (48). Era il caso di un campione piccolo.

**La prova generale** (20:02-20:19): `ML/tools/final.sh rehearsal`, con corse da un minuto. Sei corse, una fermata a metà con il file `pause` e ripresa dallo stesso passo, le due medie, la scelta. Con corse così brevi nessuna media della voce era meglio di `pilot-9`, e lo script ha tenuto `pilot-9`: la sicura funziona. Senza `runs/ordered` si rifiuta di partire.

## 43. Pilot 10: il canto italiano di GTSinger nelle lezioni (26 dicembre, 20:36-22:14)

Per decisione del proprietario. `pilot-10`: 3.596 passi da `pilot-9`, il 16 % delle lezioni è canto italiano (soprano e primo basso di GTSinger); il secondo basso e quattro canzoni restano fuori.

**Errore su persone mai studiate**, contro `pilot-9` (errori standard): canto italiano del basso mai sentito −1,3 % (8,1), letture −0,4 (5,4), recitato −0,6 (5,3), inglese −0,3 (2,2), vocalizzi e altre voci pari, altri cantanti +0,3 (2,0). Il basso ha un errore molto più alto degli altri gruppi (0,71 contro 0,48-0,59), prima e dopo: è il tipo di voce, non la mancanza di italiano nelle lezioni.

**I suoni.**

| | SingMOS | nitidezza delle lettere | somiglianza | altro |
|---|---|---|---|---|
| basso mai sentito, 36 brani × 2 | 3,643 → 3,685 (+1,9) | 76,7 → 76,6 | 0,470 → 0,464 (−2,4) | sforzo −2,2 |
| quattro canzoni mai studiate, 36 brani | 4,122 → 4,152 (+1,4) | 76,4 → 76,8 (+1,1) | 0,420 → 0,410 (−4,0) | b d g e p t c più nitide (+2,1, +2,4) |
| canzoni fra voci cinesi, 12 | 4,221 → 4,261 (+1,2) | | 0,667 → 0,666 | NISQA +1,8 |
| recitato, 42 × 2 | | lettere sbagliate 4,3 → 4,5 % (−0,7) | 0,579 → 0,577 | pari |
| letture, 16 | | 3,0 → 3,2 % (−1,1) | 0,773 → 0,761 (−4,4) | |
| inglese, 24 | | | 0,702 → 0,703 | pari |

Un guadagno piccolo nel canto, un soffio di somiglianza in meno. Il training definitivo parte dalla media dei due (`duo-10`), che non peggiora nessun gruppo.

**Dove si perde la nitidezza del canto.** Chi canta 90, il solo vocoder 85, noi 77. Non per l'ottava (chi sale di un'ottava 78,0, chi resta 74,8). Dipende dall'esempio della voce: 80,7 se la persona voluta nell'esempio *parla*, 76,5 e 72,7 se fa vocalizzi. Una voce di cui la rete ha sentito solo vocali non le insegna le consonanti: nelle registrazioni di una voce conviene che ci siano anche parole.

**Spingere di più nelle canzoni** (`push` 1,0 invece di 0,7; 36 brani mai studiati): SingMOS 4,152 → 4,220 (+3,4 errori), rumore +1,7, NISQA +1,1, somiglianza +1,5, nitidezza +0,7. Meglio in tutto: è la regolazione delle canzoni, nel laboratorio e nel plug-in. Provate e lasciate: finestra aperta fino in fondo (rumore −3,2), niente mezzo passo indietro sulle consonanti (pari), niente guida verso la voce (somiglianza −2,4).

**La partenza del definitivo** (`duo-10`, media dei due). Dodici canzoni contro `pilot-9`: qualità +2,4 errori, continuità +2,6, rumore +3,0, SingMOS pari; con la spinta a 1,0 SingMOS 4,234 → 4,313 (+1,9). Sedici letture: somiglianza 0,773 → 0,768 (−2,9), naturalezza −1,9, lettere 3,0 → 3,1 % (−1,0). Meglio nel canto, un soffio sotto nelle letture.

## 44. Il training definitivo (27 dicembre, dalle 2:42)

Ordine del proprietario alle 2:42. `ML/tools/final.sh`: tre corse da un'ora per la voce, tre per la gemella del restauro, ognuna con un caso suo, e la media di ogni terna. Nelle lezioni entrano tutti e tre i cantanti italiani di GTSinger (289 minuti); 28 brani di quattro canzoni restano fuori.

**La voce.** 5.692, 5.699 e 5.741 passi da `duo-10`, 61 minuti l'una, 4,7 GB. Errore su persone mai studiate, con più pezzi di quelli che vede ogni corsa da sola (fra parentesi errori standard, pezzi appaiati):

| | letture | recitato | vocalizzi | altri cantanti | canto italiano | inglese | altre voci | in media |
|---|---|---|---|---|---|---|---|---|
| **la media delle tre fini** (tenuta: `final`) | −1,2 % (11,7) | −2,4 % (4,9) | −0,6 % (1,5) | −0,2 % (0,9) | −4,4 % (8,2) | −1,5 % (4,9) | −1,1 % (3,9) | **−1,63 %** |
| con un quarto della partenza | −1,1 | −2,0 | −0,7 | −0,3 | −3,6 | −1,3 | −1,0 | −1,41 % |
| con metà della partenza | −0,8 | −1,4 | −0,6 | −0,3 | −2,6 | −1,0 | −0,8 | −1,06 % |

Ogni corsa da sola peggiorava qualcosa (vocalizzi fino a +2,3 %, cantanti fino a +2,0 %); la loro media non peggiora nessun gruppo. È quello che ci si aspetta se le tre strade hanno in comune quello che le lezioni insegnano e di diverso il caso. Il canto italiano qui sono altre canzoni degli stessi tre cantanti, non cantanti nuovi.

**Il restauro.** Tre corse da un'ora da `mend-2`, 6.120, 6.094 e 6.173 passi, 4,4 GB. Errore su registrazioni rovinate di persone mai studiate, con gli stessi pezzi per tutte:

| | errore | all'inizio della strada, dove si decide che cosa si dice |
|---|---|---|
| **la media delle tre fini** (tenuta: `final-mend`) | **−4,8 %** (9,2 errori standard) | −9,0 % |
| con un quarto della partenza | −4,0 % | −7,1 % |
| con metà della partenza | −2,9 % | −4,8 % |

Ogni corsa da sola, sui suoi pezzi, fra −3,6 e −4,9 %.

**L'esame della voce, e la scelta.** Regola scritta prima di vedere i numeri: la rete nuova entra nel plug-in solo se in nessuna materia perde più di quanto si comincia a sentire (somiglianza 0,01, lettere mezzo punto, NISQA 0,05, SingMOS 0,03) oltre due errori standard. `final` contro `pilot-9`, la versione che piace al proprietario; `final-half` è la media dei pesi delle due. Fra parentesi errori standard, frasi appaiate:

| | `pilot-9` | `final` | `final-half` |
|---|---|---|---|
| recitato italiano (42 frasi, due casi): sforzo che segue chi recita | 0,680 | 0,704 (+4,2) | 0,693 (+3,8) |
| emozione che resta; per quanta parte del tempo | 66 %; 48 % | 67 %; 52 % | 66 %; 49 % |
| lettere sbagliate; NISQA; somiglianza | 4,3 %; 3,86; 0,579 | 4,3; 3,86; 0,578 | 4,8 (−2,0); 3,90; 0,578 |
| letture italiane (16): somiglianza | 0,773 | **0,756 (−5,5)** | 0,765 (−3,4) |
| NISQA; sforzo | 3,45; 0,666 | 3,31 (−1,9); 0,686 (+4,1) | 3,41 (−0,8); 0,675 (+3,2) |
| canzoni italiane mai studiate (36): SingMOS | 4,175 | 4,255 (+3,1) | 4,229 (+3,0) |
| lettere sbagliate; somiglianza | 27,7 %; 0,423 | 25,4 (+2,0); 0,413 (−2,3) | 27,1 (+0,8); 0,420 (−1,2) |
| canzoni (12): qualità del suono; somiglianza | 3,49; 0,671 | 3,62 (+2,5); 0,664 (−1,8) | 3,55 (+2,4); 0,669 (−1,0) |

`final` è più espressiva e canta meglio, ma nelle letture perde 0,017 di somiglianza: fuori dalla regola. A metà strada la perdita scende sotto quello che si sente e quasi tutti i guadagni restano. **Nel plug-in va `final-half`** (file `natural_v1.safetensors`). Il guadagno è piccolo, come previsto al punto 5 del piano. L'errore che la rete vede su persone mai studiate non aveva detto niente della somiglianza persa: scegliere solo da lì avrebbe scelto male.

## 45. Le parole perse nel restauro: colpa dell'orecchio, curata in parte (27 dicembre, 8:58-11:20)

**Il difetto.** Una registrazione rovinata, rifatta, a volte perde parole che prima si capivano. La peggiore passava da 5 a 59 lettere sbagliate su cento.

**La causa**, cercata togliendo un sospetto alla volta (quella registrazione, con una sola delle cose che la rete riceve presa dalla registrazione buona):

| preso dalla registrazione buona | caso 28 | caso 18 |
|---|---|---|
| niente: com'era | 59 % | 27 % |
| **le parole che sente Whisper** | **0 %** | **0 %** |
| l'altezza | 61 % | 32 % |
| quello che vede dalla finestra | 47 % | 27 % |
| l'esempio | 63 % | 27 % |

La gemella fa quello che le si dice. Le si diceva la cosa sbagliata: Whisper small, da cui prende le parole, sente male quello che è passato per un amplificatore in distorsione, un telefono, una riduzione del rumore. **Il punto 38 diceva il contrario** («non vengono da lì»), e sbagliava: una mappa lineare aveva avvicinato quei numeri del 17 % senza cambiare le lettere, era troppo poco, e il giudice non era buono.

**Il giudice.** Le lettere le contava lo stesso Whisper small che sbaglia ad ascoltare; su due suoni quasi uguali passava da 6 a 45 %. Ora giudica Whisper large v3 turbo (`ML/tools/words.py`), che non fa parte di nessun motore, in due modi: le lettere sbagliate del testo che trova più probabile, e **quanto è sicuro** delle parole giuste (media del logaritmo della probabilità di ogni pezzo di parola, per cento; 0 è il massimo). Il secondo non ha ricerche che si perdono: suoni simili, voti simili. Anche lui a volte lasciava fuori intere frasi o ne ripeteva una all'infinito: il testo vero è, fra tutti quelli che ha mai scritto per una registrazione, il più probabile su quella buona, senza le ripetizioni. Finché cambiava da una tabella all'altra, le lettere sbagliate della stessa versione andavano da 7 a 11 %.

**La cura** (`ML/tools/heal_words.py`, 35 minuti): una copia dell'ascoltatore di Whisper small impara a sentire nella registrazione rovinata quello che l'originale sente in quella buona. Su persone mai studiate la distanza scende del 43 % (0,359 → 0,204), nel decimo peggiore del 45 %. Diciotto registrazioni rovinate con parole:

| | lettere sbagliate | sicuro delle parole giuste |
|---|---|---|
| com'erano | 5,5 % | −33 |
| registrazioni buone | 0 | −17 |
| `mend-2`, nel plug-in fino a ieri | 9,4 % | −58 |
| `final-mend` | 7,3 % | −56 |
| `final-mend` con l'orecchio curato | 7,2 % | −49 |
| **`mend-half` con l'orecchio curato**, ora nel plug-in (punto 47) | **6,3 %** | **−49** |
| `final-mend` con le parole della registrazione buona: il massimo possibile | **2,4 %** | **−24** |

L'orecchio da solo migliora di poco, e quasi tutto in una registrazione (la 28: da 28 a 7 % di lettere sbagliate); il resto viene dalla gemella. L'ultima riga dice quanto resta da guadagnare: con le parole giuste il restauro si capirebbe **meglio** della registrazione da cui parte.

**Solo per il restauro.** Provato anche come orecchio unico: con chi recita lettere un po' meglio (4,8 → 3,8 %), ma l'intensità dell'emozione scende (66 → 61; con `final` 67 → 65). Chi impara a indovinare il numero giusto sta più vicino alla media. Le voci restano all'orecchio originale. Dove chi parla è registrato male, senza restauro acceso: lettere sbagliate 18,7 → 14,4 %, quindi conviene accendere Restoration, che lo usa.

**Provato e scartato: un ascoltatore più grande.** Whisper large in quelle registrazioni le parole le scrive bene. Una rete di quattro strati che traduce quello che lui sente nei numeri di Whisper small non ha tolto niente alla distanza (0,204 → 0,204 in 632 passi). Quello che gli fa scrivere le parole giuste non è l'orecchio, è la conoscenza della lingua, che sta nella metà che scrive. La strada che resta è dire alla rete **il testo**: scritto da Whisper large o corretto da chi usa il plug-in. Costa un file da 1,6 GB in più: decisione del proprietario.

## 46. Tre tentativi e la cucitura: scartati (27 dicembre, 10:41-11:08)

In qualità High il plug-in faceva ogni frase tre volte e teneva quella in cui Whisper sentiva meglio le parole (punto 22 e seguenti: allora salvava le frasi uscite male). Con le reti di adesso, 38 frasi italiane fra canzoni, recitato e restauri, lettere sbagliate secondo un giudice estraneo:

| | canzoni | recitato | restauro | insieme |
|---|---|---|---|---|
| un tentativo | 27,4 | 5,0 | 6,1 | 12,4 |
| il migliore di tre, scelto dal motore | 26,9 | 5,6 | 6,0 | **12,5** |
| il migliore di tre, scelto da Whisper large | 26,2 | 3,0 | 5,7 | 11,2 (−1,4 errori) |
| il migliore di tre per chi giudica | 20,3 | 2,8 | 4,2 | 8,8 |

Il triplo del tempo per niente: tolto. Le frasi che uscivano rovinate del tutto non ci sono più.

**La cucitura** voleva prendere di ogni istante il tentativo migliore (la strada meno cara fra tutti, Viterbi: distanza dalle parole più il costo di ogni passaggio, e un'ultima passata del vocoder). Funzionava come calcolo, le parole erano più vicine per l'orecchio del motore (0,10 → 0,09), ma non per i giudici: recitato 5,6 → 5,9 % di lettere sbagliate, canzoni 26,9 → 25,5, restauro 6,0 → 6,3, NISQA −0,10, +0,10, +0,03, niente oltre due errori. Tolta dal codice.

**Tenere più registrazione dove le parole sono in dubbio**: con l'orecchio curato il dubbio scatta nell'1 % del tempo, e costa qualità (NISQA −2,6 errori). Scartato.

## 47. Registrazioni rovinate dalla vita, e la scelta del restauro (27 dicembre, 11:43-12:05)

Finora il restauro era stato provato solo su danni fatti da noi, gli stessi delle lezioni. `ML/tools/real.py`: 24 brani di lettori inglesi ripresi da un tablet o da un telefono in uffici, sale, camere e su balconi, con la stessa lettura in studio come verità (DAPS); e 24 italiani che si sono registrati da soli con il telefono, i peggiori per NISQA fra quelli mai studiati (Emozionalmente).

| tablet e telefoni in stanze vere (24) | NISQA | naturalezza | rumore (5 = nessuno) | interruzioni | persona | lettere sbagliate | sicuro delle parole |
|---|---|---|---|---|---|---|---|
| com'erano | 2,19 | 2,41 | 1,70 | 4,31 | 0,830 | 1,5 % | −17 |
| `mend-2`, nel plug-in fino a ieri | 3,19 | 3,09 | 3,90 | 4,01 | 0,667 | 5,2 % | −36 |
| `final-mend` con l'orecchio curato | **2,88 (−4,1)** | 3,05 | 3,91 | 4,18 (+2,1) | 0,685 (+2,6) | 4,0 % (−1,9) | −32 |
| **`mend-half`**, la media delle due, con l'orecchio curato | 3,14 (−0,8) | 3,11 (+1,0) | 3,94 | 4,21 (+2,6) | 0,681 (+2,4) | 4,4 % (−1,3) | −34 |
| lo studio | 4,42 | 4,27 | 4,51 | 4,71 | 1 | 0 | −9 |

(Fra parentesi errori standard contro `mend-2`.) La stessa regola del punto 44: `final-mend` perde 0,3 di qualità, quindi non entra; a metà strada la perdita sparisce e restano persona, continuità e parole. **Nel plug-in va `mend-half`.** Sui nostri danni finti le due sembravano uguali (3,47 e 3,43): l'esame su danni veri era quello che mancava.

Sui trenta danni finti, `mend-half` con l'orecchio curato contro `mend-2`: lettere sbagliate 9,4 → 6,3 % (com'erano: 5,5), persona 0,704 → 0,717 (+2,4), consonanti perse 5,2 → 4,3 %, naturalezza 2,33 → 2,35, NISQA 3,47 → 3,39 (−1,3), interruzioni 4,14 → 4,07 (−1,7).

**Che cosa dice in tutto.** Il rumore se ne va quasi tutto, la voce suona più naturale. Ma la persona si allontana (0,83 → 0,68) e qualche parola si perde (1,5 → 4,4 %). Una stanza che rimbomba è il danno più difficile: è anche quello che il proprietario ha assegnato a ZYGOTE REPAIR. Tirare di più verso la voce (`v0.3`) non riporta la persona e toglie naturalezza: scartato.

**Gli italiani al telefono** restano quasi com'erano: NISQA 2,83 → 3,06, persona 0,69 → 0,70, lettere 4,4 → 4,9 %, naturalezza uguale. Il medico li trova sani, e in gran parte lo sono: manca la parte sopra gli 8 kHz, il resto è la loro voce.

**Brani lunghi, nel plug-in** (otto da circa un minuto, gli stessi del punto 42), reti di ieri contro reti di adesso: somiglianza dei tre monologhi 0,575 → 0,570 (l'attore vero 0,589), lettere sbagliate 3,1 → 2,5 %, emozione che resta 68 → 63 % (36 frasi; sul banco, 84 frasi, è uguale: 66 e 66), letture 0,775 → 0,775, strofe cantate 0,492 → 0,487; nessun calo verso la fine. Tempo: 63 s in 89 s su una RTX 2060.

**Inglese** (24 frasi, `final-half` contro `pilot-9`): pari; somiglianza 0,702 → 0,701, NISQA 4,27 → 4,30, naturalezza 3,87 → 3,81 (−1,8). **Canto** (`canto`, 36 brani): qualità 3,40 → 3,44 (+2,3), SingMOS 4,00 → 4,02; arie: pari.

**Prove finali**: 90.791 controlli nelle prove del motore, 3.687 in quelle del plug-in, 28 con le reti vere (una conversione e un restauro dal plug-in); il VST3 si apre in un host di prova, dà i parametri, salva e riapre lo stato uguale, elabora. Non provato in un DAW.

## 48. Chi scrive il testo: Whisper large v3 (28 dicembre)

Il proprietario ha chiesto il Whisper migliore. È large v3 completo (1,55 miliardi di pesi): dopo di lui OpenAI non ha più pubblicato pesi aperti. Confronto su registrazioni rovinate di cui si sa che cosa dicono (`ML/tools/scribes.py`): 72 fatte da noi con persone mai studiate (letture italiane e inglesi, canto italiano), 24 da tablet e telefoni in stanze vere, 24 italiani al telefono. Il testo giusto è quello che i due modelli scrivono uguale dalla registrazione buona, o quello noto; restano 78 registrazioni.

| lettere sbagliate su cento | large v3 | large v3 turbo | large v3 senza segni di tempo | turbo senza segni di tempo |
|---|---|---|---|---|
| tutte (78) | **4,0** | 5,1 (+2,7 errori) | 5,8 | 8,6 |
| letture italiane rovinate (20) | 3,1 | 4,6 | 4,6 | 14,7 |
| letture inglesi rovinate (18) | 3,7 | 5,3 | 4,4 | 9,9 |
| tablet e telefoni in stanze (15) | 1,3 | 2,5 | 7,7 | 1,3 |
| italiani al telefono (24) | 2,8 | 3,2 | 2,7 | 3,3 |

- Il grande sbaglia un quinto in meno del turbo. Si usa quello, 3,1 GB invece di 1,6.
- **I segni di tempo contano quanto il modello**: senza, dopo una pausa salta frasi intere.
- I numeri si scrivono in lettere («due anni», non «2 anni»): le cifre non dicono come suonano.
- Nel canto a cappella rovinato la prova non decide: una sola frase su dodici ha un testo su cui i due concordano.
- **Quando cade ogni parola**: dieci delle 640 «orecchie» di chi scrive guardano il punto in cui la parola si dice. Contro un giudice che sente le singole lettere (wav2vec 2.0 italiano, 636 parole): la fine di una parola è giusta entro 0,1 s in nove casi su dieci, l'inizio entro 0,3 s, perché la pausa prima di una parola conta con lei; nelle registrazioni rovinate è uguale (0,12 e 0,28).

## 49. Il restauro che legge il testo: il pilot (28 dicembre, 19:36-21:33)

`ML/zvista/told.py`, `ML/tools/tell_words.py`: 20,7 minuti di lezioni su 800 mezzi minuti. L'esame, contro il restauro che c'è nel plug-in (stessa rete, altro orecchio):

| | lettere sbagliate, 72 registrazioni rovinate con parole | lettere sbagliate, tablet e telefoni veri (24) | suoni sbagliati, le stesse 24 |
|---|---|---|---|
| nel plug-in adesso | 11,4 % | 4,1 % | 7,5 % |
| l'orecchio nuovo, senza testo | 11,2 % (−0,3) | | |
| col testo scritto da Whisper large | 10,7 % (−1,3) | **3,2 %** (−1,4) | 6,9 % (−1,8) |
| col testo corretto a mano | **9,8 %** (−1,5) | **2,9 %** (−1,8) | 6,7 % (−1,8) |

(Fra parentesi errori standard. Il giudice delle lettere, sulle stesse registrazioni, oscilla di mezzo punto da una volta all'altra.) Qualità, naturalezza e persona non cambiano.

- **Aiuta, e la correzione a mano aiuta di più.** Nessun modello dà certezza: la dà chi corregge.
- **Ha studiato troppo poco materiale**: sulle frasi delle lezioni sbagliava la metà che su quelle nuove. Servono almeno 4.000 mezzi minuti.
- **Senza testo peggiorava** di poco (distanza 0,192 → 0,200, +8 errori). Quindi l'orecchio che legge sta **accanto** a quello di prima (`restorer_told`), e lavora solo dove un testo c'è: senza testo il restauro resta uguale al bit.
- **L'orecchio non deve cambiare tanto quanto vuole**: con un quarto o metà del suo cambiamento, e tutto quello che dicono le lettere, sulle persone nuove va meglio (0,192 → 0,185 col testo di Whisper, 0,183 → 0,177 con quello giusto). Alla fine delle lezioni la misura giusta si sceglie così.
- Credere al testo più di quanto l'orecchio ha imparato: peggiora sempre. Rifare la frase tre volte e tenere quella in cui Whisper sente meglio le parole: 0,2-0,3 punti per il triplo del tempo. Scartati tutti e due.

## 50. Dal vivo: il pilot della rete a pezzi (28 dicembre, 20:50-21:47)

`ML/tools/teach_live.py`: 40 minuti, 434 frasi del motore dei file. L'errore su frasi mai studiate scende da 0,80 a 0,155 e alla fine scendeva ancora. 24 letture inglesi, voci mai studiate:

| | naturalezza (UTMOS) | NISQA | somiglianza (ECAPA) | lettere sbagliate |
|---|---|---|---|---|
| il motore dei file | 3,81 | 4,30 | 0,70 | 1 % |
| la rete a pezzi di 24 righe, 12 d'anticipo, quattro passi | 3,81 | 4,20 | 0,66 | 0 % |
| tutto il motore dal vivo, con l'orecchio pubblicato che riascolta tutto a ogni pezzo | 3,79 | 4,01 | 0,65 | 1 % |
| tutto il motore dal vivo, con l'orecchio a pezzi (20 minuti di lezioni) e il colore della voce | 3,72 | 4,11 | 0,64 | 1 % |

Il motore dei file guarda venti secondi della voce, quello dal vivo nove.

**L'orecchio a pezzi** (`ML/tools/stream_ear.py`, `quick-1`, 20 minuti). Quanto dista da Whisper small che ha sentito tutto, su persone mai studiate: con pezzi di 140 ms e 80 d'anticipo 0,63 → 0,24, con 280 e 120 0,51 → 0,20. Whisper originale che a ogni pezzo riascolta tutto il passato, senza futuro, sta a 0,32-0,48 e costa dieci volte tanto.

**Il tempo**, motore del plug-in su una RTX 2060, millisecondi per pezzo:

| | orecchio | altezza | guida | quattro passi | BigVGAN | volume e pause | in tutto | dura | dopo che è uscito |
|---|---|---|---|---|---|---|---|---|---|
| Natural | 4 | 9 | 1 | 50 | 55 | 8 | 131 | 279 | 13 |
| Natural Fast | 5 | 9 | 1 | 44 | 42 | 7 | 110 | 139 | 11 |

La prima stesura ne voleva 287 per 325 e 246 per 139: Natural Fast non stava in tempo.

**BigVGAN in 16 bit** su DirectML va quasi il doppio, e fino a 384 righe differisce da quello in 32 di 27-34 dB sotto il suono (0,04-0,12 dB nello spettrogramma). Da 512 righe in su, 262.144 campioni, dà rumore. Lo usa solo il motore dal vivo, che gliene chiede al massimo 46; i file restano in 32 bit.

**Quanto passato e quanto futuro servono**
- A BigVGAN 8 righe di futuro: la differenza dal suono intero sta 25 dB sotto. Con 4 sale a −13 dB e NISQA scende da 4,21 a 3,99. Di passato ne bastano 14.
- A RMVPE un secondo di passato: con 0,64, 0,96 o 2,24 secondi le note sbagliate sono le stesse (3,1 %, 3,2 %, 3,0 % nel parlato; 0,4, 0,3, 0,2 nel canto).

**Il motore in C++ è quello del laboratorio**: stessa rete, stesso rumore, stessa voce, i due risultati distano 1,6-1,8 dB, 2,0 con l'orecchio a pezzi; due giri del laboratorio con altro rumore 4,8-5,5.

## 51. Il training definitivo del dal vivo e del restauro col testo (28 dicembre, 22:39 - 29 dicembre, 9:30)

Otto passi su una RTX 2060, circa undici ore. Alle 8:10 è mancata la corrente: sette passi erano già su disco, l'ottavo aveva lavorato dieci minuti ed è ripartito da capo. Da allora ogni lezione tiene la rete ogni dieci minuti.

| rete | che cosa impara | passi | errore su persone mai studiate, prima → dopo |
|---|---|---|---|
| `quick-2` | l'orecchio a pezzi, registrazioni buone | 4.866 | 0,20-0,24 (pilot) → 0,184-0,222 |
| `quick-mend-2` | l'orecchio a pezzi, registrazioni rovinate | 4.867 | 0,319-0,354 |
| `live-2` | la voce a pezzi, da 4.000 frasi del motore dei file | 13.160 | 0,155 (pilot) → 0,139-0,141 |
| `live-mend-2` | il restauro a pezzi | 13.214 | 0,176-0,184 |
| `tell-a` | l'orecchio che legge, 4.000 mezzi minuti | 6.116 | 0,185 → 0,171 col testo di Whisper, 0,159 con quello giusto, 0,182 senza |

**La voce dal vivo**, tutto il motore a pezzi contro il motore dei file, voci mai studiate:

| | UTMOS | NISQA | somiglianza (ECAPA) | lettere sbagliate |
|---|---|---|---|---|
| 24 letture: motore dei file | 3,81 | 4,30 | 0,70 | 1 % |
| pilot, Natural | 3,72 | 4,11 | 0,64 | 1 % |
| **Natural** (24 righe + 12) | 3,86 | 4,09 | 0,65 | 1 % |
| **Natural Fast** (12 righe + 8) | 3,74 | 4,07 | 0,66 | 0 % |
| 42 frasi recitate, quasi tutte in italiano: motore dei file | 2,91 | 3,82 | 0,59 | 6 % |
| **Natural** | 2,85 | 3,67 | 0,54 | 8 % |
| 12 canti: motore dei file (SingMOS 4,29) | 2,01 | 4,28 | 0,67 | |
| **Natural** (SingMOS 4,16) | 1,79 | 4,00 | 0,64 | |

L'intonazione è uguale o migliore (8,3 contro 8,5 centesimi nel canto, 11,7 contro 13,6 nella recitazione) e l'emozione resta (0,40 contro 0,38). Il pezzo piccolo non sta dietro al grande.

**Il restauro dal vivo**, 24 registrazioni di tablet e telefoni in stanze vere e 24 italiani al telefono:

| | NISQA | UTMOS | rumore | colore | persona | lettere sbagliate |
|---|---|---|---|---|---|---|
| tablet e telefoni, come entrano | 2,19 | 2,41 | 1,70 | 3,57 | 0,83 | 1,5 % |
| restauro dei file | 3,14 | 3,11 | 3,94 | 3,93 | 0,68 | 4,0 % |
| **restauro dal vivo** | 3,44 | 3,28 | 4,21 | 4,30 | 0,63 | 6,8 % |
| telefonate, come entrano | 2,83 | 1,85 | 3,57 | 3,17 | 0,69 | 2,3 % |
| restauro dei file | 2,95 | 1,86 | 3,75 | 3,21 | 0,71 | 2,5 % |
| **restauro dal vivo** | 3,70 | 2,27 | 4,16 | 3,75 | 0,67 | 3,8 % |

Dal vivo pulisce di più e sbaglia di più: fino a tre lettere su cento oltre a quelle dei file, e un po' meno la persona. La differenza più grande fra i due è che nei file una piccola rete (`doctor`) dice punto per punto che cosa è rovinato, e quello che è sano torna com'era; dal vivo questa parte non c'è ancora, e tutto viene detto da capo. Per un lavoro da consegnare c'è la pagina FILE.

**Il restauro col testo.** Il giudice delle lettere (Whisper turbo) finora teneva per vero quello che scriveva lui dalla registrazione buona. Sull'italiano antico e sul canto sbaglia («vibracci» per «libracci», «Tig» per «Tita»), e dava torto a chi diceva la parola giusta: così il testo corretto a mano sembrava peggio di quello di Whisper (10,9 contro 9,5 lettere su cento, senza testo 11,5). `ML/tools/words.py --large` tiene per vero quello che Whisper large scrive dalla registrazione buona. 69 registrazioni rovinate:

| | lettere sbagliate | quanto il giudice crede alle parole giuste |
|---|---|---|
| senza testo | 17,9 | −78 |
| pilot, col testo di Whisper / con quello giusto | 16,5 / 15,0 | −73 / −61 |
| **definitivo, col testo di Whisper** | 16,3 (−2,3) | −71 (+3,6) |
| **definitivo, col testo giusto** | **13,2** (−3,8) | **−55** (+5,2) |
| la registrazione buona | 15,9 | −60 |

(Fra parentesi errori standard contro «senza testo».) Tablet e telefoni: 4,1 → 3,1 → 2,4 lettere su cento. Telefonate: uguali. Qualità, naturalezza e persona non cambiano.

- Una parola sbagliata nel testo viene detta sbagliata, e bene: il giudice dei suoni, che non sa parole, col testo di Whisper trova 1,5 suoni su cento in più diversi dalla registrazione buona (+3,1), con quello giusto no (+0,4, 0,6 errori). Quindi il testo si corregge; e senza testo il restauro è uguale al bit a quello di prima.

**Che cosa entra**: tutte e cinque. Nessuna sta dietro al pilot in nessuna materia, e il motore dei file non cambia.

## 52. Il plug-in vero, prima di pubblicare (29 dicembre, 11:09-12:03)

Due prove che nessuno aveva ancora fatto fino in fondo hanno trovato due difetti gravi. Tutti e due stavano fra una misura e l'altra: ogni parte, da sola, era a posto.

**L'installazione come la fa chiunque** (`[.install]`: dal file, impronta, numeri stesi, prova). Il plug-in chiedeva alla scheda i numeri del laboratorio entro l'uno per cento, e i grafi per le schede calcolano in 16 bit: il numero peggiore di una rete dista di più. Ogni scheda sarebbe stata rifiutata, scelto il processore, perso il dal vivo; e l'installazione si fermava lì, con otto reti su nove ancora da stendere. Adesso conta la differenza nel suo insieme:

| sulla scheda, radice della differenza quadratica media | |
|---|---|
| BigVGAN, RMVPE (32 bit) | 0,000001-0,00001 |
| medico, guide, CAMPPlus, reti della voce e del restauro | 0,001-0,02 |
| le orecchie, sul segnale finto della prova | 0,03-0,14 |
| le orecchie, su due voci vere di mezzo minuto | 0,015-0,020 |
| una rete rotta | 1 e più |

Il limite è 0,3. Se una scheda davvero non ce la fa, il resto si installa lo stesso, lavora il processore, e la pagina lo dice.

**Il tempo reale con l'orologio** (`[.card]`). Al punto 50 avevo misurato 110 ms per un pezzo da 139, ma prima di aggiungere la vista della bocca e il colore della voce, e non avevo rimisurato: erano diventati 142, più 11 dopo. Natural Fast lasciava da 5 a 10 secondi di vuoti su 30. Non era la scheda: era il processore, che ricalcolava a ogni pezzo la stessa finestra di coseni e ripassava tre secondi per tenerne un settimo. Rifatto senza cambiare il suono di un bit (file identici):

| ms per un pezzo | prima | dopo |
|---|---|---|
| Natural Fast (139 ms) | 142 + 11 | **115** |
| Natural (279 ms) | 168 + 13 | **140** |

Zero vuoti in dieci prove da mezzo minuto, due delle quali con un DAW, una chat vocale e un lettore video aperti sulla stessa scheda; la latenza è 0,41-0,43 s e 0,59-0,62 s ([tabella](../architecture/live_engine.md)). Su una RTX 2060 Natural Fast usa quasi tutto il tempo: con altri programmi che usano la scheda può lasciare vuoti; Natural ha metà del tempo libero.

**Chi aggiorna.** I grafi sono nel plug-in, i numeri nella cartella di chi lo usa, e l'installazione metteva insieme gli uni e gli altri una volta sola. Una versione nuova che trova i numeri giusti avrebbe lavorato con i grafi vecchi: sul computer di prova mancava il vocoder leggero, e un pezzo da 279 ms ne voleva 184 invece di 140, senza che niente lo dicesse. Adesso a ogni avvio il plug-in rimette i propri grafi accanto ai numeri che vengono dal file giusto e stanno nell'ordine giusto; il resto lo considera da installare.

## 53. I primi secondi di una persona mai sentita (29 dicembre, 12:28-12:53)

Gli esami del dal vivo al punto 51 li ha fatti il laboratorio, che conosce già la tonalità giusta. Lo stesso esame col motore del plug-in, che deve trovarla mentre la persona parla: 24 letture di 6-7 secondi.

| | UTMOS | NISQA | somiglianza | lettere sbagliate |
|---|---|---|---|---|
| laboratorio | 3,86 | 4,09 | 0,65 | 1 % |
| motore del plug-in, tonalità data | 3,70 | 4,01 | 0,64 | 1 % |
| motore del plug-in, com'era | 3,63 | **3,77** | 0,64 | 1 % |
| **motore del plug-in, com'è adesso**, materiale su Auto | 3,76 | **4,08** | 0,64 | 1 % |

Il motore è lo stesso; la perdita era tutta nel modo di trovare la tonalità. Aspettava venti righe con una voce, e fino ad allora diceva la prima sillaba all'altezza di chi parla, anche dieci semitoni fuori, per poi saltare nel mezzo di un suono; e nei primi otto secondi correggeva a ogni pezzo, anche dentro le parole. Prova sulle altezze di 70 frasi, letture inglesi e italiane, italiano recitato:

| | quanto è lontana dalla giusta, semitoni | quanto si muove dentro i suoni, centesimi al secondo |
|---|---|---|
| com'era | 1,6; 1,2; 2,7 | 667; 277; 2.409 |
| scelta al primo suono | 0,7; 0,8; 1,1 | 109; 75; 163 |
| **scelta al primo suono, poi corretta solo nelle pause** | 0,8; 0,8; 1,3 | 7; 5; 0 |

Dopo otto secondi di voce la tonalità è ferma, e la volta dopo la sessione la sa già.

## 54. Il restauro dal vivo col motore del plug-in (29 dicembre, 13:13-13:35)

Al punto 51 l'esame l'ha fatto il laboratorio, e solo con i pezzi grandi. Le stesse 24 registrazioni di tablet e telefoni con il motore in C++, scheda e 16 bit, tutti e due i pezzi:

| | NISQA | UTMOS | rumore | persona | lettere sbagliate | suoni sbagliati |
|---|---|---|---|---|---|---|
| laboratorio, Natural | 3,44 | 3,28 | 4,21 | 0,634 | 6,9 % | 10,4 % |
| **plug-in, Natural** | 3,48 (+0,4) | 3,23 (−1,2) | 4,12 (−2,0) | 0,636 (+0,2) | 9,1 % (+1,0) | 10,9 % (+0,4) |
| **plug-in, Natural Fast** | 3,36 (−0,8) | 3,06 (−4,2) | 4,14 (−1,3) | 0,626 (−0,7) | 9,8 % (+1,2) | 12,0 % (+1,2) |

(Fra parentesi errori standard contro il laboratorio.) Natural del plug-in è quello del laboratorio; Fast suona un po' meno naturale. Le parole soffrono soprattutto nelle quattro registrazioni fatte su un balcone, con la strada sotto: sono le quattro in cui il giudice le riconosce meno. Un'altra partenza dal rumore sposta la media da 7 a 9 lettere su cento. Nella pagina pubblica ci sono i numeri del plug-in.

# Dalla media alla voce: il trasporto

Codice: `ML/zvista/transport.py` (misura), `Source/DSP/Identity/VoiceModel.cpp`, funzione `enliven` (uso). Prove: `ML/tests/e17`-`e33`, test «The transport widens the answers of a voice around its mean and nothing else».

## 1. Problema

Una rete addestrata a sbagliare il meno possibile risponde con la **media** di ciò che potrebbe accadere. Due fatti misurati mostrano perché non basta:

- due esecuzioni della stessa frase dello stesso cantante distano **6,41 dB** (armoniche) e **6,62 dB** (rumore) dopo l'allineamento (GTSinger, 34 coppie). La rete del pilota sta a 5,7 dB dalla verità: sbaglia già meno di una ripetizione vera. Scendere ancora non avvicina alla voce;
- le sue risposte si muovono da un frame all'altro la metà della voce vera (0,53 contro 0,98).

Una media di voci possibili non è nessuna di quelle voci: colori più piatti, movimenti più piccoli.

## 2. Che cosa si può chiedere

Sia ŷ = E[y | contenuto, esecuzione, voce] la risposta della rete e p_s la distribuzione degli inviluppi della voce s. Si cerca la risposta più vicina alla verità **fra quelle distribuite come la voce**. Per l'errore quadratico il problema ha una soluzione nota (Freirich, Michaeli, Meir, *A theory of the distortion-perception tradeoff in Wasserstein space*, 2021): è il **trasporto ottimo** di ŷ sulla distribuzione p_s, e ogni punto intermedio fra ŷ e il suo trasporto è ottimo per la sua quota di verosimiglianza.

Conseguenza pratica: la rete va addestrata a dire la media, che è un problema facile e stabile, e la vita si aggiunge dopo in forma chiusa. Non serve un avversario.

## 3. Formula

Con distribuzioni gaussiane il trasporto è una matrice. A è la covarianza delle risposte che l'operatore della voce dà quando parlano **altri**, B quella della voce stessa nel suo riferimento, c il centro:

$$T=A^{-1/2}\left(A^{1/2}\,B\,A^{1/2}\right)^{1/2}A^{-1/2},\qquad y' = c + T\,(\hat y - c),\qquad T A T = B$$

T è simmetrica e positiva; fra tutte le mappe che portano A in B è quella che sposta meno. Armoniche e rumore hanno ciascuno la propria (80 × 80). A e B sono tenute a una sfera pari al 5 % della loro varianza media, perché le direzioni di cui non si sa nulla restino ferme.

Le risposte sono W φ̃ (vedi [identity_operator.md](identity_operator.md)), quindi

$$y' = \underbrace{T\,W}_{\text{nuovo operatore}}\tilde\varphi + (I-T)\,c$$

**Una matrice dopo una matrice è una matrice**: il trasporto si fonde nell'operatore quando la voce viene creata. Durante il suono non costa nulla e non aggiunge ritardo.

## 4. Una matrice per tutti

Si può misurare T per ogni voce, ma le matrici di voci diverse sono quasi la stessa: correggono ciò che la rete toglie, non ciò che una voce è. Somiglianza al bersaglio («inside» / «outside»), 24 coppie di lettori mai visti:

| Trasporto | 30 s | 10 s | 3 s |
|---|---|---|---|
| nessuno, la media | 0,60 / 0,72 | 0,58 / 0,71 | 0,54 / 0,63 |
| misurato sulla voce | 0,68 / 1,09 | 0,65 / 1,10 | 0,61 / 1,06 |
| **uguale per tutti** | **0,70 / 1,11** | **0,67 / 1,12** | **0,61 / 1,05** |
| il massimo: suoni veri del bersaglio nel tempo della sorgente | 0,71 / 1,16 | | |

Quella comune non chiede niente al riferimento e regge con 3 secondi. Si calcola mediando le covarianze di 49 lettori che la rete non ha sentito, e solo alla fine le radici: mediare le matrici lascerebbe dentro il caso di ogni voce (errore 8,95 dB invece di 6,57 a pari somiglianza). Per i cantanti una matrice loro non fa meglio di quella dei lettori (0,65 / 0,70 contro 0,66 / 0,72) e sbaglia di più.

La matrice sta nel file della rete centrale, 51 KB. Il centro c è la risposta media dell'operatore sui frame del riferimento.

## 5. Che cosa si è provato e scartato

Stesso banco, somiglianza partendo da 0,59 / 0,70:

| Idea | Esito |
|---|---|
| Aggiungere le deviazioni della voce prese dal riferimento, camminandoci dentro dove dice suoni simili | 0,62 / 0,89: buono, ma il trasporto arriva più in alto senza ricerca e senza salti |
| Aggiungere le deviazioni di chi esegue, tradotte nelle misure del bersaglio | 0,57 / 0,89, ma torna la voce di partenza (0,40 / 0,39) |
| Operatore con memoria locale (processo gaussiano a due nuclei) | nessun guadagno nel parlato |
| Tenere del contenuto solo ciò che due persone condividono | somiglianza alla sorgente più bassa, al bersaglio uguale |
| Trasporto separato per movimenti lenti e veloci | 0,70 / 1,15: guadagno dentro l'errore di misura |
| Riferimento ascoltato «da un altro corpo» | nessuna differenza: il Listener è già abbastanza indifferente a chi parla |

## 6. Limiti

- È una correzione delle distribuzioni, e anche i due giudici guardano distribuzioni (medie e deviazioni). Un ascolto e un verificatore di altra origine devono confermarla.
- L'errore frame per frame sale, com'è inevitabile: da 5,96 a 6,6-7,0 dB.
- Il trasporto è lineare e uguale in ogni istante: non inventa dettagli che la rete non ha accennato.

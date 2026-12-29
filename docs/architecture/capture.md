# Idea per dopo: il motore dei file dentro la linea del tempo

**Non c'è ancora codice.** Dal vivo il motore naturale va ([come](live_engine.md)), ma sente solo un attimo di futuro, e i [risultati](../validation/results.md) (punto 51) dicono quanto costa. Il motore dei file, che vede tutta la frase, oggi si usa dalla pagina FILE: si trascina una registrazione e si riporta il risultato nel progetto. C'è una terza via, quella che usano gli intonatori grafici.

## Come funzionerebbe

1. **CAPTURE**, poi play: il plug-in registra la traccia mentre passa, con la posizione del progetto (fino a 10 minuti).
2. Allo stop converte in sottofondo, con la barra di avanzamento della pagina FILE. Il DAW resta libero.
3. Quando il progetto ripassa da lì, il plug-in suona la conversione **al campione giusto**. Fuori da quello che ha catturato passa l'originale.
4. Cambiare voce, tonalità o un controllo rifà la conversione senza ricatturare.

## Perché conviene

- Il suono è quello del motore dei file.
- Nessuna latenza da compensare, nessuna rete nuova da addestrare: tutto quello che serve c'è già (motore, conversione in sottofondo, cache di quello che è stato sentito).
- Funziona in ogni DAW che dice al plug-in dove si trova il progetto, cioè tutti quelli comuni.

## Che cosa richiede

| Parte | Che cosa |
|---|---|
| thread audio | copia l'ingresso in una memoria già riservata; legge la conversione da un puntatore scambiato in un'istruzione; mai allocazioni, mai attese |
| sessione | la conversione resta accanto al progetto come FLAC (circa 5 MB al minuto), nella sessione solo il nome e l'impronta |
| cambiamenti | se la traccia viene spostata o modificata, il plug-in lo riconosce dal profilo del volume e lo scrive: «changed, capture again» |
| prove | posizione al campione, salti, loop, cambio di frequenza, chiusura durante la conversione |

Il motore dal vivo resta: serve per ascoltarsi mentre si canta. Questa via porterebbe la qualità dei file dentro il progetto, e potrebbe venire prima di ARA.

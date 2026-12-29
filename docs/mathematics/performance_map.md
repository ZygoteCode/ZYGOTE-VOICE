# Esecuzione: che cosa passa e che cosa cambia

Codice: `Source/DSP/Engine/PerformanceMap.cpp`, `Source/DSP/Identity/Performance.cpp`, `Source/DSP/Engine/SourceProfile.cpp`. Ogni controllo del pannello corrisponde a una riga di queste formule. Con tutti i controlli su «niente» l'uscita è l'ingresso. Con il restauro acceso «sorgente» vuol dire la voce restaurata ([restoration.md](../machine_learning/restoration.md)).

## 1. Che cosa sente la rete dell'esecuzione

Otto numeri per frame, tutti relativi a ciò che è **normale per quella voce** (mediana e ampiezza del pitch, volume delle sillabe forti, chiarezza e inclinazione medie):

| # | Grandezza | Formula |
|---|---|---|
| 0 | c'è una nota | v ∈ {0, 1} |
| 1 | registro | (log₂ f − μ) / σ della voce che esegue |
| 2 | altezza che suonerà | log₂ (f′ / 200 Hz) |
| 3 | forza | (L − L₉₅) / 12 dB |
| 4 | movimento | pendenza del pitch / 3 ottave al secondo |
| 5 | chiarezza | armoniche su rumore fra 500 Hz e 4 kHz, contro la media, lisciata su 80 ms |
| 6 | inclinazione | basse contro alte frequenze, contro la media, lisciata su 80 ms |
| 7 | certezza della nota | dal tracker |

La distinzione fra 1 e 2 è essenziale: un falsetto resta falsetto (1) anche quando la voce nuova lo canta a un'altra altezza (2).

I valori normali della sorgente si imparano nei primi 8 secondi con istogrammi che dimenticano in 25 s, e poi si salvano nella sessione: una canzone suona uguale a ogni riproduzione.

## 2. Altezza

$$\log_2 f' = \underbrace{\mu + (\ell-\mu)\,r}_{\text{linea}} + \underbrace{V\,(q-\ell)}_{\text{vibrato}} + \underbrace{D\,(\log_2 f-q)}_{\text{dettaglio}} + O$$

- ℓ: media pesata su ±15 frame (360 ms, due giri di un vibrato) dentro la stessa frase; q: su ±1 frame (35 ms).
- V = Vibrato Preservation, D = Pitch Preservation. Con V = D = 1 e r = 1 l'altezza è intatta fino all'ultimo bit: nessuna ricostruzione, si somma solo O.
- r: per il parlato, P + (1 − P)·σ_bersaglio/σ_sorgente, con P = Prosody Preservation; per il canto sempre 1.
- In Live il futuro noto è di due frame: lì un vibrato si toglie solo in parte. Balanced e High lo tolgono o lo raddoppiano entro il 13 %.
- La pendenza che serve alla sintesi si ricava dall'altezza **modificata** dei frame vicini, non da quella della sorgente.
- O: distanza delle mediane. Con Melody Preservation si arrotonda a ottave intere finché non è **certo** che qualcuno parla: ogni altro spostamento uscirebbe dalla tonalità. Il riconoscitore dà due risposte, «è un canto» e «è di certo parlato»; nel dubbio fra le due la tonalità resta. Una canzone fuori tono è rovinata, una frase che comincia mezza ottava lontano dal registro del bersaglio no.

## 3. Inviluppo

Con s l'inviluppo della sorgente e a la risposta della voce, entrambi relativi al volume, in dB e per banda:

1. **Articolazione** A: d = a − s + A·[(s − s̄) − (a − ā)], dove la barra è una media di 70 ms che per le armoniche ricomincia a ogni attacco. I movimenti rapidi della sorgente prendono il posto di quelli del bersaglio. La risposta a è già viva di suo: ci pensa il trasporto ([transport.md](transport.md)). Ogni 15 % di A costa 0,02 di somiglianza, quindi si parte da 0.
2. **Timbre Adaptation** T: d ← m + T·(d − m), con m media di d su 3 s. A zero resta solo la differenza media di colore delle due voci.
3. **Timbre Consistency** S: d ← lisciatura con costante 70 ms · S · (1,3 − 0,8·c), dove c è la certezza dell'operatore: dove il riferimento dice poco, la voce si muove con più calma. Mai attraverso un confine fra sonoro e sordo. Si parte da 0: a 20 la somiglianza del suono finito scendeva da 0,607 a 0,595, perché il trasporto nel tempo ha già dato alla voce il suo passo.
4. **Breath Preservation** B: sul rumore dei frame sordi e quieti, d ← d·(1 − B·κ), con κ da 0 a 1 fra 8 e 22 dB sotto le sillabe forti.
5. **Identity Similarity** I: uscita = s + I·d, con limiti di sicurezza (±90 dB: ciò che la registrazione non ha viene fatto da capo, [representation.md](representation.md)).
6. Si riporta al volume dell'esecuzione (ponderazione K di BS.1770), moltiplicato da **Expression**.

Nelle pause il rumore di fondo non si tocca: non appartiene a nessuno. Dove la voce dice «niente» (sotto −75 dB le armoniche, −100 dB per hertz il rumore) non si alza nulla.

**Accent of the Voice** agisce prima ancora, sul contenuto ([identity_operator.md](identity_operator.md), 6). **Emotion Preservation** agisce prima della rete, sui numeri 5 e 6 del capitolo 1. **Register Preservation** mescola nel numero 1 il registro di chi esegue e quello che il bersaglio avrebbe a quell'altezza. **Formant Trim** legge la risposta spostata sull'asse delle frequenze.

## 4. I due misuratori

$$\text{identità}=\frac{\langle \sum_b (u_b-s_b)(a_b-s_b)\rangle_{2\,s}}{\langle \sum_b (a_b-s_b)^2\rangle_{2\,s}},\qquad \text{deriva}=\sqrt{\tfrac1{80}\sum_b\langle a_b-u_b\rangle_{2\,s}^2}$$

u è ciò che suona. Il primo dice quanta strada è stata fatta dalla voce di partenza a quella d'arrivo. Il secondo si muove quando il timbro si allontana dalla voce scelta, e resta fermo quando cambiano solo le parole. **Non** sono verificatori di identità: misurano la distanza dal modello, non da una persona.

## 5. Verifiche automatiche

- «Without a conversion nothing changes», «The gauges say how far the way to the voice was», «The material can be told instead of guessed» (`Tests/Unit`).
- La catena a pezzi dà le risposte di quella intera («Streaming gives the answers of the offline chain»).

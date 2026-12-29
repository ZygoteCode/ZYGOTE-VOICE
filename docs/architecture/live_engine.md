# Il motore naturale dal vivo

Codice: `Source/Large/NaturalLive.{h,cpp}` (il motore), `Source/Large/LiveStream.{h,cpp}` (il telaio), `Source/Voices/LiveNatural.{h,cpp}` (il plug-in che lo accende). Laboratorio: `ML/zvista/live.py` (`Stream`, `Hearer`), lezioni in `ML/tools/teach_live.py` e `ML/tools/stream_ear.py`, grafi in `ML/zvista/live_graphs.py`. Misure: `docs/validation/results.md`.

## 1. L'idea

Non una rete piccola fatta da zero, ma **le reti del motore dei file, quelle scelte all'ascolto**, fatte lavorare un momento alla volta. Fuori dal tempo reale la rete guarda l'esempio della voce e tutta la frase, e a ogni passo ricalcola tutto. Quasi tutto è uguale ogni volta: l'esempio e quello che è già stato detto. Dal vivo queste righe si dicono alla rete **una volta sola**; le loro chiavi e i loro valori restano in memoria, sulla scheda, e le righe nuove si limitano a guardarli. Un pezzo costa quanto le sue righe, una trentina, non le duemila della finestra.

Vale allo stesso modo per la clonazione (rete della voce) e per il restauro (rete gemella): stesso codice, altre reti.

## 2. I tre tempi

| | righe da 11,6 ms | che cosa sono |
|---|---|---|
| **pezzo** | 24 (Natural), 12 (Natural Fast) | quelle che escono in una volta; si vedono fra loro |
| **anticipo** | 12, 8 | quelle dopo, già sentite: si calcolano anche loro, perché il pezzo sappia dove va il suono, e si buttano |
| **passato** | 172 | quelle già dette che si ricordano; prima di loro resta l'esempio, 775 righe, 9 secondi |

Chi è venuto prima non vede chi viene dopo: è l'unica cosa nuova per la rete. La numerazione delle righe ricomincia a ogni pezzo, altrimenti dopo un minuto i posti sarebbero numeri che la rete non ha mai visto. **La latenza** è pezzo + anticipo + il tempo concesso al lavoro + 3 ms per i cambi di frequenza.

## 3. Un pezzo, passo per passo

1. **Rombo e volume.** Via quello che sta sotto 45 Hz. Le reti hanno imparato da registrazioni con i momenti forti a -20 dBFS: il volume si pareggia sui 12 secondi appena sentiti, solo per loro.
2. **L'orecchio.** La metà che ascolta di Whisper small, che ha imparato a sentire un momento alla volta (§4).
3. **L'altezza.** RMVPE sull'ultimo secondo: di più non aiuta. Quello che ha detto dei momenti prima si ricorda, per 3,2 secondi; dei primi 16 centesimi della finestra non ci si fida, perché lì sa troppo poco di che cosa c'era. Nei canti solo dove è certa.
4. **La tonalità.** Chi parla va all'altezza solita della voce; una canzone si sposta di ottave intere, e così anche chi parla finché non è sicuro che stia parlando. La prima si sceglie al primo suono (quattro righe con una voce): qualunque stima è meglio della sua altezza in una voce d'altri. L'altezza solita di chi parla si impara in otto secondi di voce; intanto la tonalità si corregge **solo dove per tre righe non c'è voce**, di 1,2 semitoni al massimo, così nessuno lo sente. Poi resta ferma e si salva con la sessione: una canzone suona uguale ogni volta.
5. **La guida** legge parole e note delle ultime 258 righe: ha una media sulla frase, e senza passato la sbaglierebbe.
6. **La bocca** (clonazione) o **la registrazione rovinata** (restauro): quello che la rete vede dalla sua finestra. Si calcola accanto, mentre la scheda ascolta.
7. **La strada**: quattro domande, dal rumore al pezzo. Le righe d'anticipo ripartono dallo stesso rumore quando tocca a loro.
8. **BigVGAN** canta il pezzo con 14 righe di passato e 8 di futuro: con 4 di futuro la differenza sale da -25 a -13 dB e si sente. Un pezzo passa nel successivo in 11,6 ms.
9. **Il volume di chi parla**, con i suoi accenti e le sue pause, sugli ultimi 3 secondi: lavoro del processore.
10. **Il pezzo finito** si dice alla rete, una volta, e lei lo ricorda (`tell`): lavoro della scheda, fatto intanto che il processore pensa al volume. `settle` l'aspetta.

## 4. L'orecchio che ascolta un momento alla volta

Whisper è fatto per sentire mezzo minuto intero. Rifarlo a ogni pezzo costa 50 ms di scheda e sbaglia proprio dove serve, alla fine, perché lì non sa cosa viene dopo. L'orecchio veloce ricorda i 500 valori passati (dieci secondi) e calcola solo i nuovi, con 4 o 6 valori d'anticipo; ha imparato a dire quello che quello intero dice quando ha sentito tutto.

**Il tempo.** Una riga dura 11,61 ms, un valore dell'orecchio 20: non vanno mai d'accordo, e un grafo a misura fissa non può prendere una volta 13 e una volta 14 valori. Ma 12 righe durano 139,3 ms e 7 valori 140. All'orecchio si dà il suono **rallentato di un duecentesimo** (16.078 Hz fatti passare per 16.000): così 12 righe hanno sempre 7 valori, per sempre. Per Whisper è come se la voce fosse 8 centesimi di semitono più bassa.

## 5. Il telaio

`LiveStream` porta il suono fra il filo dell'host, che non deve mai aspettare, e un filo suo su cui lavorano le reti (`Moments`).

- **Il filo dell'host copia soltanto**: due anelli, nessuna memoria presa, nessun blocco, nessuna attesa. Lo prova un test che conta le allocazioni.
- **Ritardo fisso e dichiarato**, provato a 44,1, 48 e 96 kHz con blocchi da 64 a 5000 campioni.
- **Un computer troppo lento** lascia vuoti, mai la voce originale; dopo un vuoto si ricomincia da quello che si dice adesso. Il plug-in dice quanto lavora e quanti secondi sono arrivati tardi.
- **Un render dell'host su file** non ha orologio: lì il filo dell'host aspetta, e non si perde niente.
- **Se le reti si rompono** (la scheda sparisce) il suono si spegne in 5 ms e il motivo resta scritto.

## 6. Nel plug-in

**Quality** ha cinque gradini: *Live, Balanced, High* sono il motore leggero, *Natural Fast* e *Natural* questo. Vale per la clonazione e per il restauro.

- Aprire le reti richiede una ventina di secondi. Intanto suona il motore leggero, **ritardato quanto quello naturale**: l'host sente parlare di latenza una volta sola, e quando il naturale è pronto si passa dall'uno all'altro in 30 ms.
- Se il motore leggero non può fare la voce chiesta, fino ad allora c'è silenzio: chi ha scelto un'altra voce non vuole che si senta la sua.
- Il tempo concesso al lavoro si misura all'apertura su questo computer: quello che un pezzo vuole di solito, più un terzo e 10 ms. È sempre uno di diciotto valori e si ricorda: la volta dopo la latenza è già quella. Se in una sessione i vuoti passano il quarto di secondo su un computer che ce la farebbe, dalla volta dopo il tempo è un gradino di più.
- Nel restauro senza SAME PERSON la voce è quella di chi parla, presa dai primi dieci secondi in cui si sente. Con SAME PERSON è quella delle sue registrazioni buone, da subito.
- I comandi che questo motore non usa sono sbiaditi.

**Quanto ci mette davvero**, nel plug-in al ritmo dell'orologio, RTX 2060, 30 secondi per prova, blocchi da 10 ms (test `[.card]`):

| | latenza dichiarata | tempo usato | vuoti | blocco più lungo dell'host |
|---|---|---|---|---|
| Natural, voce o canto | 0,59-0,62 s | 53 % | 0 | 0,4 ms |
| Natural Fast, voce o canto | 0,41 s | 86-93 % | 0 | 0,3 ms |
| restauro, da solo o prima della voce | 0,62 s; 0,43 s | 52; 87 % | 0 | 0,4 ms |

## 7. Lezioni

`ML/tools/teach_live.py`: il maestro è il motore dei file com'è usato, con la frase intera davanti, dodici passi e la guida. Di ogni sua frase si tiene tutta la strada dal rumore al suono. La rete impara a fare a pezzi quella stessa strada, da un momento all'altro di quattro, con una domanda sola invece di due o tre. Lo stesso rumore porta sempre alla stessa fine: non c'è niente da indovinare, quindi niente medie sfocate. Una lezione e l'uso dal vivo danno gli stessi numeri (differenza 3 · 10⁻⁸, provata con una rete finta); lo stesso per l'orecchio.

## 8. Prove

- `Tests/Unit/NaturalLiveTests.cpp` con reti finte (`ML/tools/make_tiny_weights.py`, `echo`) che restituiscono quello che hanno sentito: quello che esce deve essere forte dove era forte quello che entra, entro 10 ms, per clonazione e restauro, pezzi lunghi e corti, con e senza orecchio veloce.
- `Tests/Integration/PluginTests.cpp`: tutto il giro nel plug-in, latenza promessa e mantenuta, prima, durante e dopo il passaggio da un motore all'altro.
- `ML/tools/live_same.py`: il motore del plug-in e quello del laboratorio con lo stesso rumore, sulla scheda.
- All'installazione il motore intero parla su una voce fatta di formule, e deve dire quello che ha detto in laboratorio (`NaturalMoments::prove`, `live.check`).

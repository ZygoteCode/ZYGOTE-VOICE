# Il motore naturale

Per i file: la voce scelta dice o canta quello che c'è nel file, copiata dalle sue registrazioni, senza addestramento. Codice: `Source/Large/Natural.{h,cpp}`; lo stesso in laboratorio: `ML/zvista/seedvc.py`. La base è Seed-VC (Liu 2024), con le nostre correzioni e i nostri pesi ([come impara](../machine_learning/tuning.md)).

Calcolo completo in C++, provato contro il laboratorio, nella pagina FILE del plug-in come **Natural engine**. I pesi sono un file della versione, che il plug-in scarica con LOAD EVERYTHING. Dal vivo lavorano reti sorelle: [come](live_engine.md).

## 1. Catena

```
esecuzione ─┬─ Whisper small ── parole (768 numeri, 50 al secondo) ─┐
            └─ RMVPE ────────── altezza (100 al secondo) ───────────┤
                                                                    ├─ guida ─┐
voce ───────┬─ Whisper, RMVPE ─ parole e altezza dell'esempio ──────┘         │
            ├─ spettrogramma dell'esempio (fino a 20 s) ──────────────────────┤
            └─ CAMPPlus ─────── chi parla (192 numeri) ───────────────────────┤
rumore ───────────────────────────────────────────────────────────────────────┴─ rete grande, 12 passi ─ BigVGAN ─ suono
```

| Rete | Pesi | Numeri | Chiamate |
|---|---|---|---|
| Whisper small, solo chi ascolta; per il restauro una copia che sente anche attraverso i danni | OpenAI, Apache-2.0 | 88 milioni ciascuna | una ogni 25 s |
| RMVPE | MIT, come dichiara la pagina da cui si scarica | 45 milioni | una ogni 9 s |
| CAMPPlus | Apache-2.0 | 7 milioni | una ogni 10 s della voce |
| guida | Seed-VC, GPL-3.0 | 8 milioni | una a frase |
| rete grande | Seed-VC, GPL-3.0 | 184 milioni | 31 a frase |
| BigVGAN v2 | NVIDIA, MIT | 122 milioni | una ogni 7 s |

Le reti si aprono una dopo l'altra: su una scheda da 4 GB ognuna ci sta da sola. Come per il motore grande, il plug-in porta struttura e tabella, mai i pesi (`ML/zvista/graphs.py`).

**Un file nostro invece di tre ufficiali** (`python -m zvista.graphs pack <voce> <gemella> <orecchio>`): rete grande e guida con quello che hanno imparato, la metà di Whisper che ascolta, CAMPPlus, le due reti gemelle del restauro, il loro orecchio e il medico. 1.152 MB in numeri da 16 bit; i soli tre file ufficiali ne pesano 1.816. Ogni rete ha due grafi e un solo file di numeri: `<rete>.onnx` per il processore, che all'apertura riporta tutto a 32 bit, e `<rete>.card.onnx` per la scheda grafica, che calcola a 16. RTX 2060, 6,9 s di voce: da 21,3 a 13,3 s, e metà memoria.

**Una voce si ascolta una volta.** Quello che il motore ha sentito nelle registrazioni (circa 10 MB al minuto) resta accanto alla voce, `<voce>.heard`, con l'impronta delle reti e del suono: se cambia una delle due si riascolta. Chi cancella la voce cancella anche questo, sovrascritto con zeri.

## 2. Decisioni prese senza chiedere niente all'utente

- **Canta o parla?** `held()`: quanto tempo l'altezza, tolto il vibrato, sta ferma per un quinto di secondo. Chi parla arriva a 0,41, chi canta parte da 0,51; soglia 0,46.
- **Tonalità.** Il parlato va all'altezza solita della voce. Una canzone resta nella sua tonalità e si sposta di ottave intere solo se la voce non ci arriva (`octavesFor()`).
- **L'altezza dell'emozione** (`aboveUsual()`, `ML/zvista/height.py`). La gioia parla 5 semitoni sopra il solito, sorpresa e paura 4, la rabbia 2. Di una frase sola si conosce solo l'altezza media di quella frase: portarla all'altezza solita della voce toglie l'emozione. Quanto parla alto di solito una persona lo dicono i 192 numeri della sua impronta, con una formula lineare (errore 2,5 semitoni su persone mai sentite). Di quello che supera l'altezza solita, r semitoni, resta r²/(r + 1): di poco si crede la metà, di molto quasi tutto. Una prima regola toglieva 2 semitoni a tutti, e con loro mezza emozione. Dell'altezza dell'umore resta il 92 % (prima 63), errore 2,3 semitoni. Un file lungo si sposta tutto insieme: le differenze fra una frase e l'altra restano intere. Manopola: Emotion Preservation.
- **Silenzi fra una strofa e l'altra.** Due secondi e più senza suono non appartengono a nessuna frase: non si calcolano. In una traccia di voce che per metà aspetta, il lavoro si dimezza.
- **Volume** (`evenOut()`). Ogni registrazione della voce e l'esecuzione arrivano alle reti senza rimbombo sotto i 45 Hz e con i momenti forti a −20 dB, come nelle lezioni; il risultato esce forte quanto era il file di partenza.
- **Un tentativo solo**, qualunque sia la qualità scelta. Fino al 26 dicembre la qualità High ne faceva tre e teneva il migliore; con le reti del training definitivo non cambiava più niente e costava il triplo ([risultati](../validation/results.md), punto 46). Il laboratorio lo sa ancora fare (`attempts`).
- **Frasi tutte lunghe uguali**: attorno a ogni frase si mostra alla rete quello che la circonda, fino alla misura della più lunga. Una scheda prepara la rete da capo per ogni lunghezza, e costa come cinque passi.
- **Quali secondi mostrare.** Con più di 20 s di registrazioni ogni momento di una frase cerca il decimo di secondo della voce più vicino, per parole e per altezza; si prendono uno dopo l'altro i pezzi che servono di più (`exampleFor()`). Ogni frase di un file lungo ha i suoi.
- **Dove tagliare.** La rete vede 30 s: 20 di voce e fino a 10 di frase. Le frasi lunghe si tagliano dove l'esecutore è più silenzioso, e l'ultima non è mai un pezzetto: piuttosto due metà (`phrasesOf()`). L'esempio finisce sempre in un momento quieto, altrimenti la rete ne continua l'ultima parola.
- **Dove c'è una voce.** Nel canto un'altezza conta da dove è certa, avanti e indietro finché non si perde e non salta (`sungOf()`): i respiri restano respiri. Nel parlato si dà quella che si sente, anche incerta: la regola severa toglieva la voce debole, fini di parola e chiusure, e costava somiglianza e lettere ([risultati](../validation/results.md), punto 36).
- **Dove tirare verso la voce.** La guida `s`, tre decimi, agisce solo dove l'esecutore ha un'altezza e solo nel primo terzo della strada. Nelle canzoni, sulle consonanti (`consonantsOf()`), un mezzo passo indietro, verso quello che direbbe chiunque; nel parlato no.
- **Colore medio.** Quanto è chiara una persona in media lo dicono le sue registrazioni al decibel, qualunque cosa dica; una conversione di parlato perde 4 dB sopra 4 kHz. Lo spettro medio di quello che esce va per l'80 % verso quello della voce, al massimo 6 dB (`tone()`); di una canzone solo sopra 1 kHz, perché sotto la media dice quali note sono state cantate.
- **Accenti e crescendo** dell'esecutore tornano sulla conversione (`swell()`, gaussiana di 80 ms, al massimo 9 dB), e anche i suoi silenzi (`hush()`). Nelle canzoni 25 ms: un vibrato è una pulsazione di volume, non solo di altezza, e a 80 ms la nostra seguiva quella di chi canta per 0,54, ora per 0,86.
- **Scoppiettii.** Un colpo di 3 ms molto più forte di quello che ha intorno resta solo se l'esecutore ne ha uno simile entro 20 ms (`clicks()`); di solito era un rumore di bocca che la rete aveva ingrandito.
- **Nelle pause resta la stanza della voce.** Prima, dove l'esecutore tace, usciva silenzio assoluto, e una voce che sta nel nulla sembra tagliata. Ora si toglie solo quello che nessuno ha fatto (un click, un respiro inventato) e il resto scende fino al livello della stanza in cui la voce è stata registrata (`roomOf()`); le code si spengono da sole, 60 dB in 0,35 s.
- **Dentro una b, d, g chiusa c'è voce.** Lì l'altezza è troppo debole per essere certa, e senza altezza la rete ne fa p, t, k: «sabato» diventava «sapato». `bridgedOf()` la fa continuare per al massimo 160 ms, solo se fra 70 e 400 Hz c'è davvero voce.
- **Che cosa vede dalla finestra.** Se la rete ha un ingresso `seen`, riceve 51 numeri per ogni 12 ms (`mouthOf()`): come chi parla muove la bocca in tre istanti vicini, senza il suo timbro e senza il suo microfono, e quanto soffio c'è nella voce. Per la voce voluta gli stessi numeri dal suo esempio. La gemella del restauro lì vede lo spettrogramma della registrazione rovinata. Le reti senza finestra funzionano come prima. La finestra si chiude dopo un terzo della strada (`shut`): lì che cosa si dice è deciso, e lasciarla aperta toglieva somiglianza. E la domanda «senza niente» la vede anche lei, come nelle lezioni: la spinta non spinge quello che si vede.
- **Soffio.** `breathe()` rimette sulle note tenute il soffio di chi canta, istante per istante, senza cambiare intensità. Spento: il proprietario preferisce la voce com'è. Si aggiunge con Breath Preservation oltre il 30 %.

## 3. Una registrazione rovinata rifatta dalla sua stessa voce

Con Restoration accesa e Voice Change spento, la voce di riferimento è il file stesso: per ogni frase il motore mostra alla rete altri momenti della registrazione, mai la frase in questione. Lavora una rete gemella (`restorer`, `restorer_guide`), che ha fatto solo questo mestiere ([come impara](../machine_learning/tuning.md), punto 4 bis): dalla finestra vede lo spettrogramma della registrazione rovinata, tutto e fino alla fine. Stessa tonalità, stesse parole, stessi accenti; nessuna correzione del colore verso quello del telefono.

**Che cosa viene detto** si sente male in una registrazione rovinata, e la gemella ripete quello che le si dice. Il restauro ha perciò un orecchio suo (`restorer_ear`): una copia di Whisper small che ha imparato a dare per il suono rovinato i numeri che l'originale dà per quello buono (`ML/tools/heal_words.py`, [risultati](../validation/results.md), punto 45). Le voci restano all'originale: chi impara a indovinare il vero numero sta un po' più vicino alla media, e di chi recita si perdeva un filo di emozione.

**E lo sa, se glielo si dice.** In una registrazione rovinata ci sono suoni che non si sentono più; chi conosce la frase li sente lo stesso. Se Whisper large v3 è installato (pagina FILE, 3,1 GB dalla pagina di OpenAI), prima del restauro qualcuno scrive il testo:

1. **Lo scrivano** (`Source/Large/Scribe.cpp`, `ML/zvista/scribe.py`). La registrazione si taglia dove è quieta in finestre di al massimo 29 s. Tre grafi: chi ascolta (`scribe_ear`), quello che chi scrive chiede al suono (`scribe_open`, una volta per finestra), chi scrive (`scribe_hand`, un pezzo di parola alla volta). La memoria di chi scrive resta sulla scheda (`Network::Recall`): 128 matrici che non fanno avanti e indietro. Le regole sono quelle pubblicate da OpenAI, segni di tempo compresi. Mentre scrive, dieci delle sue 640 orecchie guardano il punto in cui la parola si dice; la strada meno cara fra quegli sguardi, che non torna mai indietro, dà i tempi. Le cifre non si scrivono: «millenovecento» dice come suona, «1900» no.
2. **La mano di chi usa il plug-in.** Il testo si vede sulla pagina FILE, le parole dubbie (sotto il 50 %) in un altro colore. Quello che si corregge è certo: alla conversione le parole cambiate si cercano nel suono, solo nelle finestre in cui stanno. «ALL RIGHT» dice che tutte le parole sono state lette e sono giuste. Il testo resta nella sessione, finché il file è quello.
3. **L'orecchio che legge** (`restorer_told`, `ML/zvista/told.py`). È l'orecchio curato con un testo in mano: lettere piccole, ognuna con il suo istante, quanto dura lì una lettera, e quanto si è sicuri della sua parola. In ognuno dei suoi dodici strati guarda le lettere vicine nel tempo, con sei teste larghe da 40 ms a un secondo (di più dove le lettere durano, nel canto), e «niente»; quali di quelle lettere contano, lo ha imparato. Sta **accanto** all'orecchio di prima (`restorer_ear`) e lavora solo dove un testo c'è: senza testo il restauro resta uguale al bit, e lo garantisce una prova (`Tests/Unit/NaturalLiveTests.cpp`). Come impara: [tuning.md](../machine_learning/tuning.md), punto 4 ter.

**Chi parla** si legge male da una registrazione rovinata: i 192 numeri passano per una mappa lineare che li guarisce (`healedOf()`, 0,58 → 0,71; due registrazioni buone della stessa persona 0,78).

**Prima, non fare danni** (`illnessOf()`, `healthOf()`, `splice()`, `ML/zvista/doctor.py`). La gemella rifà tutto, anche quello che era sano, e resta in media a 7 dB dal vero. Una registrazione poco rovinata ne dista 4: rifarla la peggiora. Una rete piccola, il «medico» (2,6 milioni di numeri, 5 MB), legge lo spettrogramma e dice di ogni punto quanti dB è probabile che disti da quello buono, s. L'ha imparato da coppie, una registrazione buona e quello che la sfortuna ne fa. Da lì

w = 1 / (1 + (s / a)⁴)

è la parte del vecchio suono che resta in quel punto dello spettro. Resta proprio l'onda originale, senza il colore del microfono per quanto è sicuro (sotto 4 dB non ci si crede); il nuovo entra dove w è piccolo. Il sano resta com'è, il malato si rifà; una registrazione buona esce quasi com'era (nel plug-in, su una canzone non rovinata, quello che cambia sta 21 dB sotto). La manopola Faithful / Clean è a: 10 dB, 2,5 nel mezzo, 0,6; sulle consonanti 2,8 volte tanto, perché lì un suono perso costa una parola e il rumore non si sente.

## 4. I passi

Cinque piccoli nel primo decimo della strada, dove si decide chi dice che cosa; sette per il dettaglio. A ogni passo tre domande: con tutto; con niente; con le parole ma senza la voce (solo nel primo terzo). La direzione è

v = v(tutto) + 0,7 · [v(tutto) − v(niente)] + s · [v(tutto) − v(parole)]

con s = 0,3 dove l'esecutore ha un'altezza. Se la rete ha una finestra, anche la domanda «con niente» vede da lì, come nelle lezioni. Misure in [risultati](../validation/results.md), punti 27, 29 e 35.

## 5. Prova di uguaglianza

**Dall'inizio alla fine, sulla scheda** (26 dicembre): dodici canzoni convertite dal motore del plug-in con ONNX Runtime e DirectML, contro le stesse dal laboratorio con PyTorch, stessi giudici. Dodici voti, nessuno diverso oltre due errori standard. Tempo su una RTX 2060: 7 s di canto in 11-13 s; ascoltare 30 s di una voce nuova, 7,5 s, una volta sola.

Stesso rumore di partenza, sul processore, 3 s di frase e 8 di voce, contro PyTorch: spettrogrammi della voce uguali a 4 · 10⁻⁴; parole all'1,7 % (la stessa distanza che il laboratorio ha da se stesso con un altro ricampionamento a 16 kHz). Numeri dei test: `Tests/Unit/NaturalTests.cpp`.

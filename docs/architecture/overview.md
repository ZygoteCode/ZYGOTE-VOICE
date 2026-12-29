# Architettura

> **Superato il 25 dicembre 2026.** Queste pagine descrivono il motore che *filtra* la voce, abbandonato dopo l'ascolto ([risultati](../validation/results.md), punto 19). Interfaccia, lettura dei file e dei pesi restano valide. Che cosa suona oggi: il [motore naturale](natural_engine.md), per i file e [dal vivo](live_engine.md). Il motore che filtra è ancora nel codice, senza reti: il plug-in non lo mostra.

## 1. Tre mondi separati

| Mondo | Dove | Che cosa può fare |
|---|---|---|
| Laboratorio | `ML/` (Python, PyTorch) | dati, addestramento, giudici, esportazione dei pesi in `.zvn` |
| Motore | `Source/DSP` (C++20, nessuna dipendenza) | analisi, reti, conversione; usato dal plug-in, dal laboratorio e dai test |
| Plug-in | `Source/` (JUCE) | parametri, sessione, voci su disco, interfaccia, file |

Il laboratorio prepara i dati con `zvoice_lab`, cioè con lo stesso motore del plug-in: una rete impara esattamente ciò che sentirà. PyTorch non entra mai nel plug-in.

## 2. Percorso del segnale

```
ingresso ─ guadagno ─ mono ─┬─ pitch (ZVIA di ZYGOTE TUNE) ─ Z-REP ─ [restauro] ─┬─ Listener ── contenuto ── accento ─┐
                            │                                                    ├─ esecuzione (8 numeri) ────────────┤
                            │                                                    │                                    ▼
                            │                                                    │      Core ─ caratteristiche ─ operatore e memoria ─ trasporto
                            │                                                    │                                    ▼
                            │                                                    └──────────────────────── mappa dell'esecuzione
                            │                                                                                         ▼
                            ├─ parziali con fase ───────┬──────────────────────────────────────── sintesi diretta (corsia 1, corsia 2)
                            └─ resto per sottrazione ───┘                                                             ▼
                      originale in ritardo ──────────────────────────────────────────────── mix, livello, monitor, bypass ─ uscita
```

Serie, parallelo (due corsie con voci diverse), miscela dentro l'operatore, dry/wet, bypass e ascolto dei singoli stadi (Output, Difference, Harmonics, Noise, Source) coprono il routing richiesto. L'ordine degli stadi è fisso perché ciascuno usa il risultato del precedente: catene arbitrarie sarebbero quasi tutte senza senso.

## 3. Tempo reale

- `Pipeline::process` taglia il lavoro di un frame in pezzi (analisi, un blocco di rete alla volta, una corsia alla volta) e li esegue **sempre alle stesse posizioni del segnale**, distribuiti su mezzo frame. Nessun thread, nessun picco, risultato identico con qualunque dimensione di blocco.
- Dopo `prepare()` nessuna allocazione: lo provano test che contano le allocazioni.
- Le voci si scambiano con un puntatore atomico e un numero progressivo. Il thread audio non conta riferimenti e non libera nulla; la memoria vecchia si libera quando il thread audio dichiara di aver visto il numero nuovo.
- Il cambio di qualità, e l'accensione del restauro, avvengono con una dissolvenza di 30 ms dopo che la nuova catena si è riempita. Le catene sono sei: tre qualità, con e senza restauro.

**Latenza** = pazienza + (anticipo + 1,5) frame + mezza finestra del rumore. Il termine 1,5: un frame per il periodo, mezzo per il lavoro distribuito.

| Qualità | Anticipo Listener + Core | Latenza a 48 kHz | Per |
|---|---|---|---|
| Live | 2 + 0 frame | 75 ms (il test chiede meno di 80) | dirette, prova |
| Balanced | 8 + 6 | 241 ms | DAW con compensazione |
| High | 30 + 24 | 752 ms | mix e render su file |

Il restauro aggiunge 0, 35 e 116 ms, solo quando è acceso.

## 4. Moduli

| Modulo della specifica | Codice | Entra | Esce |
|---|---|---|---|
| Source Analyzer | `Pitch/`, `Representation/` | audio mono | pitch, 80 armoniche, 80 rumori, spettro semplice |
| Vocal Representation | `Representation/`, `Synthesis/PartialModel` | audio, pitch | parziali con fase |
| Content Encoder | `Neural/ListenerNet` | rappresentazione | 256 numeri per frame |
| Speaker Identity Encoder | `Neural/CoreNet`, `Identity/VoiceModel` | riferimenti | vettore, operatore, certezza |
| Zero-Shot Engine | `Voices/VoiceMaker` | registrazioni | voce `.zvoice` |
| Trained Engine | in programma | molti minuti di voce | pesi propri |
| Speech / Singing Conversion | `Engine/Pipeline`, `Engine/PerformanceMap` | tutto quanto sopra | inviluppi e pitch del bersaglio |
| Performance Preservation | `Identity/Performance`, `Engine/PerformanceMap` | esecuzione | pesi dei controlli |
| Timbre Consistency | `EnvelopeMap` | differenza fra le voci | differenza calma |
| Vocal Restoration | `Neural/MenderNet`, `Engine/Restorer` | rappresentazione | inviluppi che la voce aveva, e quanto è sicuro |
| Vocal Identity Restoration | `Pipeline` con «Same Person»: registrazione e propria voce come due testimoni; preset «Identity Restoration» | inviluppi restaurati, risposta della voce | inviluppi |
| Neural Synthesis | `Synthesis/DirectSynth` (non neurale); per i file `Source/Large` con BigVGAN originale | inviluppi | audio |
| Output Analysis | `VoiceEngine::Telemetry`, misuratori | audio, frame | pannelli |

## 5. File

- `.zvn`: descrizione JSON, tensori, frame di controllo, somma FNV-1a. Danneggiato o diverso = rifiutato.
- `.zvoice`: archivio ZIP con `voice.json` (nome, conferma, rapporto), un operatore per qualità, registrazioni FLAC. Senza la conferma che la voce si può usare non si apre. Con altre reti la voce si rifà dalle registrazioni.
- Sessione: parametri, due stati A/B, identificativi delle voci, norma della voce sorgente.

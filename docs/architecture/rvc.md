# Voci di RVC e di Applio

Una voce che qualcuno ha allenato con RVC (versione 1 o 2) o con Applio parla e canta dentro il plug-in, dal vivo e per i file interi, con tutte le impostazioni che Applio dà e con i suoi valori di partenza. Codice in `Source/Large/Rvc`, laboratorio in `ML/zvista/rvc.py`, `ML/zvista/pitches.py`, `ML/tools/rvc_live.py` e `ML/tools/applio_says.py`.

## Che cosa si può aggiungere

| | |
|---|---|
| Versioni | 1 (256 numeri per dire che cosa si dice) e 2 (768), anche allenate senza nota |
| Generatori | HiFi-GAN, MRF HiFi-GAN, RefineGAN |
| Frequenze | 24, 32, 40, 48 kHz |
| File | `.pth` finito, letto solo come numeri: niente di quello che contiene viene mai eseguito. `.index` di faiss, a liste o piatto |

Una voce diventa due grafi, le **parole** (che cosa si dice e a che altezza, nei suoni di quella voce) e il **suono** (il generatore). I grafi sono nostri, 24 in tutto, impacchettati in `Models/large/rvc.zip`; i numeri vengono dal `.pth` e finiscono in una cartella propria sotto `Networks/RVC`. L'indice che sta accanto al `.pth` viene preso insieme.

Chi sente che cosa si dice: ContentVec, Spin, Spin v2, HuBERT cinese, giapponese, coreano, o uno proprio della stessa misura. Con *Auto* è quello che la voce dichiara, altrimenti ContentVec. Chi sente la nota: RMVPE, FCPE, CREPE, SwiftF0.

## File interi

I passi sono quelli di Applio, nello stesso ordine, con le stesse finestre: formanti, tetto a 0,95, via il rimbombo sotto 48 Hz (Butterworth del quinto ordine, avanti e indietro, con le code di scipy), un secondo di specchio ai due lati, tagli nei punti più quieti ogni 38 secondi, nota in finestre di dieci secondi, indice con gli otto vicini, protezione delle consonanti, parole, suono, volume, tetto a 0,99.

Con lo stesso rumore dato a tutti e due i programmi:

| | distanza dell'onda | distanza degli spettri |
|---|---|---|
| Parlato, versione 2, 48 kHz | −32 dB | 0,06 dB |
| Canto, versione 2, 40 kHz | −38 dB | 0,10 dB |
| Canto, 12 semitoni sotto | −35 dB | 0,11 dB |
| Canto, versione 1, 48 kHz | −62 dB | 0,21 dB |
| Versione 1 senza nota | −75 dB | 0,02 dB |
| Nota: RMVPE, FCPE, SwiftF0 | meno di 0,001 centesimi | |
| Indice, 58.000 suoni di 20 minuti di canto | −137 dB | |

Quel che resta viene dal ricampionamento: le voci cambiano molto di più da una volta all'altra per il rumore che usano (circa 2,6 dB di spettro nel parlato).

Che cosa facciamo diversamente, apposta:

- ai tagli non si perde niente (là manca fino a un centesimo di secondo per taglio, e due alla fine);
- **Autotune** lascia muti i momenti muti, che altrimenti prenderebbero la nota più bassa;
- **Volume Envelope** mette ogni misura del volume dove è stata presa, invece di stirarle su tutto il file;
- **CREPE** guarda fra i suoi gradini invece di nasconderli sotto numeri a caso;
- la voce entra e esce con Input, Output e Mix del plug-in, e può essere restaurata prima.

Le reti si aprono tutte insieme e restano aperte da un pezzo all'altro e da un file all'altro: aprirne una su una scheda costa uno o due secondi, usarla su dieci secondi di suono un ventesimo di secondo. Chi ha sentito pezzi lunghi viene chiuso prima che parli il generatore, perché tiene gigabyte di memoria della scheda. RMVPE sente le finestre intere sulla scheda e quelle di misura diversa sul processore. Con poca memoria le reti si aprono una alla volta, e se un pezzo di 41 secondi non ci sta si prova con 20 e poi con 10.

Tre minuti: 17 secondi su una RTX 2060. Sul processore, circa quanto dura il file.

## Dal vivo

Un pezzetto alla volta. Le differenze da un motore che riparte a ogni pezzo sono quattro, e servono a stare vicini al file intero e ad arrivare presto:

1. **Il seno sotto la voce e tutto il rumore continuano** da un pezzo al successivo. Due pezzi combaciano da soli: non si cerca il punto dove attaccarli, e non serve tempo per cercarlo.
2. **Al generatore si ridicono 80 ms** di quello che ha appena detto, e si sentono 50 ms avanti (*Crossfade Overlap*). Su 20 ms i due pezzi passano l'uno nell'altro.
3. **Il passato che nessuno ha ancora detto è lo specchio di quello che si è detto**, non silenzio: la prima norma dell'orecchio corre su tutta la finestra, e con il silenzio dentro sentirebbe altro.
4. **Una pausa lunga non fa dimenticare**: dal suo mezzo esce tanto quanto entra.

La nota si cerca nell'ultimo mezzo secondo; quella di ciò che è già uscito resta.

Scelte misurate in laboratorio (`ML/tools/rvc_live.py`, quattro registrazioni, distanza media in dB dal file intero con lo stesso rumore; con un altro rumore il file intero dista da se stesso 4,7):

| | dB |
|---|---|
| come è ora, pezzi di 50 ms, 50 ms avanti | **6,24** |
| 20 / 30 / 80 / 120 ms avanti | 7,00 / 6,68 / 5,91 / 5,59 |
| silenzio al posto dello specchio | 9,31 |
| rumore nuovo a ogni pezzo | 7,06 |
| il seno ricomincia a ogni pezzo | 6,36 |
| senza ridire niente al generatore | 6,66 |
| 1,2 / 1,7 / 5,2 secondi sentiti invece di 2,7 | 6,79 / 6,65 / 6,56 |

### Quanto è in ritardo

Pezzo + quanto si sente avanti + tempo per il lavoro, in blocchi interi dell'host. *Chunk Size* su *Auto* trova il pezzo più corto per cui il lavoro prende al massimo sei decimi del tempo, provando al passo dell'esecuzione, e lo ricorda per quella scheda, quel rilevatore e quel tipo di voce. Se durante l'uso qualcosa è arrivato tardi, dalla volta dopo c'è più margine.

Nel plug-in, al passo dell'orologio, su una RTX 2060:

| | pezzi | ritardo detto all'host | lavoro | buchi |
|---|---|---|---|---|
| Versione 2, 48 kHz, FCPE | 30 ms | **112 ms** | circa metà del tempo | nessuno |
| lo stesso con blocchi da 512 | 30 ms | 118 ms | circa metà | nessuno |
| RefineGAN, 32 kHz, FCPE | 30 ms | 112 ms | circa metà | nessuno |
| con un indice di 58.000 suoni al 40 % | 40 ms | 128 ms | 54 % | nessuno |
| Versione 1, 48 kHz, SwiftF0 | 40 ms | 128 ms | circa metà | nessuno |
| Versione 2, 48 kHz, RMVPE | 40 ms | 134 ms | 55 % | nessuno |
| FCPE, Crossfade Overlap a 20 ms | 40 ms | 98 ms | circa metà | nessuno |

Blocchi dell'host da 256 campioni a 44,1 kHz, se non è scritto altro. Sul solo processore i pezzi durano più di un secondo e tutto arriva tre o quattro secondi dopo: là conviene la pagina FILE.

Un pezzo di 30 ms costa 14 ms: orecchio 6,6, nota 1,8, parole 2,6, suono 3,5. Un indice da 58.000 suoni ne aggiunge 6: si guardano solo le liste vicine, e i vicini trovati sono gli stessi che guardando tutto.

### Il cancello

Sotto *Silence Threshold*, o se *Voice Only* non sente una voce (il rilevatore di WebRTC al massimo rigore, più un orecchio per le note tenute), esce silenzio e le reti riposano. Resta aperto 200 ms dopo l'ultima voce.

## Che cosa non fa

- Non allena voci: si allenano con RVC o Applio, e si aggiungono qui.
- Dal vivo non restaura: il restauro prima di una voce di RVC c'è per i file.
- Non riconosce generatori o frequenze diversi da quelli della tabella, e lo dice.

## Come si riprova

```
python -m tools.rvc_voices                                   voci di prova da reti pubblicate (ML/exports/rvc/voices)
C:/Applio/env/python.exe ML/tools/applio_says.py lavori.txt  che cosa dice Applio, con un rumore che si può rifare
zvoice_lab rvc file | live | pitch | clean | gate | index    che cosa diciamo noi
zvoice_plugin_tests "[rvc]"                                  con una voce finta, senza reti
zvoice_plugin_tests "[.card]"  "[.rvcfile]"                  nel plug-in, con una voce vera (ZYGOTE_RVC, ZYGOTE_LIVE, ..)
```

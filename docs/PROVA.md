# Come provare ZYGOTE VOICE

Versione 0.1.0, 29 dicembre 2026. Un motore solo, naturale, per i file e dal vivo; clonazione e restauro.

## Installare

1. Copiare la cartella `ZYGOTE VOICE.vst3` in `C:\Program Files\Common Files\VST3\` (serve il permesso di amministratore). Chi compila la trova in `build\release\Source\ZygoteVoice_artefacts\Release\VST3`.
2. Nel DAW rifare la scansione dei plug-in e mettere ZYGOTE VOICE su una traccia.
3. Pagina **FILE**, pulsante **LOAD EVERYTHING...**: mostra ogni rete con pagina, peso e licenza, la scarica, ne controlla l'impronta e la prova sulla scheda. In tutto circa 7 GB; senza la rete che scrive le parole, 4. Finiscono in `Documenti\ZYGOTE VOICE\Networks`: chi le ha già lì non scarica niente.

## Fare una voce

Pagina **VOICES**, **NEW VOICE**, registrazioni di una persona sola, **MAKE THE VOICE**. Bastano dieci secondi, ma da uno a tre minuti la somiglianza sale: per ogni frase il motore cerca i venti secondi che le servono. Meglio registrazioni asciutte, senza musica; se la voce dovrà cantare, anche qualche secondo cantato.

## Dal vivo

Basta scegliere la voce e parlare o cantare: il motore si apre in una ventina di secondi, e intanto la barra in basso dice quello che sta facendo.

| Quality | Che cosa fa | Latenza su una RTX 2060 |
|---|---|---|
| Natural | pezzi da 279 ms; metà del tempo della scheda resta libera | circa 0,6 s |
| Natural Fast | pezzi da 139 ms; la scheda lavora per quasi tutto il tempo | circa 0,4 s |

La latenza è dichiarata all'host: una traccia registrata resta a tempo con le altre. Per cantare ascoltandosi è troppa: si ascolta la propria voce, e quella nuova a cose fatte. Vuoti nel suono vogliono dire che la scheda non ce la fa: scegliere Natural, chiudere giochi e altri programmi che la usano.

Per restaurare dal vivo: pagina **RESTORE**, **Restoration** acceso e **Voice Change** spento. Con **SAME PERSON** la voce si prende da registrazioni buone della stessa persona, ed è meglio.

## File

Pagina **FILE**: trascinare la registrazione, **CONVERT**, poi trascinare il risultato nel progetto. Tempo su una RTX 2060: da una volta e mezza al doppio della durata del suono, senza contare i silenzi.

| Controllo | Che cosa fa qui |
|---|---|
| Identity Similarity | quanto si tira verso la voce |
| Emotion Preservation | quanto resta dell'altezza a cui l'emozione porta la voce |
| Expression Preservation | accenti e crescendo dell'esecuzione |
| Material | Auto capisce da solo se è canto o parlato; se sbaglia, si sceglie |
| Pitch Mode, Transpose | tonalità |
| Faithful / Clean | nel restauro: quanto della registrazione si perdona e resta com'è |

## Il restauro che sa le parole

1. **Restoration** acceso, **Voice Change** spento, registrazione rovinata nella pagina **FILE**.
2. **READ THE WORDS**: Whisper large v3 scrive quello che sente. Le parole di cui dubita sono arancioni.
3. Correggere il testo. È il passo che conta di più: la rete lo crede, giusto o sbagliato.
4. **CONVERT**.

## Che cosa ascoltare con attenzione

Consonanti mangiate, respiri, attacchi delle note, fine delle frasi, emozione nelle grida e nei sussurri, note tenute. Dal vivo anche i passaggi fra un pezzo e l'altro e le note lunghe. Provato poco: grida estreme, rap, voci già intonate da un plug-in, molto riverbero.

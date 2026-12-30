# Piano di ZYGOTE VOICE

Aggiornato il 29 dicembre 2026, con la prima versione. Lo stato di ogni parte è nella [tabella di marcia](ROADMAP.md), i numeri nei [risultati](validation/results.md).

## 1. Che cosa vogliamo ottenere

Un plug-in che, partendo da una breve registrazione:

1. **clona**: fa dire o cantare qualsiasi cosa con la voce di un'altra persona;
2. **restaura**: riporta una registrazione rovinata alla voce vera.

In tutti e due i casi, per i file e dal vivo, restano intonazione, tecnica, intenzione ed emozione di chi canta o parla. Italiano e inglese per primi, parlato e canto alla pari. Il risultato deve sembrare una persona vera.

## 2. Decisioni del proprietario

| Tema | Decisione |
|---|---|
| Base del motore | Seed-VC (25 dicembre, dopo un esame fra più candidati), con Whisper, CAMPPlus, RMVPE e BigVGAN; di nostro l'italiano, il canto, l'emozione, le correzioni in formula chiusa, l'autocontrollo, il restauro, il tempo reale |
| Tempo reale | le stesse reti dei file fatte lavorare a pezzi, uguale per la clonazione e per il restauro |
| Restauro | ricomposizione totale, frequenze mancanti, ritorno alla propria voce; manopola da fedele a pulito; in serie prima del cambio voce |
| Testo per il restauro | Whisper large v3 completo scrive, chi usa il plug-in corregge |
| Rumore e riverbero | restano a ZYGOTE REPAIR |
| Pesi | un pulsante li scarica dai siti ufficiali e da questa pagina, con controllo dell'impronta |
| Computer | ogni scheda video tramite DirectML; il processore solo per i file |
| Modelli RVC e Applio | dal vivo e per i file, con tutte le impostazioni di Applio e i suoi valori di partenza (30 dicembre 2026) |
| Addestramento di una voce | dal plug-in, in un programma separato: dopo la prima versione |
| Dati | raccolte libere, più il canto italiano di GTSinger; ognuna citata con la sua licenza ([registro](datasets/dataset_registry.md)) |
| Consenso | una sola conferma; nessun marchio nel suono, dichiarazione nei metadati dei file ([pagina](legal/consent_and_provenance.md)) |
| Training | prima la durata misurata di ogni rete; parte solo su suo ordine |

## 3. Le regole con cui si lavora

- **Niente entra se fa perdere qualcosa.** Una rete nuova va nel plug-in solo se in nessuna materia dell'esame perde più di quanto si comincia a sentire (somiglianza 0,01, lettere mezzo punto, NISQA 0,05, SingMOS 0,03) oltre due errori standard. Il termine di paragone è l'ultima versione approvata all'ascolto, non la rete pubblicata da altri.
- **Decide l'orecchio.** I giudici automatici servono a scartare, non a scegliere: più volte un voto migliore suonava peggio.
- **Prima di ogni prova** ogni difetto noto ha una cura scritta e misurata, nel laboratorio e nel plug-in; la catena intera gira con reti finte.
- **Le persone e le canzoni dell'esame** non sono mai nelle lezioni.
- **Quello che non ha funzionato resta scritto**, nei risultati, con i suoi numeri.

## 4. Che cosa abbiamo imparato

- **Dodici passi invece di trenta** danno lo stesso suono: chi dice che cosa si decide nel primo decimo della strada.
- **Più ore delle stesse lezioni non servono.** Dopo circa 10.000 passi l'errore su persone mai sentite non scende più. Contano le lezioni.
- **La media di più corse** batte le singole: due corse dalla stessa partenza concordano solo per un quarto, il resto è caso.
- **L'emozione** si perdeva per due cause: l'impronta della voce calcolata anche dalla frase da rifare, e ogni frase riportata all'altezza calma della voce.
- **Un restauro perde parole perché sente male**, non perché parla male: con le parole giuste gli errori dimezzano. Da qui il testo.
- **Dal vivo costa ricalcolare quello che non cambia.** Detto una volta e ricordato, un pezzo costa quanto le sue righe.

## 5. Che cosa viene dopo la prima versione

Nella [tabella di marcia](ROADMAP.md): voci addestrate dal plug-in, clonazione più vicina, meno latenza, schede più lente, ARA.

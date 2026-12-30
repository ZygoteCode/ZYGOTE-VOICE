# Tabella di marcia

Le decisioni del proprietario e l'ordine dei lavori sono in [PLAN.md](PLAN.md); in caso di differenza vale quello.

Stato al 30 dicembre 2026. «Fatto» vuol dire scritto e coperto da un test o da una misura.

| Traguardo | Contenuto | Stato |
|---|---|---|
| Dossier | quindici parti, [ricerca](research/dossier.md) | fatto |
| Fondazione VST3 | CMake, JUCE, sessione, annulla, A/B, 200 preset, test | fatto |
| Motore naturale per i file | Seed-VC perfezionato in italiano, canto ed emozione; frammenti della voce scelti per ogni frase; [come funziona](architecture/natural_engine.md) | fatto, approvato all'ascolto il 27 dicembre |
| Restauro | rete gemella, orecchio suo, quello che è sano resta com'è | fatto, approvato all'ascolto il 27 dicembre |
| Restauro col testo | Whisper large v3 scrive, chi usa corregge, un orecchio che legge riascolta | fatto |
| Dal vivo | le stesse reti a pezzi, con memoria, per clonazione e restauro; [come funziona](architecture/live_engine.md) | fatto |
| Voci di RVC e Applio | dal vivo e per i file, versioni 1 e 2, tutte le impostazioni di Applio, lette solo come numeri; [come funzionano](architecture/rvc.md) | fatto; provate con voci fatte di reti pubblicate, gli ascolti con voci vere da fare |
| Più file insieme, FLAC, OGG, MP3, M4A | pagina FILE | fatto |
| Reti con un pulsante | pagina, peso, licenza, impronta, prova sulla scheda | fatto; prova su schede AMD e Intel da fare |
| Validazione | giudici indipendenti, persone e canzoni mai studiate, [risultati](validation/results.md) | fatta; ascolti di altri e prove nei DAW da fare |
| Motore leggero | catena nostra sul processore, latenza bassissima | il codice c'è, le reti no: il plug-in non lo mostra |

## Dopo la prima versione

1. **Restauro dal vivo che lascia stare quello che è sano**, come fa già quello dei file: oggi dal vivo tutto viene detto da capo ([risultati](validation/results.md), punto 51).
2. **Voci addestrate dal plug-in**: chi ha mezz'ora di registrazioni potrà far studiare la rete su quella voce, con un pulsante.
3. **Clonazione ancora più vicina**: serve un'idea nuova, non altre ore delle stesse lezioni ([risultati](validation/results.md), punto 39).
4. **Meno latenza**: sotto il mezzo secondo il limite è quanto una rete deve sentire di quello che viene dopo, non la scheda.
5. **Schede più lente e nessuna scheda**: reti più piccole che imparano da queste.
6. **La qualità dei file dentro il progetto**: catturare la traccia mentre suona ([idea](architecture/capture.md)), poi ARA.

## Che cosa non faremo

Voci di persone note incluse nel plug-in, funzioni per superare verifiche di identità, funzioni di pulizia che appartengono a ZYGOTE REPAIR.

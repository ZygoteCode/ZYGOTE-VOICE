# Il motore grande

> **Superato il 25 dicembre 2026.** Queste pagine descrivono il motore che *filtra* la voce, abbandonato dopo l'ascolto ([risultati](../validation/results.md), punto 19). Interfaccia, lettura dei file e dei pesi restano valide. Che cosa suona oggi: il [motore naturale](natural_engine.md), per i file e [dal vivo](live_engine.md). Il motore che filtra è ancora nel codice, senza reti: il plug-in non lo mostra.

Serve per file e mix, dove si può aspettare. Codice: `Source/Large`, `Source/Weights`, `Source/Networks/LargeStore.*`, `Source/Voices/FileRenderer.cpp`, pagina FILE; laboratorio `ML/zvista/{graphs,surface,rmvpe,vocoder}.py`.

## 1. Catena

Due passate sullo stesso file.

```
passata 1   file ──► RMVPE (originale, se installato) ── ottava e sonorità ──┐
            file ──► motore leggero in qualità High ◄────────────────────────┘
                         │ per ogni fotogramma: pitch e inviluppi che devono suonare, superficie, suono ricolorato
                         ▼
            impulsi e soffio attraverso gli inviluppi ──► spettrogramma + superficie ──► (Natural Texture) ──► BigVGAN v2 (originale)
passata 2   file ──► motore leggero: al posto della sintesi il suono nuovo; livelli, corsie, mix come sempre ──► WAV
```

Di nostro restano la matematica e la rete che contano: rappresentazione, Listener, Core, operatore, memoria, trasporto, superficie. Dei modelli altrui si usano i pesi originali, scaricati dalle pagine ufficiali.

- **RMVPE** decide l'ottava e la sonorità dove il nostro inseguitore dubita; i centesimi restano i nostri, più fini della sua griglia da 20 cent.
- **BigVGAN** legge uno spettrogramma mel. Lo ricaviamo da un suono di servizio fatto solo di pitch e inviluppi.
- **Natural Texture** mescola lo spettrogramma nuovo con quello del motore leggero: a 100 torna la grana di chi esegue. Si mescolano decibel, mai due onde.
- **HuBERT** è pronto (grafo, pesi, lettore) ma non è nella catena: il Listener nuovo spiega il 60 % di ciò che HuBERT dice e non porta dentro chi parla, HuBERT sì.

## 2. La superficie di una voce

Quanto perde una voce a passare per i nostri inviluppi? Somiglianza ECAPA, 24 coppie, suoni veri del bersaglio nel tempo della sorgente: 0,758 con lo spettrogramma vero, 0,747 con i soli inviluppi. Le nostre risposte: 0,722. Lo spettrogramma di una registrazione e quello rifatto dai suoi inviluppi differiscono di 4,4 dB: la chiamiamo **superficie**, 128 numeri per fotogramma.

La stessa matematica dell'operatore la sa dire, dalle stesse caratteristiche φ:

$$R_t \approx \big(\bar U + \Delta U_s\big)^{\top}\tilde\varphi_t$$

Ū è comune a tutti (regressione su 200 voci, sta nel file del Core High, 82 KB), ΔU_s è della voce, risolta sul riferimento con la fiducia che merita il soffio. Nessun addestramento.

| Inviluppi nostri, suono di BigVGAN (`ML/tests/e55_rest.py`) | verso il bersaglio | verso la sorgente |
|---|---|---|
| soli inviluppi | 0,722 | 0,155 |
| + parte comune | 0,734 | 0,167 |
| **+ parte della voce** | **0,744** | 0,157 |
| + memoria dei singoli suoni | 0,742 | 0,153 |
| + trasporto | 0,687 | 0,125 |
| superficie vera al posto della nostra | 0,694 | 0,132 |

**Sul suono finito del plug-in**, 24 conversioni di parlato, Natural Texture a 0: 0,642 senza superficie, **0,665** con (verso la sorgente 0,180 e 0,174). Il motore leggero sullo stesso materiale sta a 0,667: il grande non somiglia di più, ma non lascia niente dell'onda di partenza.

La memoria non aggiunge nulla e il trasporto rovina: qui la media è la risposta giusta. La superficie vera sopra inviluppi sbagliati fa peggio della nostra: le due cose devono andare d'accordo.

**Conseguenza: niente rete centrale gigante.** Era prevista per i file; fra le nostre risposte e il massimo restano 0,014, che una rete più larga non può valere. Il motore dei file usa il Core High.

## 3. Pesi di altri dentro il plug-in

Il plug-in non contiene pesi altrui e non esegue codice scaricato.

1. Noi distribuiamo i **grafi** ONNX senza pesi, esportati dal laboratorio, e una tabella: nome del tensore nel file ufficiale, forma, posto nel grafo (`Models/large`).
2. Il pulsante della pagina FILE mostra prima nome, grandezza, licenza e pagina, poi con un secondo clic scarica il file ufficiale e ne controlla l'impronta SHA-256. Un file diverso non viene nemmeno aperto. Chi l'ha già scaricato può indicarlo.
3. Un lettore nostro apre i file come **soli numeri**: `safetensors` è una tabella con numeri in fila; i `.pt` sono archivi con un elenco *pickle*, di cui si accettano soltanto le istruzioni che descrivono tensori. Tutto il resto viene rifiutato.
4. I numeri vengono scritti nel formato dei dati esterni di ONNX, accanto ai grafi. Alcuni fotogrammi di prova, calcolati in laboratorio, devono uscire uguali, sul processore e sulla scheda scelta.

| Modello | File ufficiale | Grandezza | Licenza | Nel plug-in |
|---|---|---|---|---|
| BigVGAN v2 44 kHz, 128 bande, 512x | `bigvgan_generator.pt`, nvidia/bigvgan_v2_44khz_128band_512x | 489,0 MB | MIT | necessario, si scarica |
| RMVPE | `rmvpe.pt`, pagina indicata nel [registro](../datasets/pretrained_registry.md) | 181,2 MB | MIT, secondo la pagina che lo distribuisce | necessario, si scarica |
| HuBERT base | `pytorch_model.bin`, facebook/hubert-base-ls960 | 377,6 MB | Apache-2.0 | non proposto, perché oggi non serve |

**Dove stanno.** In `Documenti\ZYGOTE VOICE\Networks`, oppure in una cartella `Networks` accanto a `ZYGOTE VOICE.vst3`, se c'è ed è vuota o nostra: allora reti, impostazioni e voci di RVC stanno tutte lì (`LargeStore::besides`, `folder`, `home`). Se lì
non si può scrivere, le reti si usano da lì e il resto resta nei documenti; se i grafi sono di un'altra versione, quelle reti non contano come installate.

## 4. Calcolo

ONNX Runtime 1.24.4 (MIT) viaggia accanto al plug-in e si apre solo quando serve. DirectML è quello di Windows: qualunque scheda con DirectX 12, altrimenti il processore.

- Un thread proprio, mai quello audio. Il file si taglia in pezzi incrociati; un modello alla volta in memoria. Al massimo 20 minuti per file.
- Grafi contro PyTorch: differenza massima 5·10⁻⁷ (RMVPE), 8·10⁻⁵ (HuBERT), 3·10⁻⁶ (BigVGAN). Catena intera: pitch 0,15 cent, suono −105 dB (`ML/tests/check_large.py`).
- RTX 2060, DirectML di Windows: 10 s di suono in 1,4 s, apertura 8 s. Processore: molto più lento del tempo reale. Dopo il primo file la pagina dice quanto durerà il prossimo sullo stesso dispositivo.

## 5. Voci di RVC e Applio

Hanno un motore proprio, dal vivo e per i file, e una pagina propria: [voci di RVC e di Applio](rvc.md).

## 6. Restauro nel motore grande

Rifare tutto da pitch e inviluppi costa più di quanto renda: su telefono e pulizia eccessiva la voce scende da 0,68 a 0,60 e i bassi peggiorano di 1 dB rispetto al motore leggero, che tiene il suono vero dove c'è. Con Natural Texture alta la differenza si riduce. Per il solo restauro si consiglia il motore leggero.

## 7. Che cosa manca

Ascolto; prova su schede AMD e Intel.

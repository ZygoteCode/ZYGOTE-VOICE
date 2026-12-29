# Motore dal vivo: che cosa esiste e che cosa conviene fare

> Continua, con correzioni e con la strada scelta, in [live_engine_2.md](live_engine_2.md) (28 dicembre 2026).

Ricerca del 26 dicembre 2026, fatta da un assistente su articoli e depositi pubblici. Le cifre vengono da una lettura automatica delle pagine: vanno ricontrollate prima di pubblicarle. I voti di naturalezza vengono da prove diverse e non si confrontano fra righe.

## In breve

Nessuno ha pubblicato una rete che, da un solo esempio di voce, converta parlato e canto a 44,1 kHz con suono naturale, sotto i 100 ms, sul processore, dopo poche ore di addestramento su una RTX 2060. Le prove portano a questo:

- una rete piccola e causale che impara da coppie create dal nostro motore dei file, e si rifinisce **voce per voce** (una o due ore di scheda ciascuna);
- circa 70 ms più i buffer, con un suono sotto quello del motore dei file;
- a 160-200 ms la qualità sale in modo netto, e sulle tracce registrate il DAW compensa il ritardo. Quindi una rete sola con anticipo a scelta;
- chi canta si ascolta dal vivo senza conversione: gli esecutori tollerano da 1,4 a 42 ms ([AES](https://aes2.org/publications/elibrary-page/?id=14256)).

## Che cosa esiste

| Sistema | Ritardo | Voci | Naturalezza, parole sbagliate | Licenza |
|---|---|---|---|---|
| [Zero-VC](https://arxiv.org/html/2606.20218v1) | 20 ms di algoritmo | un esempio, 16 kHz | 3,81 · 4,0 % | codice non indicato |
| [RT-VC](https://arxiv.org/html/2506.10289) | 47 + 14 ms, Apple M3 | un esempio, 16 kHz | 3,87 · 6,7 % | pesi trattenuti |
| [StreamVC](https://arxiv.org/pdf/2401.03078) | 60 + 11 ms, Pixel 7 | un esempio, 16 kHz | 6,2 % | non indicata |
| [SynthVC](https://arxiv.org/html/2510.09245) | 77-96 ms, un core i5 | voci fisse | 3,51-3,68 | non indicata |
| [MeanVC 2](https://arxiv.org/html/2606.09050v1) | 110 ms, un core EPYC | un esempio, mandarino | 3,81 | codice [Apache-2.0](https://github.com/ASLP-lab/MeanVC) |
| [Beatrice 2](https://huggingface.co/fierce-cats/beatrice-trainer) | circa 50 ms, i7 da portatile | per voce, uscita 24 kHz, pensato anche per il canto | nessun voto | addestratore e pesi MIT, motore chiuso |
| [RVC dal vivo](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) | 170 ms, 90 con ASIO | per voce | nessun voto | MIT |
| [Seed-VC piccolo](https://github.com/Plachtaa/seed-vc) | 430 ms, RTX 3060 | un esempio, 22 kHz | | GPL-3.0 |

Per il canto in tempo reale non risulta nessuna prova d'ascolto pubblicata.

## Limiti onesti

- Meno anticipo costa parole e naturalezza: MeanVC con pezzi da 80 ms invece di 160 scende da 3,86 a 3,61 e sbaglia l'11,7 % dei caratteri invece del 5,1 % ([fonte](https://arxiv.org/html/2606.09050v1)).
- Chi impara da un convertitore più grande gli resta sotto: SynthVC 3,51-3,68 contro 4,02 del maestro, Seed-VC ([fonte](https://arxiv.org/html/2510.09245)).
- L'orecchio delle parole deve aver sentito italiano e canto, altrimenti crolla.

## Ordine proposto (stime, non misure)

1. **Quindici minuti**: il proprietario ascolta le dimostrazioni pubbliche di Zero-VC, MeanVC 2 e Beatrice. Se nessuna gli sembra una persona, 50 ms non bastano.
2. **Meno di un'ora**: trenta minuti di parlato e canto creati dal nostro motore in una voce sola, poi quaranta minuti di rifinitura sulla base libera di Beatrice. Si boccia se suona innaturale, non se suona incompiuta.
3. **Due ore**: solo l'orecchio delle parole, a 0, 40, 80 e 160 ms di anticipo, sul canto italiano.
4. **Una notte**: decodificatore nostro, una voce, causale contro non causale.
5. Base con molte voci: 45-65 ore stimate su questa scheda, comprese le ore per creare gli esempi. Poi la rifinitura per voce.

Rischi: un travestimento debole insegna a copiare chi parla; note tenute instabili (altezza causale); voti di somiglianza che non dicono quello che sente l'orecchio.

# Rappresentazione della voce (Z-REP)

Codice: `Source/DSP/Representation`, `Source/DSP/Synthesis`. Riferimento in Python: `ML/zvista/rep.py`. Le due versioni coincidono entro 0,002 dB nella mediana su voce vera (`ML/tests/check_cpp_rep.py`).

## 1. Problema

Uno spettrogramma mescola tre cose che nella conversione devono separarsi: l'altezza (di chi esegue), l'inviluppo (di chi presta la voce) e il soffio. Se restano mescolate, una rete deve imparare a disegnare le armoniche, e ogni errore si sente come raucedine o stonatura.

## 2. Frame e asse delle frequenze

- Un frame ogni 512/44100 s = 11,61 ms, a qualunque frequenza dell'host. Il frame t è centrato in (t + ½) · 11,61 ms, come lo spettrogramma mel dei vocoder a 44,1 kHz.
- 80 bande con centri distanti mezza banda critica (ERB, Glasberg e Moore 1990) fra 60 Hz e 20 kHz.

## 3. Separazione esatta fra armoniche e rumore

Per un frame sonoro con altezza f e prime due derivate di log₂ f pari a s (ottave al secondo) e q:

$$\varphi(t)=f\Big(t+\tfrac{a}{2}t^2+\tfrac{b}{6}t^3\Big),\qquad a=s\ln 2,\quad b=a^2+q\ln 2$$

Il segnale si legge in posizioni equidistanti in φ invece che in t (l'inversa si calcola con passi di Newton, dal centro verso i bordi). Così l'altezza dentro il frame è costante e P periodi, con P pari, riempiono la trasformata esattamente. P è almeno 4 e copre almeno 20 ms.

Con una finestra di Hann lunga P periodi una parziale occupa solo tre bin: Pk−1, Pk, Pk+1. I bin da Pk+2 a Pk+P−2 contengono **soltanto rumore**. Ne segue, senza alcuna soglia:

$$\hat N_k=\frac{1}{P-3}\sum_{d=2}^{P-2}|X_{Pk+d}|^2,\qquad \hat A_k^2=\frac{4}{(\sum w)^2}\,\max\!\Big(|X_{Pk}|^2-\tfrac{\hat N_{k-1}+\hat N_k}{2},\ \tfrac14\cdot\tfrac{\hat N_{k-1}+\hat N_k}{2}\Big)$$

Una parziale sepolta nel rumore non ha un livello misurabile: vale 6 dB sotto il rumore del suo bin. Prima di questa regola il suo livello era un numero casuale fino a −30 dB, e l'errore apparente di una predizione era 10,1 dB invece di 5,9 (dossier, capitolo 8).

I livelli passano sulle 80 bande: media di potenza dove una banda contiene almeno due parziali, retta in dB fra le vicine altrove. Il rumore si media su almeno 150 Hz. Un frame non sonoro usa una finestra fissa di 1024 campioni.

**Verifica** (`Tests/Unit/RepresentationTests.cpp`, voci sintetiche con risposta nota, 70-880 Hz): scarto medio delle armoniche sotto 0,5 dB, del rumore sotto 1 dB; con vibrato di ±100 cent a 6 Hz sotto 0,7 e 1,5 dB.

## 4. Parziali con fase

Una seconda finestra più corta (due periodi, almeno 12 ms) dà le ampiezze complesse. Anche lì le parziali sono separate esattamente, perché gli zeri di Hann cadono sulle vicine. La parziale k suona come

$$x_k(t)=\operatorname{Re}\,c_k(t)\,e^{2\pi i k\Phi(t)}$$

Φ è la fase dell'altezza lungo tutta la frase: integrale di una cubica che rispetta altezza e pendenza ai due estremi di ogni intervallo, più una piccola correzione ricavata dalle fasi misurate (prima le parziali basse, senza ambiguità, poi le alte). Con questa correzione le parziali alte restano in passo: 0,2 Hz di errore farebbero girare la centesima parziale di un quarto di giro in un frame.

## 5. Sintesi diretta: solo l'inviluppo cambia

$$y(t)=\underbrace{\sum_k \operatorname{Re}\,c'_k(t)\,e^{2\pi i k\Phi'(t)}}_{\text{parziali}}+\underbrace{\mathcal F_t\{x-\textstyle\sum_k x_k\}}_{\text{il resto, filtrato}}$$

- Il resto (respiro, consonanti, transitori) si ottiene **per sottrazione**: contiene i campioni veri di chi esegue. Passa per un filtro a fase zero con guadagno N′ − N, dove N′ è il rumore del bersaglio e N quello della sorgente.
- Le parziali prendono l'inviluppo del bersaglio nel punto in cui suoneranno e conservano la loro struttura fine: livello, in dB, della parziale vera rispetto al proprio inviluppo liscio.
- La fase si legge fra due parziali dopo aver tolto la pendenza comune (la posizione dell'impulso nel periodo).

**Proprietà.** Se il bersaglio è la sorgente, l'uscita è l'ingresso. Misurato su 22 registrazioni vere (parlato inglese e italiano, canto): errore fra −128 e −137 dB, cioè l'arrotondamento. Un sistema che passa da un vocoder non può avere questa proprietà.

**Trasposizione** (stesse registrazioni, solo frame udibili, tracker indipendente):

| semitoni | canto: errore mediano, frame oltre 50 cent | parlato italiano | parlato inglese |
|---|---|---|---|
| −5 | 2,0 cent, 0,8 % | 5,4 cent, 5,1 % | 7,1 cent, 6,7 % |
| −2 | 1,0 cent, 1,2 % | 3,9 cent, 5,3 % | 4,8 cent, 5,2 % |
| +2 | 1,0 cent, 0,9 % | 4,0 cent, 5,9 % | 4,7 cent, 5,8 % |
| +5 | 1,5 cent, 1,3 % | 5,1 cent, 5,8 % | 5,8 cent, 6,2 % |
| +9 | 2,2 cent, 3,3 % | 6,2 cent, 6,5 % | 7,2 cent, 5,9 % |

## 6. Suono nuovo dove non ce n'è

Una banda vuota non si può alzare. Dove il bersaglio chiede oltre 24 dB in più di quanto la registrazione ha, comincia a subentrare suono nuovo; da 36 dB in su c'è solo quello.

- **Parziali** sulla fase dell'altezza che già corre, quindi in passo con quelle vere, con le fasi minime di una gola che ha la forma dell'inviluppo intero.
- **Soffio**: rumore bianco che si gonfia a ogni impulso, attraverso la differenza degli inviluppi. È lo stesso per gli stessi campioni, qualunque sia il blocco del DAW.
- Il gradino fra ciò che c'è e ciò che manca non è una risonanza: la fase minima della correzione non lo deve vedere, né il pendio che ci porta (quattro bande). Senza questa regola gli acuti nuovi giravano le fasi dei bassi (−0,7 dB); con la regola il cambiamento sotto il bordo sta sotto −20 dB.

Telefono con gli inviluppi veri: errore sopra il bordo da 48 dB a 1,2-1,3 dB (`Tests/Unit/RestoreTests.cpp`).

## 7. Limiti

- Dipende dal pitch: dove il tracker sbaglia ottava, l'inviluppo di quel frame è sbagliato.
- Ai bordi fra suono sonoro e sordo un resto della voce originale può sopravvivere nella parte filtrata quando il pitch si sposta.
- Una voce sola: accordi, cori e doppiaggi non sono rappresentabili.
- Con un pitch in movimento restano tracce circa 60 dB sotto le parziali.

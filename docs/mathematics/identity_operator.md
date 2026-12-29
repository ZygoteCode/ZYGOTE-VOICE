# L'identità come operatore

Codice: `Source/DSP/Identity/VoiceModel.cpp`, `ML/zvista/net.py` (`Core.adapt`), `ML/zvista/voice.py` (tutto ciò che è in forma chiusa). Plug-in e laboratorio danno le stesse risposte su registrazioni vere (`ML/tests/check_clone.py`): differenza mediana 0,007 dB, 99,9 % dei numeri entro 0,37 dB; i pochi casi più larghi sono fotogrammi quasi muti in cui due vicini hanno la stessa distanza.

Ordine: accento (6) → operatore (3) → memoria (5) → trasporto su bande e tempo ([transport.md](transport.md)).

## 1. Problema

Quasi tutti i sistemi zero-shot descrivono una voce con un vettore. Due fatti misurati da altri dicono che non basta:

- in uno spazio di caratteristiche fissate, una **traslazione** (cioè un vettore sommato) porta l'errore del verificatore di parlante solo a 7,7 %, una matrice libera a 31,8 %, a pari parole capite ([LinearVC](https://arxiv.org/abs/2506.01510));
- il vettore globale **satura a 3-5 secondi** di riferimento: un'ora di voce non lo migliora ([Jia e altri 2018](https://ar5iv.labs.arxiv.org/html/1806.04558)).

All'estremo opposto, la memoria di tutte le trame del riferimento crolla quando il riferimento è corto (parole sbagliate da 8 a 32 % con 5-10 s, [MKL-VC](https://arxiv.org/html/2506.09709v1)).

## 2. Ipotesi

Una voce è una mappa lineare da caratteristiche apprese (che cosa si dice, come si esegue) a inviluppi. Le caratteristiche sono comuni a tutti; la mappa è della persona. Con pochi dati la mappa deve restare vicina a quella comune, con molti deve seguire i dati.

## 3. Formulazione

φ_t ∈ ℝ^m sono le caratteristiche del frame t (rete centrale, m = 160), φ̃_t = [φ_t; 1], y_t ∈ ℝ^160 gli inviluppi relativi al volume del frame, W̄ la mappa comune, w_t quanto il frame si sente. Rumore gaussiano e prior gaussiano su ogni colonna della differenza, con precisione appresa per ogni caratteristica, Λ = diag(λ):

$$\widehat{\Delta W}_s=\arg\min_{\Delta W}\ \sum_t w_t\big\lVert y_t-\bar W\tilde\varphi_t-\Delta W\tilde\varphi_t\big\rVert^2+\big\lVert \Lambda^{1/2}\Delta W^{\top}\big\rVert_F^2$$

$$\widehat{\Delta W}_s^{\top}=\big(\tilde\Phi^{\top}D_w\tilde\Phi+\Lambda\big)^{-1}\tilde\Phi^{\top}D_w\,(Y-\tilde\Phi\bar W^{\top})$$

È la media a posteriori della regressione bayesiana. Armoniche e rumore si risolvono a parte, perché contano frame diversi. È un sistema lineare di 161 incognite, risolto con Cholesky.

**Quanto fidarsi dipende dalla finezza.** Un riferimento corto dice bene i colori larghi e male la grana. Gli inviluppi si scrivono quindi in coseni lungo le bande, divisi in tre gruppi (0-7, 8-23, 24-79), e ogni gruppo ha la propria Λ, appresa: tre sistemi con la stessa matrice dei dati.

**La rete impara dentro questa formula.** In addestramento ogni episodio è una clonazione: alcuni secondi di una voce danno ΔW in forma chiusa, e l'errore si misura su altre frasi della stessa voce, o su una frase detta davvero da un'altra persona con le stesse parole. Il gradiente attraversa la soluzione. Le caratteristiche nascono quindi per essere adattate bene con pochi secondi, e λ dice da sé quanto fidarsi.

## 4. Conseguenze

| Che cosa | Formula |
|---|---|
| Certezza di una risposta | 1 − φ̃ᵀ(Φ̃ᵀDΦ̃+Λ)⁻¹φ̃ / φ̃ᵀΛ⁻¹φ̃: quanto il riferimento ha ridotto l'incertezza su un suono così |
| Miscela di due voci | (1−β) W_A + β W_B |
| Riferimento da telefono | dove la banda manca si usa la mappa comune: gli acuti si completano da voci simili |
| Privacy | con la memoria (capitolo 5) il file di una voce contiene fino a 3000 suoni singoli, **in ordine mescolato**: descrizione del suono e scarto degli inviluppi. Le frasi non si possono rimettere in fila, ma il timbre di quei suoni c'è. Un file di voce va trattato come una registrazione della persona |

## 5. Memoria dei singoli suoni

Ciò che l'operatore sbaglia sul riferimento non è rumore: è il modo in cui quella persona fa quel suono. Operatore e memoria sono un solo processo gaussiano con due nuclei, uno lineare nelle caratteristiche φ e uno locale nel contenuto c:

$$y=W\tilde\varphi+m(c),\qquad \operatorname{cov}\big(m(c),m(c')\big)=2\,e^{-\lVert c-c'\rVert^2/(2\cdot 9^2)}$$

Lo scarto Y − ŴΦ̃ del riferimento, pesato con quanto ogni frame si sente, dà i coefficienti con un'altra Cholesky; durante il suono la memoria costa una moltiplicazione matrice per vettore. Al massimo 3000 suoni (35 s di voce, scelti a distanza regolare se sono di più). Chiavi a un byte in sedicesimi, coefficienti a due byte: con uno solo l'errore era 0,14 dB, perché si sommano numeri grandi di segno opposto.

## 6. Accento

Due persone non fanno quasi mai lo stesso suono allo stesso modo. Il contenuto c di ciò che si dice si sposta verso i suoi otto vicini fra i suoni del riferimento (sonori con sonori, sordi con sordi):

$$c'=c+a\,\frac{M}{M+600}\Big(\sum_i \omega_i c_i-c\Big),\qquad \omega_i\propto h_i\Big(\frac1{d_i^2}-\frac{0{,}98}{d_9^2}\Big)$$

M: suoni in memoria; h: quanto quel suono si sente nel riferimento; d₉: distanza del primo escluso. Chi entra o esce fra i vicini lo fa con peso quasi nullo, quindi niente salta. Il controllo è **Accent of the Voice**, a = 0,6 di partenza.

Somiglianza (giudice esterno ECAPA; massimo raggiungibile 0,746) e distanza delle parole, con metà strada e senza la riduzione per M:

| Riferimento | senza accento | 8 vicini, 0,5 | 8 vicini, 1,0 |
|---|---|---|---|
| 30 s | 0,711, parole 0,36 | **0,729**, 0,40 | 0,719, 0,50 |
| 10 s | 0,655, 0,37 | **0,670**, 0,42 | 0,627, 0,62 |
| 3 s | **0,529**, 0,36 | 0,521, 0,43 | 0,437, 0,76 |

Con tre secondi i vicini sono estranei: da qui il fattore M/(M+600). Una seconda persona vera che dice la stessa frase sta a 0,49 di distanza delle parole.

## 7. Verifica prima di addestrare

Forma chiusa su caratteristiche HuBERT/ContentVec congelate (256 componenti principali), 206 voci per la mappa comune, 15 voci mai viste di VCTK. Errore in dB dell'inviluppo armonico su frasi nuove:

| Metodo (ContentVec) | 5 s | 10 s | 30 s | 60 s | 180 s |
|---|---|---|---|---|---|
| solo spostamento medio | 6,66 | 6,57 | 6,53 | 6,53 | 6,57 |
| minimi quadrati senza prior | 9,56 | 9,29 | 7,99 | 6,73 | 5,94 |
| **operatore contratto** | **6,48** | **6,31** | **6,11** | **5,99** | **5,86** |

L'operatore contratto sta sotto gli altri due a ogni durata: era il test che avrebbe smentito l'idea. Il guadagno con caratteristiche fisse è piccolo; la rete serve ad allargarlo.

## 8. Limiti

- Lineare nelle caratteristiche: ciò che di una voce non è lineare deve finire nel vettore che orienta la rete.
- I frame vicini sono correlati: la certezza calcolata è ottimista. λ, appreso, compensa solo in media.
- La prosodia resta di chi esegue, e la prosodia da sola porta identità: 70 % di riconoscimenti fra due persone note con una semplice sinusoide che segue pitch e volume ([Helander 2007](https://www.isca-archive.org/interspeech_2007/helander07_interspeech.pdf)). C'è quindi un tetto alla somiglianza che nessuna rete dell'inviluppo supera.

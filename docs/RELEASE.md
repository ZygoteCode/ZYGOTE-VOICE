# Come si fa una versione

Una versione esce quando ognuna di queste porte è superata, non prima.

| Porta | Come si controlla |
|---|---|
| Nessuna perdita rispetto all'ultima versione approvata | esami del laboratorio (`python -m zvista.exam`, `ML/tools/words.py`, `ML/tools/real.py`), con la regola del [piano](PLAN.md), punto 3 |
| Il plug-in dice quello che dice il laboratorio | ogni rete porta con sé le risposte di prova (`Models/large/<nome>.check`), il motore dal vivo le sue (`live.check`) |
| Tutti i test | `scripts/build.ps1` compila e li fa girare |
| Tempo reale | test nascosto `[.card]` di `zvoice_plugin_tests`, con le reti vere e una scheda vera: niente deve arrivare tardi |
| Scaricare e installare le reti come farebbe chiunque | test nascosto `[.install]`, in una cartella vuota |
| Le tabelle dicono dove stanno le reti | `scripts/package_release.ps1` si rifiuta se manca un indirizzo |

## Passi

1. **Reti**, dentro `ML`. Un file nuovo vuole un nome nuovo, perché chi ha la versione di prima deve accorgersene:

   ```
   python -m zvista.graphs pack <voce> <gemella> <orecchio> <orecchio che legge> <nome>
   python -m zvista.live_graphs pack <voce> <gemella> <orecchio veloce> <orecchio veloce del restauro> <nome>
   ```

   Il primo scrive `exports/natural_<nome>.safetensors`, il secondo `exports/natural_live_<nome>.safetensors`; grafi e tabelle finiscono in `Models/large`. L'indirizzo della versione sta in `RELEASE`, all'inizio di `zvista/graphs.py`.
2. **Prova del motore dal vivo**: stendere le reti in una cartella con `zvoice_lab install`, svuotare `Models/large/live.check`, poi `zvoice_lab proof <cartella> -1 Models/large/live.check`.
3. **Versione** in `CMakeLists.txt`, novità in `CHANGELOG.md`, numeri nel `README.md`.
4. `scripts/build.ps1`, poi i due test nascosti.
5. `scripts/package_release.ps1`: in `dist` lo ZIP con il VST3, la licenza, gli avvisi, e `SHA256SUMS.txt`.
6. Etichetta `v<versione>` e versione su GitHub con ZIP, impronte e i due file delle reti. GitHub accetta fino a 2 GB per file.
7. Il test `[.install]` in una cartella vuota, questa volta dalla rete.

Le reti degli altri non si caricano: il plug-in le prende dalle pagine ufficiali. Gli esempi da ascoltare vengono solo da raccolte libere, e le voci clonate solo da una raccolta fatta per questo.

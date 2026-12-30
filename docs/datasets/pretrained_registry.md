# Registro dei pesi pre-addestrati

Quali pesi già addestrati da altri sono stati esaminati per ZYGOTE VOICE, con quale licenza, e che cosa se ne può fare in un plug-in pubblico AGPL-3.0. Verifica del 24 dicembre 2026. Non è un parere legale.

**[A]** = affermato dagli autori; **[D]** = deduzione nostra; **n.v.** = non verificato; **†** = visto solo nel riassunto di un motore di ricerca.

## Verdetti

| Verdetto | Significato |
|---|---|
| **Sì** | la licenza dichiarata permette di spedirli nel pacchetto. Non garantisce la provenienza dei dati |
| **Sì, con riserva** | come sopra, ma resta un dubbio dichiarato nel motivo |
| **Uso interno** | solo per addestrare o valutare; non si spediscono |
| **No** | la licenza lo vieta o manca del tutto |
| **Non chiaro** | licenza contraddittoria, non dichiarata dall'autore, o dati problematici: non si spediscono finché non è chiarito |

## Regole

1. **I file pickle si aprono solo come tensori.** Un pickle (`.pt`, `.pth`, `.bin`) può eseguire codice quando si apre. Qui si legge solo con `torch.load(..., weights_only=True)`, dopo il controllo dell'impronta. I file safetensors e ONNX non contengono pickle.
2. **Nessun pickle entra nel pacchetto.** Si spediscono solo formati di soli dati.
3. **Prima si controlla l'impronta.** Le SHA-256 di questa pagina sono quelle dichiarate dai siti che ospitano i file (Hugging Face, GitHub). Quella di SwiftF0 viene dalla copia di Applio, e il file ufficiale scaricato coincide. Se un'impronta non torna, il file non si usa.
4. **La licenza scritta da chi ridistribuisce non vale.** Conta quella dell'autore. Caso provato: FCPE (sezione 3).
5. I file restano in locale: non sono nel repository.

## 1 Scaricati finora

Ventitré file, scaricati dal 24 al 28 dicembre 2026. Per i pesi di Hugging Face e per SwiftF0 l'impronta ricalcolata sul file coincide con quella dichiarata dal sito; per UTMOS22, i due NISQA e SingMOS, che non ne dichiarano una, è quella del file scaricato. Il plug-in scarica dalle loro pagine, su richiesta di chi lo adopera, solo BigVGAN, RMVPE, Whisper large v3 per il testo del restauro e, per le voci di RVC, ContentVec: con un pulsante, dopo aver mostrato file, pagina, peso e licenza. Fino al 25 dicembre RMVPE e ContentVec li portava l'utente, perché la licenza sembrava non dichiarata; riletto il 26 dicembre, le due pagine di Hugging Face che li distribuiscono dichiarano MIT. Resta scritto qui sotto che cosa non si sa dei loro dati. Le reti del motore naturale sono due file nostri, uno per i file e uno per il tempo reale: Seed-VC perfezionato da noi, Whisper small (solo chi ascolta, perfezionato da noi), CAMPPlus.

| Pesi | File e pagina | Byte | SHA-256 | Formato | Licenza: codice / pesi | Verdetto | Motivo |
|---|---|---|---|---|---|---|---|
| **BigVGAN v2**, vocoder, 44 kHz, 128 bande, salto 512 | `bigvgan_generator.pt`, [nvidia](https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x) | 489.041.291 | `d9fe7ec6bd0b44ed9d66973d5012d8181c1570b01e5c72df51973e241dccd357` | pickle | MIT / MIT | **Sì** | licenza lineare; dati descritti solo come ampia raccolta, senza elenco. 122 M: adatto a una GPU |
| **Pupu-Vocoder small**, vocoder, stesso spettrogramma | `pupuvocoder/checkpoint/epoch-0051_step-2553605_loss-62.135194/model.safetensors`, [spellbrush](https://huggingface.co/spellbrush/AliasingFreeNeuralAudioSynthesis) | 60.989.884 | `62320716a66f7312584a41b48e5e87bf7969cc88a44cdafed46eb2c6129f9dfe` | safetensors | [MIT](https://github.com/sizigi/AliasingFreeNeuralAudioSynthesis) / MIT | **Non chiaro** | la licenza dichiarata lo permette, ma l'[articolo](https://arxiv.org/abs/2512.20211) elenca dati anche solo per ricerca o non commerciali (OpenSinger, Opencpop, M4Singer e altri). Decide un legale |
| **ContentVec**, contenuto, conversione di terzi | `pytorch_model.bin`, [lengyue233](https://huggingface.co/lengyue233/content-vec-best) | 378.342.945 | `d8dd400e054ddf4e6be75dab5a2549db748cc99e756a097c496c099f65a4854e` | pickle | [MIT](https://github.com/auspicious3000/contentvec) / non dichiarata dagli autori; MIT secondo chi ha convertito | **Non chiaro** | intanto solo uso interno |
| **HuBERT base**, contenuto | `pytorch_model.bin`, [facebook](https://huggingface.co/facebook/hubert-base-ls960) | 377.569.754 | `062249fffb353eab67547a2fbc129f7c31a2f459faf641b19e8fb007cc5c48ad` | pickle | Apache-2.0 | **Sì** | dati LibriSpeech, solo inglese; residuo del parlante alto, da togliere con un riaddestramento |
| **RMVPE**, F0 | `rmvpe.pt`, [lj1995](https://huggingface.co/lj1995/VoiceConversionWebUI) | 181.184.272 | `6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193` | pickle | [Apache-2.0](https://github.com/Dream-High/RMVPE) / MIT secondo la pagina che lo distribuisce | **Sì, con riserva** | addestrato da terzi, non dagli autori; dati anche ricavati da M4Singer, non commerciale ([rilascio](https://github.com/yxlllc/RMVPE/releases)) |
| **AstraF0**, F0 | `astraf0.pt`, [KdaiP](https://github.com/KdaiP/AstraF0) | 4.335.412 | `439ea8a8d2b98ae8b58ac2ea72cbe0ece6b260b7a388293943bd68bd4edbf3c1` | pickle | MIT / MIT | **Uso interno** | provato il 28 dicembre 2026 per il motore dal vivo (`ML/tools/live_pitch.py`): con 93 ms di anticipo sbaglia nota nel 4,9 % dei momenti parlati e nell'1,9 % di quelli cantati, RMVPE sull'ultimo secondo nel 2,4 e nello 0,4. La verità era RMVPE su tutta la registrazione, quindi il confronto lo favorisce; non c'era però motivo di cambiare, e la strada di RMVPE sulla scheda costa 9 ms. Il file coincide con quello del repository |
| **SwiftF0**, F0 | `swift_f0/model.onnx`, [lars76](https://github.com/lars76/swift-f0) | 135.090 | `6385e8c2ebc3872e82c9ff5946228de44cd3be77a750ea53698b7dbfe94b0a22` | ONNX | MIT / MIT | **Sì, con riserva** | l'autore avverte che parte dei dati non consente uso commerciale e che lo stato dei pesi non è risolto |
| **Seed-VC**, conversione di canto da una sola registrazione, 44,1 kHz | `DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth`, [Plachta](https://huggingface.co/Plachta/Seed-VC) | 820.865.494 | `42aef93ffe65857c840d270252fa040f7ba04514945ec460f3ac1ac2a96de684` | pickle | [GPL-3.0](https://github.com/Plachtaa/seed-vc) / GPL-3.0 | **Sì, con riserva** | misurato sul nostro esame. GPL-3.0 si può unire ad AGPL-3.0; i dati di addestramento sono descritti solo in parte. **Scelto dal proprietario il 25 dicembre come base del motore dei file**: si scarica con il pulsante |
| **Whisper small**, riconoscitore di parole | `model.safetensors`, [openai](https://huggingface.co/openai/whisper-small) | 966.995.080 | `1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b` | safetensors | MIT / Apache-2.0 | **Sì** | contenuto di Seed-VC; fino al 27 dicembre per noi anche giudice delle parole. Dati raccolti dalla rete, non elencati |
| **Whisper large v3 turbo**, riconoscitore di parole | `model.safetensors`, [openai](https://huggingface.co/openai/whisper-large-v3-turbo) | 1.617.824.864 | `542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1` | safetensors | MIT / MIT | **Uso interno** | giudice delle parole dal 27 dicembre (`ML/tools/words.py`): quello piccolo sta dentro il motore e sulle registrazioni rovinate si perde |
| **Whisper large v3**, chi scrive il testo | `model.safetensors`, [openai](https://huggingface.co/openai/whisper-large-v3), con `vocab.json`, `merges.txt` e `generation_config.json` | 3.087.130.976 | `a8e94b85976e5864ba3e9525c7e6c83b2a1eca42d4b797a0c7c24d778e40fd95` | safetensors | MIT / Apache-2.0 | **Sì** | dal 28 dicembre 2026: scrive che cosa viene detto in una registrazione rovinata, per il restauro (`ML/zvista/scribe.py`, `Source/Large/Scribe.cpp`), e i testi delle lezioni dell'orecchio che legge. Impronta ricalcolata uguale a quella ufficiale. È l'ultimo Whisper con i pesi aperti |
| **FCPE**, F0 | `DDSP_200k.pt`, [ChiTu](https://huggingface.co/ChiTu/FCPE) | 43.362.881 | `8544427eebbf2baef6213cc9a05057e46961617a8e5bd96975a0d42da6a09059` | pickle | MIT / CC BY-NC-SA 4.0 | **Sì, con riserva** | per le voci di RVC, dal vivo. Lo stesso file che Applio chiama `fcpe.pt`: si prende dalla pagina dell'autore, con la sua licenza |
| **CREPE full**, F0 | `full.pth`, [torchcrepe](https://github.com/maxrmorrison/torchcrepe) | 88.991.291 | `133225604dedd2e4005f8bbd1bd0a2ec073ba8b7a6cd31ff6d5edbbfa3539986` | pickle | MIT / MIT | **Sì** | per le voci di RVC |
| **Spin** e **Spin v2**, contenuto | `pytorch_model.bin`, [Applio](https://huggingface.co/IAHispano/Applio), [dr87](https://huggingface.co/dr87/spinv2_rvc) | 378.356.791 ciascuno | `057f12bf…`, `9a9ac0be…` (per intero in `Models/large/spin.txt`, `spin_v2.txt`) | pickle | MIT / MIT, come dicono le pagine | **Sì, con riserva** | per le voci di RVC che sono state allenate con questi |
| **HuBERT cinese, giapponese, coreano**, contenuto | `pytorch_model.bin`, [TencentGameMate](https://huggingface.co/TencentGameMate/chinese-hubert-base), [rinna](https://huggingface.co/rinna/japanese-hubert-base), [team-lucid](https://huggingface.co/team-lucid/hubert-base-korean) | circa 377.550.000 ciascuno | per intero in `Models/large/hubert_*.txt` | pickle | MIT, Apache-2.0, Apache-2.0 | **Sì** | come sopra |
| **DeepFilterNet3**, pulizia del parlato | `DeepFilterNet3_onnx.tar.gz`, [Rikorose](https://github.com/Rikorose/DeepFilterNet) | 7.983.136 | `c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616` | ONNX | MIT o Apache-2.0 | **Sì** | Audio Cleanup: Speech, per i file con voci di RVC |
| **CAMPPlus**, chi parla in 192 numeri | `campplus_cn_common.bin`, [funasr](https://huggingface.co/funasr/campplus) | 28.036.335 | `3388cf5fd3493c9ac9c69851d8e7a8badcfb4f3dc631020c4961371646d5ada8` | pickle | [Apache-2.0](https://github.com/modelscope/3D-Speaker) / Apache-2.0 | **Uso interno** | serve a Seed-VC |
| **UTMOS22 strong**, voti di naturalezza | `utmos22_strong_step7459_v1.pt`, [tarepan/SpeechMOS](https://github.com/tarepan/SpeechMOS) | 411.179.119 | `38aa51ab79e2a4e09a1449758a4b37e9cbb2e8235a49662a732d33a9ba1e9bff` | pickle | MIT / MIT | **Uso interno** | giudice del laboratorio, addestrato su voti umani di parlato: nel canto dà 1,4 anche alle registrazioni vere |
| **NISQA-TTS**, voti di naturalezza | `nisqa_tts.tar`, [gabrielmittag/NISQA](https://github.com/gabrielmittag/NISQA) | 1.237.159 | `c556a954cd9536360b4fe6f524ad432816509cd22f436f345b281a7851360656` | pickle | MIT / CC BY-NC-SA 4.0 | **Uso interno** | come sopra |
| **Audiobox Aesthetics**, voti su parlato, canto e suoni | `model.safetensors`, [facebook](https://huggingface.co/facebook/audiobox-aesthetics) | 415.472.992 | `a5a3c2412649cc2384ec525ffd5180ce6c4778f43bed6108e0a1303de04d014e` | safetensors | CC BY 4.0 / CC BY 4.0 | **Uso interno** | giudice del laboratorio (`zvista/sung.py`): quanto è gradevole, utile e ben fatto un suono |
| **SingMOS Pro**, voti di naturalezza del canto | `ft_wav2vec2_large_ll60k_mdf_p1_200epochs_all_192epochs.pth`, [South-Twilight](https://github.com/South-Twilight/SingMOS/releases) | 1.270.054.673 | `85be234135b95d0264269d5f5ce00a361ae8fbd5ed4e6551f13cc6ce3b198f6a` | pickle | MIT / MIT, voti [CC BY 4.0](https://huggingface.co/datasets/TangRain/SingMOS-Pro) | **Uso interno** | giudice del laboratorio; quasi tutti i cantanti dei voti sono cinesi e giapponesi |
| **OpenVoice V2**, convertitore di timbro | `converter/checkpoint.pth`, [myshell-ai](https://huggingface.co/myshell-ai/OpenVoiceV2) | 131.320.490 | `9652c27e92b6b2a91632590ac9962ef7ae2b712e5c5b7f4c34ec55ee2b37ab9e` | pickle | [MIT](https://github.com/myshell-ai/OpenVoice) / MIT | **Uso interno** | provato come travestimento per le lezioni: peggio del nostro, non si usa |
| **ECAPA-TDNN**, verificatore di parlante | `embedding_model.ckpt`, [speechbrain](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) | 83.316.686 | `0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2` | pickle | Apache-2.0 | **Uso interno** | giudice esterno del laboratorio; dati VoxCeleb, raccolti dalla rete |
| **wav2vec2 XLSR-53 italiano**, lettere sentite da un italiano | `pytorch_model.bin`, [jonatasgrosman](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-italian) | 1.262.114.199 | `14040a54d1e0caecd8b2271fdd2d96653be45702c7bc8765354140d864fb445a` | pickle | Apache-2.0 | **Uso interno** | giudice dell'accento: scrive lettera per lettera, senza indovinare le parole; dati Common Voice |
| **wav2vec2 LV-60 eSpeak**, suoni in alfabeto fonetico | `pytorch_model.bin`, [facebook](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft) | 1.263.535.127 | `3173bde9e9ce490fa0f989e413c42f25bc1820c020adc1e6b9b87025b3cfcc5e` | pickle | Apache-2.0 | **Uso interno** | giudice dei suoni; dati Common Voice |
| **ECAPA VoxLingua107**, lingua parlata | `embedding_model.ckpt`, [speechbrain](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa) | 84.474.355 | `ab750d5c06d713477045fa798fab5d33e959dbc0dfe4de510a9a47844c79a19a` | pickle | Apache-2.0 | **Uso interno** | giudice: quanto suona italiano e non inglese; dati raccolti da YouTube |
| la sua classifica delle lingue | `classifier.ckpt`, stessa pagina | 762.555 | `a50d9024ff58d317031c9787d4c6c614d454a87a8ef32f9d36338cd3ff57adbc` | pickle | Apache-2.0 | **Uso interno** | come sopra |
| **NISQA 2.0**, interruzioni, colorazione, rumore | `nisqa.tar`, [gabrielmittag/NISQA](https://github.com/gabrielmittag/NISQA) | 1.051.663 | `7ec4cf937514dd3f8860b21e66fabd8ca87a168572675ef8d979c4c4ad2e805c` | pickle | MIT / CC BY-NC-SA 4.0 | **Uso interno** | giudice; impronta del file scaricato, il sito non ne dichiara una |

BigVGAN v2 e Pupu-Vocoder leggono lo stesso spettrogramma (44.100 Hz, FFT 2048, salto 512, 128 bande, logaritmo naturale). Si possono scambiare senza riaddestrare la rete che li precede [D].

## 2 Altri vocoder

| Pesi | File e pagina | Byte | SHA-256 | Formato | Licenza: codice / pesi | Verdetto | Motivo |
|---|---|---|---|---|---|---|---|
| BigVGAN v2, discriminatore e ottimizzatore | `bigvgan_discriminator_optimizer.pt`, [nvidia](https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x) | 1.525.718.216 | `8e356f94202c588bc0ddac381be12ea822a68cb1cb26095de30831a59532de54` | pickle | MIT / MIT | Uso interno | serve solo a riaddestrare |
| Pupu-Vocoder large | `pupuvocoder_large/checkpoint/epoch-0026_step-2315282_loss-46.095750/model.safetensors`, [spellbrush](https://huggingface.co/spellbrush/AliasingFreeNeuralAudioSynthesis) | 536.315.052 | `bf9a439dd1c17719a3a5f2c44ac209a08391b234a8d1e56fb8dcae0fc8904b43` | safetensors | MIT / MIT | Non chiaro | come il piccolo; 122 M |
| MioVocoder | `model.safetensors`, [Aratako](https://huggingface.co/Aratako/MioVocoder) | 60.989.884 | `e1a73d7fb10d1bf1e84aacc7bf096d77e5816529ad6bf4dd4a35a09b1efa1597` | safetensors | MIT | Non chiaro | parte da Pupu small e ne eredita i dati [D]; insiemi giapponesi non elencati |
| RiFornet, generatore | `Hiformer_44.1khz/g_00280000`, [Respair](https://huggingface.co/Respair/RiFornet_Vocoder) | 170.165.650 | `930eb98b0f85e7fae8408c08b35211716512a3ffa00be75e92f1a7f2d1c0fe10` | pickle | MIT | Non chiaro | oltre 1.100 ore private, provenienza ignota; per l'autore è sperimentale |
| RiFornet, discriminatore | `do_00280000`, [Respair](https://huggingface.co/Respair/RiFornet_Vocoder) | 795.622.724 | annotata solo in parte | pickle | MIT | Non chiaro | come sopra |
| PC-NSF-HiFiGAN 2025.02 | archivio `.oudep`, [OpenVPI](https://github.com/openvpi/vocoders/releases) | 52.760.610 | `ba7d43142d41f6900c8264b5662ca7125a50feb8760bb8b9615c61a8f5e6902e` | archivio | CC BY-NC-SA 4.0 | No | non commerciale. Lo stesso rilascio ha uno `.zip` da 52.675.337 byte, impronta non annotata |
| NSF-HiFiGAN 2024.02 | archivio `.zip`, [OpenVPI](https://github.com/openvpi/vocoders/releases) | 52.814.405 | non annotata | archivio | CC BY-NC-SA 4.0 | No | non commerciale |
| NSF-HiFiGAN v1 (12/2022) | tre file: `.zip`, versione da riaddestrare, ONNX, [OpenVPI](https://github.com/openvpi/vocoders/releases) | 52.778.967; 1.126.492.367; 52.842.923 | non annotate | archivio, ONNX | CC BY-NC-SA 4.0 | No | non commerciale |
| HSVocoder | [codice](https://github.com/IAHispano/HSVocoder), pesi non trovati | - | - | - | MIT / - | - | utile solo come ricetta |
| Vocos 44,1 kHz | [patriotyk](https://huggingface.co/patriotyk/vocos-mel-hifigan-compat-44100khz) | n.v. | n.v. | n.v. | MIT | Non chiaro | solo audiolibri ucraini; 80 bande, parametri dello spettrogramma non scritti |
| Vocos 48 kHz | `kittn/vocos-mel-48khz-alpha1` † | n.v. | n.v. | n.v. | MIT | Non chiaro | dati non dichiarati |
| LoFiVocoder | indirizzo non annotato | n.v. | n.v. | n.v. | MIT / in un file non letto | Non chiaro | dati anche CC BY-SA |
| HiFi-GAN originale | [jik876](https://github.com/jik876/hifi-gan), solo Google Drive | n.v. | nessuna pubblicata | n.v. | MIT / non scritta | Non chiaro | 22,05 kHz: comunque inadatto |

I discriminatori di Pupu-Vocoder small sono pubblicati accanto al modello (`model_1` ... `model_4.safetensors`: 118.557.612, 263.092.072, 5.695.720 e 1.560.888 byte). Impronte non annotate. I file `optimizer.bin`, `scheduler.bin` e `random_states_0.pkl` sono pickle e non servono.

## 3 Altri stimatori di F0

| Pesi | File e pagina | Byte | SHA-256 | Formato | Licenza: codice / pesi | Verdetto | Motivo |
|---|---|---|---|---|---|---|---|
| RMVPE, versione ONNX | `rmvpe.onnx`, [lj1995](https://huggingface.co/lj1995/VoiceConversionWebUI) | 361.688.443 | `5370e71ac80af8b4b7c793d27efd51fd8bf962de3a7ede0766dac0befa3660fd` | ONNX | Apache-2.0 / nessuna | Uso interno | come `rmvpe.pt` |
| RMVPE, rilascio di chi lo ha riaddestrato | `rmvpe-onnx.zip`, [yxlllc](https://github.com/yxlllc/RMVPE/releases) | 334.213.248 | `72b7cfda722bd2697cab537b38ece2698dfe18d8f3487735608d62e82a583ed8` | archivio | nessuna | Uso interno | lo stesso rilascio ha `rmvpe.zip`, 340.638.958 byte, senza impronta. Che coincida con `rmvpe.pt` è n.v. |
| FCPE | `DDSP_200k.pt`, [ChiTu](https://huggingface.co/ChiTu/FCPE) | 43.362.881 | `8544427eebbf2baef6213cc9a05057e46961617a8e5bd96975a0d42da6a09059` | pickle | [MIT](https://github.com/CNChTu/FCPE) / CC BY-NC-SA 4.0 | No | non commerciale. [Applio](https://huggingface.co/IAHispano/Applio) ridistribuisce lo stesso file, stessa impronta, come se fosse MIT |
| FCPE, versione precedente | `fcpe_c_v001.pt`, nel pacchetto torchfcpe | n.v. | n.v. | pickle | MIT / n.v. | Non chiaro | licenza dei pesi non trovata |
| PESTO | [SonyCSLParis](https://github.com/SonyCSLParis/pesto) | n.v. | n.v. | n.v. | LGPL-3.0 / non separata | Sì, con riserva | addestrato su MIR-1K; nome e impronta del file da leggere |
| CREPE | non riaperto | n.v. | n.v. | n.v. | MIT, non riverificata | - | superato per qualità e velocità |

## 4 Altri encoder di contenuto

| Pesi | File e pagina | Byte | SHA-256 | Formato | Licenza: codice / pesi | Verdetto | Motivo |
|---|---|---|---|---|---|---|---|
| ContentVec, formato originale | `hubert_base.pt` in [RVC](https://huggingface.co/lj1995/VoiceConversionWebUI), `contentvec_base.pt` in [Applio](https://huggingface.co/IAHispano/Applio): stesso file | 189.507.909 | `f54b40fd2802423a5643779c4861af1e9ee9c1564dc9d32f54f20b5ffba7db96` | pickle | MIT / non dichiarata | Non chiaro | il nome dice HuBERT, l'impronta dice ContentVec |
| ContentVec in RVC, formato transformers | `hubert_base/pytorch_model.bin`, [RVC](https://huggingface.co/lj1995/VoiceConversionWebUI) | 189.206.711 | `cc8c20f4b90a520757260197a3ff2505705a7adbd20ad9eeaa4e1a9b38442ef5` | pickle | MIT / non dichiarata | Non chiaro | che sia ContentVec è una deduzione dal nome e dalla cartella [D] |
| SPIN | in [Applio](https://huggingface.co/IAHispano/Applio); metodo in [vectominist/spin](https://github.com/vectominist/spin) | 378.356.791 | `057f12bfda54e2d486d86a52a3beb2a07c96a888bc6ac0c382c12ac18dbd500c` | pickle | n.v. | Non chiaro | meglio rifarlo partendo da HuBERT base: secondo gli [autori](https://ar5iv.labs.arxiv.org/html/2305.11072) bastano 45 minuti su una scheda [A] |
| SPIN v2 | [dr87](https://huggingface.co/dr87/spinv2_rvc), uguale in Applio | 378.356.791 | `9a9ac0be326057b17607a988be497793817f8274e987cf691a1b61192510f823` | pickle | MIT | Non chiaro | rete di partenza e dati non dichiarati |
| HuBERT cinese | in [Applio](https://huggingface.co/IAHispano/Applio) | 377.552.987 | `2fefccd26c2794a583b80f6f7210c721873cb7ebae2c1cde3baf9b27855e24d8` | pickle | MIT † | Non chiaro | non serve per l'italiano |
| HuBERT giapponese | in [Applio](https://huggingface.co/IAHispano/Applio) | 377.554.841 | `6c023ccb71e4c2b5a324c94fc5ebe12403d3081c5f370df229892419996fd113` | pickle | Apache-2.0 † | Non chiaro | come sopra |
| HuBERT coreano | in [Applio](https://huggingface.co/IAHispano/Applio) | 377.554.841 | `931f6232879f8eadf7dbd9e00e1fa4cac61ad269af89d509b2ed75009b1a02c5` | pickle | n.v. | Non chiaro | come sopra |

Per WavLM, XLS-R e gli altri encoder abbiamo letto le licenze ma non le impronte dei file: vedi il [dossier](../research/dossier.md), parti 4.7 e 4.8.

## 5 Pesi base di RVC, di Applio e della comunità

Sono modelli completi, non vocoder: il decodificatore non si può usare da solo.

**RVC, versione 2** ([pagina](https://huggingface.co/lj1995/VoiceConversionWebUI)). Il file di licenza è MIT più una clausola in cinese che limita il pacchetto alla ricerca. Verdetto: **non chiaro**, trattati come non distribuibili. Formato pickle.

| File | Byte | SHA-256 |
|---|---|---|
| `f0G32k.pth` | 73.950.049 | `2332611297b8d88c7436de8f17ef5f07a2119353e962cd93cda5806d59a1133d` |
| `f0D32k.pth` | 142.875.703 | `bd7134e7793674c85474d5145d2d982e3c5d8124fc7bb6c20f710ed65808fa8a` |
| `f0G40k.pth` | 73.106.273 | `3b2c44035e782c4b14ddc0bede9e2f4a724d025cd073f736d4f43708453adfcb` |
| `f0D40k.pth` | 142.875.703 | `6b6ab091e70801b28e3f41f335f2fc5f3f35c75b39ae2628d419644ec2b0fa09` |
| `f0G48k.pth` | 75.465.569 | `b5d51f589cc3632d4eae36a315b4179397695042edc01d15312e1bddc2b764a4` |
| `f0D48k.pth` | 142.875.703 | `2269b73c7a4cf34da09aea99274dabf99b2ddb8a42cbfb065fb3c0aa9a2fc748` |

**Applio, RefineGAN** ([pagina](https://huggingface.co/IAHispano/Applio)). Dichiarati MIT; dati e ore di addestramento non trovati. Verdetto: **non chiaro**. Formato pickle.

| File | Byte | SHA-256 |
|---|---|---|
| `f0G24k.pth` | 140.589.653 | `182901b02c47fd065a885d7f0b4b1256d8667373d687434e840a557fb4d3d5e3` |
| `f0D24k.pth` | 188.158.474 | `a2207181b3fe6d91bb54355ab9822905e64f3e40f3793045f770bfb407a1d5f3` |
| `f0G32k.pth` | 140.604.497 | `daad0a22ade3a1f206a65432ffe1705d090631b856d46781a8703e4ce0203484` |
| `f0D32k.pth` | 188.166.756 | `3156102c0578a5c4a426a00e454abff274f287f4146c9db757546d36544296f7` |

**HSVC versione 5** ([pagina](https://huggingface.co/IAHispano/Applio), [codice](https://github.com/IAHispano/HSVC)). Codice MIT; per i pesi gli autori scrivono che la licenza non dimostra i diritti su tutto l'audio. Verdetto: **uso interno**, come confronto. Formato pickle.

| File | Byte | SHA-256 |
|---|---|---|
| `HSVC-Base-48k_v5_21M.pth` | 87.285.876 | `aa37d08b03a6e0ee31852fcae65314fe490428192ed435674ee5dceae5be3763` |
| discriminatore | 20.362.091 | non annotata |
| encoder del riferimento | 10.595.223 | non annotata |

**Modelli di comunità per RVC**

| Pesi | File e pagina | Byte | SHA-256 | Licenza | Verdetto | Motivo |
|---|---|---|---|---|---|---|
| Italia 32k, generatore | `ItaIla_32k_G.pth`, [TheStinger](https://huggingface.co/TheStinger/itaila) | 443.246.162 | `40d0025d374f53c834db3ce7202e3658cc91d902045f31e1b9fae956807d7db0` | nessuna | No | nessuna licenza, dati non descritti |
| Italia 32k, discriminatore | `ItaIla_32k_D.pth`, [TheStinger](https://huggingface.co/TheStinger/itaila) | 857.126.906 | non annotata | nessuna | No | come sopra |
| TITAN 32, 40, 48k | [blaise-tk](https://huggingface.co/blaise-tk/TITAN) | n.v. | n.v. | Apache-2.0 | Non chiaro, verso il no | 11,15 ore di [Expresso](https://speechbot.github.io/expresso/), che è CC BY-NC 4.0; parte dai pesi di RVC |
| Ov2Super, RIN, Snowie e altri dell'elenco di Applio | non aperti | n.v. | n.v. | n.v. | Non chiaro | licenze e dati non letti |

## 6 Cosa non è stato verificato

- I dati di BigVGAN v2, nome per nome.
- La licenza dei pesi ContentVec secondo i loro autori.
- Se si possano distribuire pesi con licenza permissiva addestrati da altri su dati non commerciali: serve un legale.
- Se `rmvpe.pt` sia proprio il rilascio pubblicato da chi lo ha riaddestrato.
- Le impronte segnate "non annotata" e i file segnati n.v.
- Il comportamento di questi pesi su falsetto, vocal fry e sussurro.

#!/usr/bin/env bash
# Fetches the pre-trained weights that were chosen in docs/research (each from its official page) and checks their fingerprints.
# They stay local (ML/data is ignored by git). Licences and limits: docs/datasets/pretrained_registry.md.
set -u
cd "$(dirname "$0")/data/pretrained" || exit 1
HF=https://huggingface.co
get() { # folder file url sha256
  mkdir -p "$1"
  if [ -f "$1/$2" ] && echo "$4  $1/$2" | sha256sum -c --status 2>/dev/null; then echo "ready    $1/$2"; return; fi
  curl -fsSL --retry 5 --retry-delay 3 -C - -o "$1/$2" "$3" || { echo "FAILED   $1/$2"; return; }
  if [ -n "$4" ]; then echo "$4  $1/$2" | sha256sum -c --status && echo "verified $1/$2" || echo "WRONG FINGERPRINT $1/$2"; else echo "fetched  $1/$2 $(sha256sum "$1/$2" | cut -c1-64)"; fi
}
case "${1:-all}" in
  pupu|all)
    P=$HF/spellbrush/AliasingFreeNeuralAudioSynthesis/resolve/main/pupuvocoder
    get pupu_small args.json "$P/args.json" ""
    get pupu_small model.safetensors "$P/checkpoint/epoch-0051_step-2553605_loss-62.135194/model.safetensors" 62320716a66f7312584a41b48e5e87bf7969cc88a44cdafed46eb2c6129f9dfe ;;&
  bigvgan|all)
    B=$HF/nvidia/bigvgan_v2_44khz_128band_512x/resolve/main
    get bigvgan_44k_512 config.json "$B/config.json" ""
    get bigvgan_44k_512 bigvgan_generator.pt "$B/bigvgan_generator.pt" d9fe7ec6bd0b44ed9d66973d5012d8181c1570b01e5c72df51973e241dccd357 ;;&
  contentvec|all)
    C=$HF/lengyue233/content-vec-best/resolve/main
    get contentvec config.json "$C/config.json" ""
    get contentvec pytorch_model.bin "$C/pytorch_model.bin" d8dd400e054ddf4e6be75dab5a2549db748cc99e756a097c496c099f65a4854e ;;&
  hubert|all)
    H=$HF/facebook/hubert-base-ls960/resolve/main
    get hubert_base config.json "$H/config.json" ""
    get hubert_base pytorch_model.bin "$H/pytorch_model.bin" 062249fffb353eab67547a2fbc129f7c31a2f459faf641b19e8fb007cc5c48ad ;;&
  f0|all)
    get rmvpe rmvpe.pt "$HF/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt" 6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193
    get swiftf0 model.onnx "https://github.com/lars76/swift-f0/raw/main/swift_f0/model.onnx" 6385e8c2ebc3872e82c9ff5946228de44cd3be77a750ea53698b7dbfe94b0a22 ;;
esac

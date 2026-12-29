"""Our structure against the one of torchaudio with the same weights, and the speed on the card."""
import sys, time
sys.path.insert(0, "ML")
import torch, torchaudio
from zvista import hubert
torch.cuda.set_per_process_memory_fraction(0.6)
m = hubert.load("hubert_base")
ref = torchaudio.models.hubert_base().eval()
sd = {}
for k, v in m.state_dict().items():
    p = k.split(".")
    if p[0] == "convs": sd[f"feature_extractor.conv_layers.{p[1]}.conv.weight"] = v
    elif p[0] == "first": sd[f"feature_extractor.conv_layers.0.layer_norm.{p[1]}"] = v
    elif p[0] == "norm": sd[f"encoder.feature_projection.layer_norm.{p[1]}"] = v
    elif p[0] == "project": sd[f"encoder.feature_projection.projection.{p[1]}"] = v
    elif p[0] == "start": sd[f"encoder.transformer.layer_norm.{p[1]}"] = v
    elif p[0] == "layers":
        n = {"q": "attention.q_proj", "k": "attention.k_proj", "v": "attention.v_proj", "o": "attention.out_proj", "n1": "layer_norm", "n2": "final_layer_norm", "a": "feed_forward.intermediate_dense", "b": "feed_forward.output_dense"}[p[2]]
        sd[f"encoder.transformer.layers.{p[1]}.{n}.{p[3]}"] = v
torch.nn.utils.parametrize.remove_parametrizations(ref.encoder.transformer.pos_conv_embed.conv, "weight") if hasattr(ref.encoder.transformer.pos_conv_embed.conv, "parametrizations") else torch.nn.utils.remove_weight_norm(ref.encoder.transformer.pos_conv_embed.conv)
sd["encoder.transformer.pos_conv_embed.conv.weight"] = m.position.weight
sd["encoder.transformer.pos_conv_embed.conv.bias"] = m.position.bias
missing = ref.load_state_dict(sd, strict=False)
print("not loaded:", [k for k in missing.missing_keys if "aux" not in k], missing.unexpected_keys)
ref = ref.cuda()
x = torch.randn(2, 48000).cuda() * 0.1
with torch.inference_mode():
    a = m(x, (6, 12))
    b = ref.extract_features(x)[0]
    print("largest difference, layers 6 and 12:", float((a[0] - b[5]).abs().max()), float((a[1] - b[11]).abs().max()), a[1].shape)
    x = torch.randn(8, 16000 * 20).cuda()
    with torch.autocast("cuda", torch.float16):
        m(x); torch.cuda.synchronize(); t = time.time(); m(x); torch.cuda.synchronize()
    print("speed", round(160 / (time.time() - t)), "x real time,", round(torch.cuda.max_memory_allocated() / 2**30, 2), "GB")

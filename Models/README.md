# Models

`large/` holds the graphs and tables of the big networks, without their numbers ([how they come into the plug-in](../docs/architecture/large_engine.md)); `large/rvc.zip` those for
[voices of RVC and Applio](../docs/architecture/rvc.md). Only SwiftF0, 135 kB, is there as a whole.

What follows is about the light engine.

The networks inside the plug-in. Each `.zvn` file in this folder is embedded when the plug-in is built. **There are none yet:** the official
training has not been run. Without the files everything builds, voices cannot be made, the original is passed through unchanged, and the plug-in says so.

| Files | Task |
|---|---|
| `listener_live`, `listener_balanced`, `listener_high` | hears what is said: 256 numbers per frame from the plug-in's own analysis |
| `core_live`, `core_balanced`, `core_high` | content and performance to the features from which the operator of a voice answers with envelopes |

A quality without files of its own uses those of the next one. The three differ in how far they look ahead: 23, 163 and 627 ms.

All of them are trained from scratch by this project (`ML/`) on data whose licences allow it ([dataset registry](../docs/datasets/dataset_registry.md)).
The Listener learns from the answers of HuBERT base (Apache-2.0), which is not part of the plug-in. Licence: AGPL-3.0, like the plug-in.

A file holds a description, the weights, some frames with the answers of the training environment, and a checksum. The plug-in works these
frames out again before it uses a network, and refuses the file with a reason if the answers differ.

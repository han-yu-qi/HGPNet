# HGPNet

HGPNet is a hypergraph-guided network for crystal property prediction. It combines
local distance messages and infinite-periodic potential messages with explicit
three-body and four-body geometric information.

## Model architecture

[![HGPNet model architecture](assets/model_architecture.png)](assets/model_architecture.svg)

[Download the vector diagram (SVG)](assets/model_architecture.svg).

The left panel shows the full prediction pipeline; the right panel expands one
HGP interaction layer, including higher-order messages, local bond updates and
atomic feature fusion.

Each three-body hyperedge contains a central atom and two periodic neighbors;
each four-body hyperedge contains a central atom and three periodic neighbors.
Distances use Gaussian radial bases and angles use Fourier features. Separate
role-aware branches encode the two interaction orders with widths 96 and 64.
At each of three message-passing layers, their messages update both atomic
features and the corresponding image-resolved local bonds. Normalized-sigmoid
group fusion combines local and higher-order messages; mean pooling and an MLP
produce a scalar property. The complete model has 2,616,269 trainable parameters
and uses L1 loss consistently across the main tasks.

The implementation is organized into model, geometry/data, training and
experiment modules. Main experiments and explicit ablations have separate
entry points; historical architectures and machine-specific scripts are not
included. Existing tensor-format compatibility is isolated in `compatibility.py`.


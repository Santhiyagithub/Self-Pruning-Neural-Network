# Self-Pruning Neural Network on CIFAR-10

An implementation for a neural network that dynamically prunes itself during training by embedding bounded gate multipliers regulated by a global L1 penalty threshold. Complete PyTorch framework supporting the analysis between architectural sparse decay against performance loss using multiple variable lambda variables.

### Architecture Features:
- Replaces base `nn.Linear` layers with custom `PrunableLinear` matrices.
- Embedded learnable Sigmoid Gates.
- `CosineAnnealingLR` combined with `Adam` optimizer logic.
- Self-sufficient training loop computing cross entropy combined with a dynamically structured SparsityLoss equation calculation.

## Requirements:
To install dependencies locally:
```bash
pip install -r requirements.txt
```

## Running the model:
To execute the lambda test matrix across CIFAR-10 data:
```bash
python self_pruning_model.py
```

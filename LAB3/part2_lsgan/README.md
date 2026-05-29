# Part 2: LSGAN for Image Generation

This project trains an unconditional convolutional LSGAN on:

1. FashionMNIST
2. KMNIST

## Structure

```text
part2_lsgan/
├── data/
├── checkpoints/
├── outputs/
│   ├── samples/
│   ├── plots/
│   ├── grids/
│   └── fid/
├── config.py
├── dataset.py
├── models.py
├── train.py
├── generate.py
├── evaluate_fid.py
├── requirements.txt
└── README.md

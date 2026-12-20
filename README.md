**Network Intrusion Detection using Machine Learning in C**

A dependency-free C99 implementation of Gaussian Naive Bayes that classifies network-flow observations as BENIGN or SUSPICIOUS.

> The bundled dataset is synthetic and intended only for education. This is not a production intrusion-detection or security decision system.

## Features
- Gaussian Naive Bayes implemented from scratch in C.
- Six numeric flow features and a binary target.
- CSV parsing and validation.
- Stable mean/variance estimation using Welford's algorithm.
- Log-likelihood scoring to reduce underflow.
- Accuracy, precision, recall, F1 and confusion matrix.
- Batch prediction CLI and automated C tests.

## Input features
`duration_ms`, `bytes_per_second`, `packets_per_second`, `failed_connections`, `unique_destination_ports`, `outbound_ratio`.
Target `label`: 0 = BENIGN, 1 = SUSPICIOUS.

## Structure
```text
network-intrusion-detection-c/
├── data/                 # synthetic training data and unlabeled examples
├── reports/              # verification output
├── src/                  # C99 implementation
├── tests/                # C assertions
├── Makefile
└── README.md
```

## Windows PowerShell

Install GCC (for example, MSYS2 MinGW-w64) and add it to PATH.

```powershell
gcc --version
gcc -std=c99 -Wall -Wextra -Wpedantic -O2 src/main.c src/nb.c -o intrusion_detector.exe -lm
.\intrusion_detector.exe train data/network_flows.csv
.\intrusion_detector.exe evaluate data/network_flows.csv
.\intrusion_detector.exe predict data/sample_flows.csv
gcc -std=c99 -Wall -Wextra -Wpedantic -O2 tests/test_nb.c src/nb.c -o test_nb.exe -lm
.\test_nb.exe
```

If `make` is available: `make`, `make test`, `make run`.

The `predict` command trains on `data/network_flows.csv` and prints CSV predictions for the input file. Run it from the project root.

## Algorithm and evaluation
The model estimates a Gaussian distribution for each feature within each class and combines log likelihoods with class priors. The decision threshold is the larger posterior probability. Review precision and recall together; false alarms and missed intrusions both matter.

## Limitations
Gaussian Naive Bayes assumes conditionally independent, approximately Gaussian features. Synthetic performance does not indicate real-world performance. For research, use a legally obtained documented dataset, split by time/host to avoid leakage, compare models, tune thresholds, and obtain security-domain review.

## GitHub
Create an empty repository named `network-intrusion-detection-c`:

```powershell
git init
git add .
git commit -m "Add C network intrusion detection ML project"
git branch -M main
git remote add origin https://github.com/purushothamv-dev/014-network-intrusion-detection-c.git
git push -u origin main
```

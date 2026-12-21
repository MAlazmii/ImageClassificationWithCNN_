# Which clothes did the classifier mistake for shirts?

The final model got **8,727 of 10,000 images right** on the standard Fashion-MNIST test set. It called 1,615 items shirts, including 251 coats, 234 pullovers and 206 T-shirts or tops. Those three mistakes account for 691 of the 1,273 errors.

Shirt recall was 85.8% because the model found 858 of 1,000 shirts. Shirt precision was only 53.1% because 757 of its shirt predictions belonged to other classes. This distinction matters when the goal is to find a specific item in a catalogue.

[Training and evaluation code](train.py) · [Measurements and twelve errors](ten-epochs.json) · [Offline tests](test_evaluation.py)

## Confusion matrix

Each row contains 1,000 images of the actual class. Columns use the class numbers on the left and show what the model predicted. Bold counts are correct classifications. Precision reads down a column. Recall reads across a row.

| Actual class | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 · T-shirt/top | **743** | 3 | 16 | 14 | 3 | 1 | 206 | 0 | 14 | 0 | 88.9% | 74.3% |
| 1 · Trouser | 3 | **985** | 0 | 7 | 1 | 0 | 2 | 0 | 2 | 0 | 98.2% | 98.5% |
| 2 · Pullover | 11 | 1 | **693** | 8 | 45 | 0 | 234 | 0 | 8 | 0 | 89.8% | 69.3% |
| 3 · Dress | 14 | 13 | 6 | **898** | 5 | 0 | 57 | 0 | 7 | 0 | 90.4% | 89.8% |
| 4 · Coat | 2 | 0 | 34 | 45 | **663** | 0 | 251 | 0 | 5 | 0 | 90.3% | 66.3% |
| 5 · Sandal | 0 | 0 | 0 | 1 | 0 | **975** | 0 | 10 | 8 | 6 | 97.7% | 97.5% |
| 6 · Shirt | 63 | 0 | 22 | 17 | 17 | 0 | **858** | 0 | 23 | 0 | 53.1% | 85.8% |
| 7 · Sneaker | 0 | 0 | 0 | 0 | 0 | 12 | 0 | **969** | 1 | 18 | 95.6% | 96.9% |
| 8 · Bag | 0 | 1 | 1 | 3 | 0 | 1 | 6 | 2 | **986** | 0 | 93.5% | 98.6% |
| 9 · Ankle boot | 0 | 0 | 0 | 0 | 0 | 9 | 1 | 33 | 0 | **957** | 97.6% | 95.7% |

## When the model was confident and wrong

These examples use zero-based test indices. The last column is a softmax score. A score that rounds to 1 can still accompany an error.

| Index | Actual | Prediction | Score |
| ---: | --- | --- | ---: |
| 23 | Ankle boot | Sandal | 1.000000 |
| 2914 | Sneaker | Ankle boot | 0.999999 |
| 4693 | Sneaker | Ankle boot | 0.999950 |
| 5338 | T-shirt/top | Bag | 0.999924 |
| 5946 | Ankle boot | Sandal | 0.999897 |

## How I ran it

On 21 December 2026 I chose a fixed budget of ten epochs before training and evaluated the final weights once. This is a separate run from the [historical notebook and report](../README.md#recorded-result). It cannot resolve the difference between their scores.

- I normalized pixel values to 0–1 and split the official 60,000 training samples into 48,000 training and 12,000 validation examples using seed 42. The official test set stayed separate.
- The CNN used 32 and 64 filters in two convolutional stages, batch normalization, max pooling, a dense layer with 128 units and a ten-class output. It had 225,418 parameters. SGD used a learning rate of 0.01 and momentum of 0.9 with batches of 128.
- Training accuracy reached 95.91% and validation accuracy finished at 88.05%. Validation loss rose from 0.285 at epoch 3 to 0.387 at epoch 10 while training loss fell. That gap suggests overfitting. A useful follow-up would select a checkpoint using validation loss and compare several seeds before a fresh evaluation.

## Reproduce

Use an isolated Python 3.11 environment from the repository root. The measured CPU run used Python 3.11.7, TensorFlow 2.16.2, Keras 3.15.1, NumPy 1.26.4 and scikit-learn 1.8.0. The first full run downloads the [Zalando Fashion-MNIST dataset](https://github.com/zalandoresearch/fashion-mnist#fashion-mnist) through Keras if missing. I verified the four compressed files against the publisher's checksums. The JSON stores SHA-256 digests of the decoded arrays, with IDX headers removed.

```sh
python -m pip install -r requirements-dev.txt scikit-learn==1.8.0
python -m pytest --rootdir=. tests evaluation
python evaluation/train.py --full --epochs 10 --out rerun.json
```

To exercise training on generated noise without fetching any data, use `python evaluation/train.py --smoke --out smoke.json`. Both commands require a new output path. The script fixes the random seed, requests deterministic operations and uses one CPU thread. Scores can vary across environments. The offline checks validate the saved matrix, data hashes, training history and error ranking. They do not rerun ten epochs.

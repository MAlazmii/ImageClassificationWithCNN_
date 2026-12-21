# Image Classification with a CNN

A TensorFlow/Keras study of ten-class, 28 × 28 grayscale image classification, from IDX data loading to convolutional training and evaluation.

[Explore the notebook](ImageClassificationWithCNN.ipynb) · [Read the report](Report-ImageClassificationWithCNN%20-%20Google%20Docs.pdf)

## A new ten-epoch evaluation

The [error analysis](evaluation/README.md) covers all 10,000 Fashion-MNIST test images. The final model scored **87.27%**. It identified 858 of the 1,000 shirts but also called 757 other items shirts. The confusion matrix, training history and examples of confident mistakes are available with the [run data](evaluation/ten-epochs.json).

## Inside the experiment

The notebook builds a compact CNN with two convolutional stages (32 and 64 filters), batch normalization, max pooling, a 128-unit dense layer, and a ten-class softmax output. Inputs are normalized to `[0, 1]`, and 20% of the training data is reserved for validation with a fixed split seed.

Training is configured for 100 epochs with batches of 128, categorical cross-entropy, and momentum SGD. The notebook also plots training and validation accuracy and loss, evaluates a held-out test set, and saves the model as `fashion_mnist_model.keras`.

## Recorded result

![Saved training and validation accuracy and loss curves](assets/training-curves.png)

*Original training plot from the archived notebook.*

| Historical evaluation | Test accuracy | Test loss |
| --- | ---: | ---: |
| [Saved notebook output](https://github.com/MAlazmii/ImageClassificationWithCNN_/blob/014de21a5c4da6ae72fee4afc95c6ca6afef7d8c/ImageClassificationWithCNN.ipynb) | 90.84% | 0.6774 |
| [Project report, page 9](Report-ImageClassificationWithCNN%20-%20Google%20Docs.pdf) | 91.30% | 0.6321 |

I cite **90.84%** for the notebook run. Its saved training log stops partway through epoch 5 of 100, so the records cannot explain why the evaluations differ. Both results predate the current code.

## Open and run

Use Python 3.11 and an isolated environment:

```sh
python -m pip install -r requirements.txt
jupyter lab ImageClassificationWithCNN.ipynb
```

Run all cells from a fresh kernel. The notebook explicitly loads **Fashion-MNIST** using Keras; the first run downloads the dataset. Training is configured by `EPOCHS = 100`, which you can lower for an exploratory run. All random generators are seeded through Keras and deterministic TensorFlow operations are enabled. Reproducibility still depends on the software/hardware environment.

For existing local IDX data, `data_utils.load_mnist(path, kind='train')` and `kind='t10k'` validate headers, dimensions, counts and class ranges. IDX format alone cannot establish dataset identity; use Fashion-MNIST files for this experiment. Preprocessing supports variable sample counts while requiring 28 × 28 grayscale images.

## Maintenance validation

The model now uses the supported `SGD` optimizer and an explicit input layer. No augmentation is applied, matching the original executed training path; the unused augmentation generator was removed. Corrected notebook cells have cleared outputs so old metrics cannot be mistaken for a new run.

```sh
python -m pip install -r requirements-dev.txt
python -m pytest --rootdir=. tests evaluation
```

The validation checks corrupted IDX headers/counts, small valid datasets, preprocessing, and a real model build plus one training batch on synthetic images. The model smoke test uses TensorFlow 2.16.2/Keras 3.15.1 on Python 3.11. It does not reproduce the historical 90.84% accuracy, download the full dataset, or establish generalization performance. The saved figure and report retain the earlier results with that distinction explicit.

## Automated checks

GitHub Actions runs the validation suite with Python 3.11 on pushes and pull requests. It checks IDX handling, performs one synthetic training batch and verifies the ten-epoch report offline. Full training runs separately.

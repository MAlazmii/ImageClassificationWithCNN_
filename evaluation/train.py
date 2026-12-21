"""Re-evaluate the original Fashion-MNIST CNN with reproducible error reporting."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

# Set process defaults before importing numerical libraries. CPU only.
for name in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'TF_NUM_INTRAOP_THREADS', 'TF_NUM_INTEROP_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import numpy as np
import sklearn
from sklearn.model_selection import train_test_split

SEED = 42
CLASSES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
           'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']


def evaluate(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores)
    if (labels.ndim != 1 or not labels.size or labels.dtype.kind not in 'iu'
            or labels.min() < 0 or labels.max() >= 10 or scores.shape != (labels.size, 10)
            or not np.isfinite(scores).all() or (scores < 0).any()
            or not np.allclose(scores.sum(axis=1), 1, atol=1e-5)):
        raise ValueError('Expected class ids 0..9 and a normalized ten-class distribution per row')
    predicted = scores.argmax(axis=1)
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (labels, predicted), 1)
    confidence = scores.max(axis=1)
    misses = np.flatnonzero(labels != predicted)
    hardest = misses[np.argsort(-confidence[misses], kind='stable')[:12]]
    return dict(test_count=len(labels), test_accuracy=float(matrix.trace() / len(labels)),
                confusion_true_by_predicted=matrix.tolist(),
                most_confident_errors=[
                    dict(test_index=int(i), actual=int(labels[i]), predicted=int(predicted[i]),
                         confidence=float(confidence[i])) for i in hardest])


def build(tf):
    L = tf.keras.layers
    net = tf.keras.Sequential([
        L.Input(shape=(28, 28, 1)),
        L.Conv2D(32, 3, activation='relu'), L.BatchNormalization(), L.MaxPooling2D(2),
        L.Conv2D(64, 3, activation='relu'), L.BatchNormalization(), L.MaxPooling2D(2),
        L.Flatten(), L.Dense(128, activation='relu'), L.Dense(10, activation='softmax')
    ])
    net.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=.01, momentum=.9),
                loss='categorical_crossentropy', metrics=['accuracy'])
    return net


def run(smoke, epochs):
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    if smoke:
        # Deterministic noise exercises the same code path without a network request.
        rng = np.random.default_rng(SEED)
        train, test = [rng.integers(0, 256, (n, 28, 28), dtype=np.uint8) for n in (160, 30)]
        y, yt = np.arange(160) % 10, np.arange(30) % 10
    else:
        (train, y), (test, yt) = tf.keras.datasets.fashion_mnist.load_data()
        if (train.shape, y.shape, test.shape, yt.shape) != (
                (60000, 28, 28), (60000,), (10000, 28, 28), (10000,)):
            raise ValueError('Unexpected Fashion-MNIST split sizes')
    hashes = {name: hashlib.sha256(a.tobytes()).hexdigest() for name, a in
              zip(('train', 'labels', 'test', 'test_labels'), (train, y, test, yt))}
    x, xv, t, tv = train_test_split(train[..., None].astype('float32') / 255,
                                    tf.keras.utils.to_categorical(y, 10),
                                    test_size=.2, random_state=SEED)
    model = build(tf)
    history = model.fit(x, t, epochs=epochs, batch_size=128, validation_data=(xv, tv), verbose=2)
    scores = model.predict(test[..., None].astype('float32') / 255, batch_size=128, verbose=0)
    result = evaluate(yt, scores)
    assert sum(map(sum, result['confusion_true_by_predicted'])) == len(test)
    info = dict(seed=SEED, runtime=dict(python=platform.python_version(), numpy=np.__version__,
                tensorflow=tf.__version__, keras=tf.keras.__version__, sklearn=sklearn.__version__),
                train_count=len(x), validation_count=len(xv), epochs=epochs,
                batch_size=128, parameter_count=int(model.count_params()), device='CPU')
    if smoke:
        # Deliberately omit accuracy on noise and any association with the real classes.
        return dict(mode='synthetic smoke test only', **info, test_count=len(test),
                    confusion_totals_verified=True, finite_output=True,
                    prediction_sha256=hashlib.sha256(scores.tobytes()).hexdigest())
    return dict(mode='Fashion-MNIST', **info, **result, data_sha256=hashes,
                class_names=CLASSES, history=history.history)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke', action='store_true', help='offline training check on noise')
    mode.add_argument('--full', action='store_true', help='use Keras Fashion-MNIST, downloading if absent')
    parser.add_argument('--epochs', type=int, help='override 100 epochs on the full dataset')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.epochs is not None and (args.smoke or args.epochs < 1):
        parser.error('--epochs requires --full and a positive integer')
    if args.out.exists():
        parser.error('Choose a new output file')
    report = run(args.smoke, 1 if args.smoke else (args.epochs or 100))
    encoded = json.dumps(report, indent=2, allow_nan=False)
    with args.out.open('x') as f:
        print(encoded, file=f)
    print(args.out)

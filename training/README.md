# MNIST on CPU

The pinned training environment here targets Windows x64. On a Mac, use
the [C++ build instructions](../README.md#build-and-run-on-macos) for inference.
Recreate any Python environment locally. The Windows virtual environment and
CPU wheel pins are platform-specific.

From the repository root, run the offline check with a synthetic image.

~~~powershell
.\.venv\Scripts\python.exe training\check_mnist.py
~~~

Inspect the first training image and its label. The first run downloads MNIST
to the ignored `data/` directory. Later runs reuse it.

~~~powershell
.\.venv\Scripts\python.exe training\check_mnist.py --mnist
~~~

Each 28 × 28 grayscale image becomes a row of 784 FP32 features. For pixel
`(r, c)`, store `pixel / 255.0f` at index `28 * r + c`. A batch of one image
goes through 784 → 128 → ReLU → 10. Each final score corresponds to one
digit from 0 through 9. The check uses untrained weights.

## Train on CPU

~~~powershell
.\.venv\Scripts\python.exe training\train_mnist.py
~~~

The script checks the first eight images against torchvision's ToTensor.
In image 0 (digit 5), pixel (5, 23) has value 127. Five complete rows
occupy 140 slots, so column 23 lands at feature 163, with value 127/255
or about 0.498039. Flattening keeps each image in its own row.

Training shuffles 60,000 examples each epoch and uses Adam with learning
rate 0.001, batch size 128 and seed 42. After five epochs it evaluates
the 10,000 test images. Rerunning replaces the weights in
`models/local/mnist.pt` and the settings, versions and accuracy in
`models/local/mnist.json`. Both files are ignored by Git.

## Export for C++

After training, regenerate the local files from the repository root.

~~~powershell
.\.venv\Scripts\python.exe training\export_mnist.py
~~~

This reads `models/local/mnist.pt` and writes `mnist.mlp1` and `mnist.ref`
beside it. The model holds the two layers' weights and biases. The reference
file starts with `ref1 100 784 10` (examples, inputs, outputs). Each row has
the true label, 784 already normalized pixels and ten raw PyTorch scores
for digits 0 through 9. Use the first 100 test images in dataset order.

The small [offline example](../tests/fixtures) uses the same formats.
Its last label deliberately differs from the prediction so tests can
distinguish model agreement from accuracy. Run the first example in C++
or regenerate both tiny files with the training environment.

~~~powershell
.\build\Release\infer.exe tests\fixtures\tiny.mlp1 1 0
.\.venv\Scripts\python.exe training\export_mnist.py --fixture
~~~

## Recreate the environment on Windows

Python is optional for the C++ engine. These commands use Python 3.10 x64
and keep the training packages inside the project.

~~~powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r training\requirements.txt
.\.venv\Scripts\python.exe -m pip check
~~~

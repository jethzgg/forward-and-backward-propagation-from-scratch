# Forward and Backward Propagation from Scratch

How does a network turn a handwritten digit into ten probabilities, and how does a wrong prediction change its weights? These three notebooks trace both steps, from the chain rule to a working MNIST classifier.

The training example uses **NumPy** for the forward pass, gradient calculations, and parameter updates. It uses Keras to load MNIST and Matplotlib to visualize what happens inside the network.

## Notebook guide

Read the notebooks in order to build up the math, or start with the third notebook to train the classifier.

| Step | Notebook | What to look for |
| --- | --- | --- |
| 1 | [Forward propagation](ForwardPropagation.ipynb) | Follow five samples through a 3 → 4 → 2 network. Compare output shapes across NumPy, TensorFlow, and PyTorch, then inspect predictions from an untrained MNIST model. |
| 2 | [Backpropagation](BackPropagation.ipynb) | Trace the gradient of a single weight through the chain rule, then see how the derivatives fit into matrices. This notebook contains explanations and diagrams only. |
| 3 | [Training on MNIST](FP_BP_Example.ipynb) | Train the network, track loss and accuracy, and compare a digit's true label with its predicted class and ten output probabilities. |

## Getting started

You can read the notebooks and inspect their saved outputs on GitHub. To run them locally, start in a Python 3 virtual environment and run the following commands.

```bash
git clone https://github.com/jethzgg/forward-and-backward-propagation-from-scratch.git
cd forward-and-backward-propagation-from-scratch
python -m pip install jupyterlab numpy matplotlib tensorflow torch
python -m jupyterlab
```

Open a notebook in JupyterLab and run its cells from top to bottom. The first MNIST download requires an internet connection. If you only want to run `FP_BP_Example.ipynb`, you can omit `torch` from the installation command.

## MNIST architecture

Each pixel intensity is divided by 255 before the image is flattened. Each row of the input matrix represents one image.

```text
28 × 28 image  →  784 inputs  →  128 hidden units (ReLU)  →  10 probabilities (softmax)
```

For a batch of 64 images, inspect these entries in the `caches` dictionary returned by `forward_propagation`.

| Entry | Shape | Contents |
| --- | --- | --- |
| `A0` | 64 × 784 | Flattened images |
| `Z1` | 64 × 128 | Hidden layer values before ReLU |
| `A1` | 64 × 128 | Hidden layer activations after ReLU |
| `Z2` | 64 × 10 | Scores for digits 0–9 |
| `A2` | 64 × 10 | Class probabilities for each image |

## From equations to NumPy

The derivation in the second notebook uses column vectors. The training code stacks samples as rows and stores one neuron's weights per row of $W$. This explains the transpose in `np.dot(A_prev, W.T)`.

**Forward pass.** Starting with $A_0 = X$, each layer computes a weighted sum and applies its activation function. The hidden layer uses ReLU and the output layer uses softmax.

$$
Z_l = A_{l-1} W_l^\top + b_l, \qquad A_l = f_l(Z_l)
$$

**Backward pass.** For a batch of $m$ images with one-hot labels $Y$, softmax and mean cross-entropy give the output gradient $\Delta_2$. Propagating it through the hidden layer uses the ReLU mask stored implicitly in $Z_1$.

$$
\Delta_2 = \frac{A_2 - Y}{m}, \qquad
\Delta_1 = (\Delta_2 W_2) \odot \mathbf{1}_{Z_1 > 0}
$$

For each layer, `back_propagation` computes the weight gradient from the previous activations and sums the bias gradient across the batch.

$$
\nabla_{W_l} \mathcal{L} = \Delta_l^\top A_{l-1}, \qquad
\nabla_{b_l} \mathcal{L} = \sum_{i=1}^{m} \Delta_l[i, :]
$$

**Parameter update.** After each mini-batch, `update_parameters` applies gradient descent to every weight and bias using learning rate $\eta$.

$$
\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}
$$

## Saved training results

The MNIST example uses a learning rate of 0.1, a batch size of 64, and a NumPy seed of 42. The saved run reports averages over the training batches in each epoch.

| Epoch | Cross-entropy loss | Training accuracy |
| ---: | ---: | ---: |
| 1 | 0.3663 | 89.81% |
| 10 | 0.0569 | 98.45% |

The notebook loads the test set but never evaluates the trained model on it. **98.45% is training accuracy.**

To explore a prediction, change `image_idx` in the last cell to a value from 0 to 63 and rerun that cell. Compare the original digit with the two tallest bars in the softmax plot to see which classes the network considered most likely.

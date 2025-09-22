This project trains a character-level Transformer language model on the complete works of Shakespeare using **TensorFlow 2.x** and **Hugging Face Transformers**.
It demonstrates masked language modeling, training loops with `tf.function`, and text generation.

---

## 📂 Project Structure

* **`outputs/`** – training logs and checkpoints
* **`shakespeare.txt`** – dataset (downloaded automatically)
* **training script** – loads data, tokenizes characters, builds the Transformer model, and trains
* **TensorBoard logs** – available in `outputs/<timestamp>/logs`

---

## ⚙️ Features

* Character-level tokenizer (built from Shakespeare corpus)
* Configurable Transformer (layers, heads, hidden size)
* Masked token training with `[MASK]` and `[PAD]` support
* Checkpoint saving & restoring
* Training metrics tracked with TensorBoard
* Text generation with adjustable **temperature sampling**
* Attention weight visualization

---

## 🚀 Requirements

* Python 3.7+
* [TensorFlow 2.x](https://www.tensorflow.org/)
* [TensorFlow Datasets](https://www.tensorflow.org/datasets)
* [Transformers (Hugging Face)](https://huggingface.co/docs/transformers/index)
* NumPy, SciPy, Matplotlib

Install with:

```bash
pip install tensorflow tensorflow-datasets transformers numpy scipy matplotlib
```

---

## 📘 Usage

### 1. Run Training

```bash
python train.py
```

This will:

* Download `shakespeare.txt`
* Prepare a character-level dataset
* Train a Transformer (default: GPT-like)
* Save logs in `./outputs/<timestamp>/logs`
* Save checkpoints in `./outputs/<timestamp>/ckpts`

You can monitor training with:

```bash
tensorboard --logdir ./outputs
```

---

### 2. Generate Text

After training, you can generate new Shakespeare-style text:

```python
generate_text(model, start="ROMEO:", mask_token=mask_token, temperature=0.7)
```

Sample output:

```
ROMEO:
------
ROMEO: O, I will not...
```

---

### 3. Visualize Attention

```python
plot_attention_weights(attention_weights, sentence, layer=0)
```

This plots the attention weights across heads for a given input.

---

## 🏗 Model Config

* Layers: `8`
* Hidden size: `256`
* Attention heads: `8`
* Sequence length: `128`
* Masking probability: `15%`

Default: GPT-style LM (`TFOpenAIGPTLMHeadModel`).
BERT config is included but commented out.

---

## 📊 Training

* Loss: `SparseCategoricalCrossentropy`
* Optimizer: `Adam (1e-5)`
* Epochs: `300` (configurable)
* Logs + checkpoints every few epochs

---

## 📌 Notes

* Adjust `BATCH_SIZE`, `MAX_SEQ_SIZE`, and `EPOCHS` to fit your hardware.
* Code is written for educational/demo purposes (not optimized for large-scale training).
* Works with CPU/GPU/TPU depending on available devices.

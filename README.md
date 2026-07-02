# Custom Transformer with Knowledge Distillation &Efficient Inference

**Tech Stacks** `Python | PyTorch | CUDA | ONNX | NumPy`

* Implemented a decoder-only Transformer from first principles, including token embeddings, Multi-Head Self-Attention, RoPE, RMSNorm, SwiGLU, residual connections, and autoregressive generation, training the model from random initialization.
  
* Designed and trained a compact student Transformer through multi-stage knowledge distillation using logit, hidden-state, and attention map supervision, exploring architecture scaling for efficient language modeling.
  
* Engineered an optimized deployment pipeline with KV-cache based inference, INT8/INT4 quantization, and ONNX export to improve inference speed and reduce memory footprint.
  
* Benchmarked teacher and student models using perplexity, validation loss, compression ratio, inference latency, throughput, and GPU memory utilization to evaluate the accuracy efficiency trade-offs of model compression.

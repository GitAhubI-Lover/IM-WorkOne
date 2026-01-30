\# IM-work: ML Optimization Task (SwiGLU Fusion)



\## Task Objective

This task challenges an LLM to implement a \*\*Fused SwiGLU Activation Layer\*\* in PyTorch, a critical component in modern Transformer architectures (like Llama).



\## Difficulty \& Validation

\- \*\*Model Tested\*\*: `claude-3-haiku-20240307`

\- \*\*Sample Size\*\*: 100 iterations

\- \*\*Pass Rate\*\*: 25%

\- \*\*Key Challenge\*\*: The model must not only implement the mathematical formula $SwiGLU(x) = SiLU(xW + b) \\otimes (xV + c)$ but also fulfill the engineering constraint of \*\*weight fusion\*\* (using a single `nn.Linear` for both $W$ and $V$).



\## How to Run

1\. Set `ANTHROPIC\_API\_KEY`.

2\. Run `uv run main.py`.


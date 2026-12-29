<a href="https://goker.dev">
  <img align="right" src="https://raw.githubusercontent.com/gokerDEV/ann/master/assets/logo-animation.svg" width="44" alt="goker" />
</a>

[![License: MIT](https://img.shields.io/badge/license-MIT-111113.svg)](./LICENSE)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0-111113.svg)](#)
[![Series: The Return of the Living Dead](https://img.shields.io/badge/series-living%20dead-111113.svg)](https://goker.me/the-return-of-the-living-dead)

# ann

Interactive **SVG Artificial Neural Network & Backpropagation** visual lab in zero-dependency TypeScript — resurrected from goker's November 2014 Python backpropagation script.

**[Open Interactive SVG Neural Network Lab →](https://gokerdev.github.io/ann/)**

---

## What You Can Explore

- **Live SVG Neural Network Graph:** Edge thickness and color (`blue = +w`, `red = −w`) update continuously during training; hover any edge or neuron to inspect its exact weight, bias, activation, and gradient `∂L/∂w`.
- **2D Decision Surface & Hidden Hyperplanes:** Visualize each hidden neuron's linear boundary (`w₁x + w₂y + b = 0`) right over goker's original 2014 30-point homework dataset, **XOR**, **Concentric Circle**, or **Linear** datasets.
- **Interactive Architecture & Activations:** Switch between `2–2–1` (original 2014), `2–3–1`, `2–4–1`, and `2–5–3–1`, compare **Sigmoid**, **Tanh**, and **Leaky ReLU**, and watch the live **MSE Loss Curve**.

---

## Local Development

```bash
bun install
bun run dev      # Hot-reloading lab
bun run verify   # Typecheck + unit tests + production build
```

## Legacy 2014 Archive

The original November 2014 Python 2 + Matplotlib script and output figures are preserved intact in the [`legacy-2014`](https://github.com/gokerDEV/ann/tree/legacy-2014) branch and [`v1.0.0-legacy`](https://github.com/gokerDEV/ann/releases/tag/v1.0.0-legacy) git tag.

---

This is part of my ["The Return of the Living Dead"](https://goker.me/the-return-of-the-living-dead) project — returning 10+ year-old projects back to life with vibecoding (Gemini).

If you love free and open source software, [support me on GitHub](https://github.com/sponsors/gokerDEV).

---
<p>
  <a href="https://goker.dev">
    <img src="https://raw.githubusercontent.com/gokerDEV/ann/master/assets/logo.svg" height="28" alt="goker" align="right" />
  </a>
</p>

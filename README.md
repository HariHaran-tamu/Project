# Neural Network Playground

An interactive, from-scratch neural network visualizer built as an AI/ML course project — inspired by the ideas behind browser-based neural network playgrounds, reimplemented from first principles in TypeScript/React to demonstrate an understanding of forward propagation, backpropagation, regularization, and how architecture/hyperparameter choices shape a learned decision boundary.

Everything runs client-side in the browser: there's no backend, no model file, and no external ML library. The network (forward pass, backprop, weight updates) is implemented by hand in [`lib/nn.ts`](./lib/nn.ts).

## Features

- **Datasets**: circle, XOR, gaussian, and spiral for classification; plane and two-gaussians for regression, each with adjustable noise.
- **Engineered input features**: X₁, X₂, X₁², X₂², X₁X₂, sin(X₁), sin(X₂) — toggle any combination on/off and the network rebuilds its input layer live.
- **Configurable architecture**: add/remove hidden layers (up to 6) and neurons per layer (up to 8), with live decision-boundary thumbnails on every neuron.
- **Hyperparameters**: learning rate, activation function (tanh/sigmoid/ReLU/linear), L1/L2 regularization and rate, batch size, train/test split ratio.
- **Training controls**: play/pause, single-step, reset, and a live epoch counter.
- **Visualizations**: a network diagram with weight-colored connections, a per-neuron decision-boundary heatmap, the main output heatmap with the data scatter overlaid (with a discretize toggle for classification), and a live train/test loss chart.
- Light and dark mode, driven by the OS/browser color scheme.

## Project structure

```
lib/nn.ts            Node/Link/Network classes: forward prop, backprop, weight updates, regularization
lib/datasets.ts       Synthetic dataset generators (seeded, reproducible)
lib/features.ts        Engineered feature computation (x, y, x², y², xy, sin x, sin y)
lib/grid.ts            Shared per-neuron activation grid computation (one pass powers every heatmap)
lib/colors.ts           Diverging color scale for weights / classes / decision regions
lib/usePlayground.ts     The app's state machine: config, training loop, network (re)construction
components/            UI: header/toolbar, data panel, features panel, network diagram, output panel, charts
app/page.tsx            Top-level layout wiring the hook to the components
```

## Running locally

```bash
npm install
npm run dev
```

Then open http://localhost:3000.

To produce a production build locally (the same build Vercel runs):

```bash
npm run build
npm start
```

## Deploying to Vercel

1. **Push this project to a GitHub repository.** From this folder:
   ```bash
   git init                      # if not already a repo
   git add .
   git commit -m "Neural network playground"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<repo-name>.git
   git push -u origin main
   ```
2. **Import the repo in Vercel.** Go to https://vercel.com/new, sign in with GitHub, and select the repository. Vercel auto-detects Next.js — the default build command (`next build`) and output settings need no changes.
3. **Deploy.** Click Deploy. Vercel builds the app and gives you a live `*.vercel.app` URL.
4. **Keep it updated.** Every subsequent `git push` to `main` triggers a new production deployment automatically; pushes to other branches get their own preview URL.

No environment variables, database, or API keys are needed — the whole app is static/client-side.

## Notes on the implementation

The network engine (`lib/nn.ts`) follows the standard textbook feedforward/backprop algorithm: each `Node` tracks its bias, total input, output, and accumulated error derivative; each `Link` tracks its weight and accumulated error derivative. `forwardProp` computes layer-by-layer outputs; `backProp` propagates `dError/dOutput` backwards using the chain rule; `updateWeights` applies the batch-averaged gradient, with L1/L2 regularization added as an extra term on the weight update (L1 can zero out and "kill" a link, matching the classic playground's behavior of visibly pruning connections under L1 regularization).

Training runs as a real (if simplified) SGD loop: each "epoch" reshuffles the training set and processes it in mini-batches of the configured size, averaging gradients within a batch before each weight update — you can watch the loss curve and decision boundary evolve directly.

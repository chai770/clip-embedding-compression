# Compressing CLIP Embeddings with Exact and Randomized SVD

The CLIP encoder represents images as vectors in $\mathbb{R}^{512}$; this experiment asks whether SVD can be used to further reduce embeddings to spaces of dimension $\mathbb{R}^{k}$ for $k \leq 512$, while preserving the image retrieval quality of the CLIP encoder? We compare reducing the dimension of a gallery of 10,000 encoded images $X \in \mathbb{R}^{10,000 \times 512}$ to dimensions $k \in \{16, 32, 64, 128, 256\}$ using the exact and random SVD of $X$.

## Key Results

> At $k = 256$, exact and randomized SVD respectively recovered $95.4%$ and $94.6%$ of the full-dimensional CLIP's top-10 neighbors averaged over $500$ queries.  we observed that increasing $k$ increases the retrieval of the top-10 neighbors for both the exact and randomized SVD. The largest basis-construction speed-up from using randomized SVD compared to exact occurred at $k = 16$, with a $\times 12.68$ speed-up; however, we observed a low top-10 neighbor overlap of $\approx 30 %$ for both methods at this $k = 16$. For increasing $k$, we observe a reduction in the speed-up offered by randomized SVD compared to the exact SVD method.

## Set-Up

For a gallery of $10,000$ images and $500$ test query images, we first apply the CLIP encoder to both the gallery and query to form respectively $X \in \mathbb{R}^{10,000 \times 512}$ and $Q \in \mathbb{R}^{500 \times 512}$. We normalize each row of $X,Q$ and measure the similarity score to be $XQ^\intercal$. For each column in $XQ^\intercal$, we record the positions of the $10$ entries with the highest values, and form the binary neighbor matrix $A \in \mathbb{R}^{10,000 \times 500}$ to have for each column: an entry $1$ for each position of the top $10$ entries on $XQ^\intercal$, and $0$ everywhere else. 

We perform exact SVD on $X$ to obtain $X = U \Sigma V^\intercal$, and for $k \in \{16, 32, 64, 128, 256\}$ we take $V_k \in \mathbb{R}^{512 \times k}$ to be the matrix consisting of the first $k$-columns of $V$. The $k$-dimensional embeddings of the gallery and queries are given respectively by $X_k := X * V_k$ and $Q_k := Q * V_k$. we form a similarity score $X_k Q_k^\intercal$ and an binary neighbor matrix $A_k$ similarly as to $A$ using $X_k, Q_k$ rather than $X,Q$. We measure the top-10 overlap to be given as follows: for each query $j$, the dot product $A^\intercal_{:,j}(A_k)_{:,j}$ measures the amount of gallery images which appear in the top-10 for in each query $j$ for the CLIP embedding and the reduced $k$-embedding. We take the percentage overlap for the $j$-th query to be 

$$\text{overlap}_k(j) = \frac{1}{10} (A_{:,j})^\intercal(A_k)_{:,j}.$$

We define the overlap for the $k$-th trial to be an average of this overlap across all $500$ queries:

$$\text{Overlap}@10(k) := \frac{1}{500} \sum_{j = 1}^{500} \text{overlap}_k(j).$$

We measure the same-class precision to be as follows: if $y_i$ denotes the CIFAR-10 label of the $i$-th gallery image, and $z_j$ is the label of the $j$-th query, we count how many retrieved images share the query's label:

$$\text{Precision}@10(k) = \frac{1}{500 \cdot 10} \sum_{j = 1}^{500} \sum_{i = 1}^{10,000} (A_k)_{i,j} \textbf{1}\{y_i = z_j\}.$$

We measure both these quantities for the experiment above using the exact SVD, and then repeat this experiment for each $k$ using the randomized SVD instead. We perform the randomized SVD by first drawing a Gaussian matrix $\Omega \in \mathbb{R}^{512 \times (k+10)}$ with independent standard normal entries. Next, we form $X \Omega$ and perform a thin QR factorization to obtain $Q_0 R_0 = X \Omega$. Next, we perform one step of power iteration, to get 

$$Z = \text{orth}(X^\intercal Q_0) \quad \text{ and } W = \text{orth}(XZ),$$

where $\text{orth}$ returns the orthonormal columns from thin QR. We subsequently compute the SVD of the smaller matrix $B = W^\intercal X$ and take the leading $k$ right singular vectors to form $V_k$. We repeat the experiment done with the exact SVD using $V_k$ formed as described. Finally, we perform the above experiment one final time using Gaussian random projection (to obtain a baseline), where we sample $R_k \in \mathbb{R}^{512 \times k}$ with entries independently distributed as $\mathcal{N}(0, 1/k)$ and use $XR_k$ and $QR_k$ as the compressed embeddings. 

## Results

Full-dimensional CLIP achieved **87.8% same-class precision@10** across the 500 test queries.

![Top-10 overlap, same-class precision, and projection setup time by embedding dimension](figures/compression_comparison.png)

### Exact SVD

| $k$ | Overlap@10 | Precision@10 |
|---:|---:|---:|
| 16 | 30.8% | 82.2% |
| 32 | 54.0% | 88.1% |
| 64 | 73.5% | 87.7% |
| 128 | 86.3% | 87.9% |
| 256 | 95.4% | 87.9% |

### Randomized SVD

| $k$ | Overlap@10 | Precision@10 |
|---:|---:|---:|
| 16 | 29.9% | 82.5% |
| 32 | 52.7% | 87.9% |
| 64 | 71.9% | 87.8% |
| 128 | 85.2% | 88.0% |
| 256 | 94.6% | 87.8% |

### Gaussian random projection

| $k$ | Overlap@10 | Precision@10 |
|---:|---:|---:|
| 16 | 0.9% | 31.3% |
| 32 | 3.0% | 42.8% |
| 64 | 8.5% | 57.8% |
| 128 | 17.9% | 71.5% |
| 256 | 29.2% | 80.3% |

We observe comparable overlap and precision across all values of $k$ for both exact SVD and randomized SVD. The Gaussian random projection baseline achieves lower overlap and precision compared to the SVD methods. Overlap increased with $k$ for all three methods, while SVD precision stayed at around $88%$ for $k \geq 32$.  

## Reproducing the experiment

Run the commands below from the repository root. The experiment uses
Python for CLIP embedding extraction and Julia for retrieval, timing,
and plotting. The benchmark was run with Julia 1.13.4.

### 1. Extract the embeddings

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy torch torchvision transformers
python extract_benchmark_embeddings.py
deactivate
```

The script downloads CIFAR-10 and the `openai/clip-vit-base-patch32`
encoder on the first run. It selects 10,000 images from the CIFAR-10
training split for the gallery and 500 images from the test split for
queries, sampling equally across the ten classes with seed 42. It
writes the normalized embeddings, image indices, and class labels
to `data/benchmark_embeddings.npz`.

### 2. Run the compression benchmark

```bash
julia -e 'using Pkg; Pkg.add(["NPZ", "CairoMakie"])'
julia compare_compression_benchmark.jl
```

The benchmark compares exact SVD, randomized SVD, and Gaussian random
projection at ranks 16, 32, 64, 128, and 256. It averages the retrieval
metrics for each randomized method over five seeded trials and
reports median projection setup times after warm-up.

Projection setup time covers SVD basis construction or Gaussian matrix
generation. Applying the projection, scoring queries, and selecting neighbors are excluded from the setup measurement. Reported timings depend on the machine
and BLAS thread count. The reported run used 12 BLAS threads.

The script writes a comparison plot, summary metrics, and per-trial
measurements to `results/compression_comparison/`.

## Repository structure

```text
.
├── README.md
├── extract_benchmark_embeddings.py    # Extracts normalized CLIP embeddings
├── compare_compression_benchmark.jl   # Runs the benchmark and generates the plot
├── figures/
│   └── compression_comparison.png     # Copy of the plot displayed in this README
├── data/
│   └── benchmark_embeddings.npz      # Generated embeddings, image IDs, and labels
└── results/
    └── compression_comparison/
        ├── compression_comparison.png # Generated benchmark plot
        ├── metrics.csv               # Summary metrics by method and rank
        └── trials.csv                # Per-trial metrics, timings, and seeds
```

## Limitations / notes
In the future, one could investigate this experiment using different encoders compared to CLIP, those which perhaps have larger embedding dimension than $512$. 





using LinearAlgebra
using Statistics
using Random
using NPZ
using CairoMakie

const RANKS = [16, 32, 64, 128, 256]
const NEIGHBORS = 10

function top_neighbors(gallery, queries)
    scores = gallery * transpose(queries)
    indices = Matrix{Int32}(undef, NEIGHBORS, size(queries, 1))
    for (j, column) in enumerate(eachcol(scores))
        # partialsortperm resolves ties by smaller gallery row index.
        indices[:, j] = partialsortperm(column, 1:NEIGHBORS; rev=true)
    end
    return indices
end

function unit_rows(matrix, name)
    norms = sqrt.(sum(abs2, matrix; dims=2))
    all(x -> isfinite(x) && x > 0, norms) ||
        error("$name contains a zero or non-finite row norm")
    return matrix ./ norms
end

const OVERSAMPLING = 10
const POWER_ITERATIONS = 1
const SEED = 42

function thin_q(Y)
    factor = qr(Y)
    m, n = size(Y)
    return lmul!(factor.Q, Matrix{eltype(Y)}(I, m, n))
end

exact_basis(X) = svd(X; full=false).V

function randomized_basis(X, k, rng)
    ell = min(k + OVERSAMPLING, minimum(size(X)))
    Ω = randn(rng, eltype(X), size(X, 2), ell)
    U = thin_q(X * Ω)
    for _ in 1:POWER_ITERATIONS
        Z = thin_q(transpose(X) * U)
        U = thin_q(X * Z)
    end
    B = transpose(U) * X
    return svd(B; full=false).V[:, 1:k]
end

function gaussian_projection(X, k, rng)
    T = eltype(X)
    return randn(rng, T, size(X, 2), k) ./ sqrt(T(k))
end

function retrieval_metrics(retrieved, baseline, gallery_labels, query_labels)
    matches = 0
    same_class = 0
    for j in axes(retrieved, 2)
        original = view(baseline, :, j)
        for index in view(retrieved, :, j)
            matches += index in original
            same_class += gallery_labels[index] == query_labels[j]
        end
    end
    return (overlap=matches / length(retrieved), precision=same_class / length(retrieved))
end

function projected_metrics(X, Q, basis, baseline, gallery_labels, query_labels)
    retrieved = top_neighbors(X * basis, Q * basis)
    return retrieval_metrics(retrieved, baseline, gallery_labels, query_labels)
end

function save_plots(output, exact, randomized, gaussian, full_precision,
                    exact_seconds, random_seconds, gaussian_seconds)
    fig = Figure(size=(1400, 560))
    rank_ticks = (RANKS, string.(RANKS))
    for (col, metric, title, ylabel, reference) in (
        (1, :overlap, "Neighbor agreement", "Mean top-10 overlap (%)", 1.0),
        (2, :precision, "Category retrieval", "Same-class precision@10 (%)", full_precision),
    )
        ax = Axis(fig[1, col]; title, xlabel="Embedding dimensions", ylabel,
                  xscale=log2, xticks=rank_ticks)
        ylims!(ax, 0, 105)
        scatterlines!(ax, RANKS, 100 .* getproperty.(exact, metric);
                      color=:steelblue, label="Exact SVD")
        scatterlines!(ax, RANKS, 100 .* getproperty.(randomized, metric);
                      color=:darkorange, marker=:diamond, label="Randomized SVD")
        scatterlines!(ax, RANKS, 100 .* getproperty.(gaussian, metric);
                      color=:seagreen, marker=:utriangle, label="Gaussian projection")
        hlines!(ax, [100 * reference]; color=:gray, linestyle=:dash,
                label="Full CLIP")
        Legend(fig[2, col], ax; framevisible=false)
    end

    timing = Axis(fig[1, 3]; title="Projection setup time",
                  xlabel="Embedding dimensions", ylabel="Median seconds",
                  xscale=log2, yscale=log10, xticks=rank_ticks)
    hlines!(timing, [exact_seconds]; color=:steelblue, label="Exact SVD (reused across ranks)")
    scatterlines!(timing, RANKS, random_seconds;
                  color=:darkorange, marker=:diamond, label="Randomized SVD per rank")
    scatterlines!(timing, RANKS, gaussian_seconds;
                  color=:seagreen, marker=:utriangle, label="Gaussian matrix generation")
    Legend(fig[2, 3], timing; framevisible=false)
    save(joinpath(output, "compression_comparison.png"), fig)
end

function main(input, output, trials)
    trials >= 1 || error("Trials must be positive")
    data = npzread(input)
    X = unit_rows(Matrix{Float32}(data["gallery"]), "gallery")
    Q = unit_rows(Matrix{Float32}(data["queries"]), "queries")
    size(X) == (10_000, 512) || error("Expected a 10000 × 512 gallery, got $(size(X))")
    size(Q) == (500, 512) || error("Expected a 500 × 512 query matrix, got $(size(Q))")
    mkpath(output)

    gallery_labels = vec(data["gallery_labels"])
    query_labels = vec(data["query_labels"])
    length(gallery_labels) == size(X, 1) || error("Gallery label count does not match X")
    length(query_labels) == size(Q, 1) || error("Query label count does not match Q")

    baseline = top_neighbors(X, Q)
    args = (baseline, gallery_labels, query_labels)
    full_precision = retrieval_metrics(baseline, args...).precision
    println("Full CLIP precision@10: ", round(100 * full_precision; digits=1), "%")
    println("Warming up projection construction (excluded from timing)")
    basis = exact_basis(X)
    randomized_basis(X, first(RANKS), MersenneTwister(SEED))
    gaussian_projection(X, first(RANKS), MersenneTwister(SEED))
    exact = [projected_metrics(X, Q, view(basis, :, 1:k), args...) for k in RANKS]

    exact_times = zeros(trials)
    random_times = zeros(length(RANKS), trials)
    gaussian_times = similar(random_times)
    random_metrics = Matrix{eltype(exact)}(undef, length(RANKS), trials)
    gaussian_metrics = similar(random_metrics)
    for trial in 1:trials
        println("Timing trial $trial/$trials")
        exact_times[trial] = @elapsed exact_basis(X)
        for (i, k) in enumerate(RANKS)
            seed = SEED + 1000 * trial + k
            rng = MersenneTwister(seed)
            fit = @timed randomized_basis(X, k, rng)
            random_times[i, trial] = fit.time
            random_metrics[i, trial] = projected_metrics(X, Q, fit.value, args...)

            gaussian_rng = MersenneTwister(seed + 1_000_000)
            projection = @timed gaussian_projection(X, k, gaussian_rng)
            gaussian_times[i, trial] = projection.time
            gaussian_metrics[i, trial] = projected_metrics(X, Q, projection.value, args...)
        end
    end

    exact_seconds = median(exact_times)
    random_seconds = median.(eachrow(random_times))
    gaussian_seconds = median.(eachrow(gaussian_times))
    randomized = [(overlap=mean(getproperty.(row, :overlap)),
                   precision=mean(getproperty.(row, :precision))) for row in eachrow(random_metrics)]
    gaussian = [(overlap=mean(getproperty.(row, :overlap)),
                 precision=mean(getproperty.(row, :precision))) for row in eachrow(gaussian_metrics)]

    open(joinpath(output, "metrics.csv"), "w") do io
        println(io, "method,rank,mean_overlap_at_10,mean_same_class_precision_at_10,median_setup_seconds")
        println(io, join(("full_clip", size(X, 2), 1.0, full_precision, ""), ','))
        for (method, metrics, times) in (
            ("exact_svd", exact, fill(exact_seconds, length(RANKS))),
            ("randomized_svd", randomized, random_seconds),
            ("gaussian_projection", gaussian, gaussian_seconds),
        )
            for (i, k) in enumerate(RANKS)
                row = metrics[i]
                println(io, join((method, k, row.overlap, row.precision, times[i]), ','))
                println(method, " rank ", k, ": overlap ",
                        round(100 * row.overlap; digits=1), "%, precision ",
                        round(100 * row.precision; digits=1), "%")
            end
        end
    end

    open(joinpath(output, "trials.csv"), "w") do io
        println(io, "trial,rank,svd_seed,gaussian_seed,randomized_overlap_at_10,randomized_precision_at_10,gaussian_overlap_at_10,gaussian_precision_at_10,randomized_setup_seconds,gaussian_setup_seconds,exact_setup_seconds")
        for trial in 1:trials, (i, k) in enumerate(RANKS)
            seed = SEED + 1000 * trial + k
            r, g = random_metrics[i, trial], gaussian_metrics[i, trial]
            println(io, join((trial, k, seed, seed + 1_000_000, r.overlap, r.precision,
                              g.overlap, g.precision, random_times[i, trial],
                              gaussian_times[i, trial], exact_times[trial]), ','))
        end
    end
    save_plots(output, exact, randomized, gaussian, full_precision,
               exact_seconds, random_seconds, gaussian_seconds)
    println("BLAS threads: ", BLAS.get_num_threads(),
            ". Randomized oversampling: $OVERSAMPLING. Power iterations: $POWER_ITERATIONS.")
    println("Wrote comparison to $output")
end

length(ARGS) <= 3 ||
    error("Usage: julia compare_compression_benchmark.jl [input.npz] [output_dir] [trials]")
main(get(ARGS, 1, "data/benchmark_embeddings.npz"),
     get(ARGS, 2, "results/compression_comparison"), parse(Int, get(ARGS, 3, "5")))

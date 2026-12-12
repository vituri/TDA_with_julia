# Run with julia --project=. --threads=1 and --threads=2 after freezing the book.
using MetricSpaces, Statistics, Test

@testset "Book snapshot ($(Threads.nthreads()) worker threads)" begin
    X = EuclideanSpace([0.0 1.0 3.0 7.0; 0.0 0.0 0.0 0.0])
    expected = [0.0 1 3 7; 1 0 2 6; 3 2 0 4; 7 6 4 0]
    @test pairwise_distance(X, X, dist_euclidean) ≈ expected
    @test pairwise_distance(X, X, (a, b) -> abs(a[1] - b[1])) ≈ expected
    @test pairwise_distance_summary(X, X, dist_euclidean) ≈ vec(mean(expected; dims = 2))
    @test pairwise_distance_summary(X, X, dist_euclidean, maximum) ≈ [7, 6, 4, 7]
    @test distance_to_measure(X, X; k = 2) ≈ [1, 1, 2, 4]
    @test kde(X; bandwidth = 0.5) ≈ vec(mean(exp.(-2 .* expected.^2); dims = 2))
    @test MetricSpaces.k_neighbors_ids(X, X[3], 3) == [3, 2, 1]
end

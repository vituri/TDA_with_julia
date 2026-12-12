using Pkg
include("book_sources.jl")

VERSION >= v"1.12" || error("This book environment requires Julia 1.12 or later; it was checked with 1.12.5.")
all(arg -> arg in ("--local", "--no-kernel"), ARGS) ||
    error("Usage: julia scripts/setup.jl [--local] [--no-kernel]")
package_root = "--local" in ARGS ?
    get(ENV, "TDA_PACKAGE_ROOT", dirname(BOOK_ROOT)) : unpack_sources()
cd(BOOK_ROOT) do
    Pkg.activate(".")
    # A normal installation already has the right paths. Avoid re-resolving the
    # pinned environment or updating unrelated registries just to open the book.
    manifest = isfile("Manifest.toml") ? TOML.parsefile("Manifest.toml")["deps"] : Dict()
    paths = Dict(name => relpath(joinpath(package_root, name * ".jl"), BOOK_ROOT)
                 for name in PACKAGE_NAMES)
    pinned = all(PACKAGE_NAMES) do name
        entries = get(manifest, name, [])
        length(entries) == 1 && normpath(get(only(entries), "path", "")) == paths[name] &&
            get(only(entries), "version", "") == TOML.parsefile(joinpath(paths[name], "Project.toml"))["version"]
    end
    if "--local" in ARGS || !pinned
        Pkg.develop([PackageSpec(path = paths[name]) for name in PACKAGE_NAMES])
    end
    Pkg.instantiate()
end
if !("--no-kernel" in ARGS)
    # Compile before launching Jupyter. Precompiler diagnostics belong in the
    # setup log, never in the first cell of a student's notebook.
    Pkg.precompile()
    @eval using IJulia
    IJulia.installkernel("TDA book", "--project=" * BOOK_ROOT, "--startup-file=no",
                         "--compiled-modules=existing";
                         specname = "tda-book")
end
println("Book environment ready. Start Julia with julia --project=. from ", BOOK_ROOT)
if !("--no-kernel" in ARGS)
    println("To rebuild the site, run quarto render --cache-refresh.")
end

using Pkg
include("book_sources.jl")

# Each paper has its own project. Only JuliaTDA source files are shared.
function prepare_experiment(project)
    root = unpack_sources()
    cd(project) do
        if !isfile("Manifest.toml") && isfile("environment.lock.toml")
            cp("environment.lock.toml", "Manifest.toml")
        end
        Pkg.activate(".")
        entries = TOML.parsefile("Manifest.toml")["deps"]
        packages = intersect(PACKAGE_NAMES, keys(entries))
        paths = Dict(name => relpath(joinpath(root, name * ".jl")) for name in packages)
        # Upgrade a previously generated local manifest, keeping its other dependencies.
        outdated = any(packages) do name
            old = only(entries[name])
            normpath(get(old, "path", "")) != paths[name] ||
                get(old, "version", "") != TOML.parsefile(joinpath(paths[name], "Project.toml"))["version"]
        end
        if outdated
            Pkg.develop([PackageSpec(path = path) for path in values(paths)])
        end
        Pkg.instantiate()
    end
end

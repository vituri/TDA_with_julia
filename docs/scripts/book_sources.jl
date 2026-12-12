using SHA, Tar, TOML

const BOOK_ROOT = dirname(@__DIR__)
const PACKAGE_NAMES = [
    "JuliaTDA", "MetricSpaces", "MultiparameterPersistence", "PersistenceInference",
    "TDAPersistenceDiagrams", "TDARipserer",
    "TDAmapper", "TDAplots", "ToMATo",
]

function source_digest(root)
    files = String[]
    for (directory, _, names) in walkdir(root), name in names
        push!(files, relpath(joinpath(directory, name), root))
    end
    sort!(files; by = path -> replace(path, '\\' => '/'))
    digest = SHA.SHA2_256_CTX()
    for relative in files
        SHA.update!(digest, codeunits(replace(relative, '\\' => '/')))
        SHA.update!(digest, UInt8[0])
        SHA.update!(digest, sha256(read(joinpath(root, relative))))
    end
    bytes2hex(SHA.digest!(digest))
end

function check_sources(root, lock)
    for name in PACKAGE_NAMES
        package = joinpath(root, name * ".jl")
        isdir(package) || error("Missing $name. Move the older .book-packages directory aside and rerun setup.")
        expected = lock["packages"][name]["source_sha256"]
        source_digest(package) == expected ||
            error("Snapshot $package has changed. Move it aside before rerunning setup; your edits will not be overwritten.")
    end
end

function unpack_sources()
    directory = joinpath(BOOK_ROOT, "environment")
    lock = TOML.parsefile(joinpath(directory, "source-lock.toml"))
    archive = joinpath(directory, lock["archive"])
    bytes2hex(sha256(read(archive))) == lock["archive_sha256"] ||
        error("The package source archive does not match source-lock.toml.")
    destination = joinpath(BOOK_ROOT, ".book-packages")
    if isdir(destination)
        check_sources(destination, lock)
        return destination
    end
    staging = mktempdir(BOOK_ROOT; prefix = ".book-packages-staging-")
    try
        Tar.extract(archive, staging)
        check_sources(staging, lock)
        mv(staging, destination)
    finally
        isdir(staging) && rm(staging; recursive = true)
    end
    destination
end

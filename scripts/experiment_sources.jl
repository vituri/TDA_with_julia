# Never attribute a frozen source tree to the enclosing book's Git repository.
using TOML
const BOOK_LOCK = TOML.parsefile(joinpath(@__DIR__, "../environment/source-lock.toml"))["packages"]

function source_revision(dir)
    if isdir(joinpath(dir, ".git"))
        return (head = strip(read(`git -C $dir rev-parse HEAD`, String)),
                dirty = !isempty(read(`git -C $dir status --porcelain`, String)))
    end
    record = BOOK_LOCK[basename(dir)[1:end-3]]
    (head = record["revision"], dirty = record["includes_local_changes"])
end

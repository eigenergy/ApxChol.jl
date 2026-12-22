using Documenter, ApxChol, LinearAlgebra, SparseArrays

# The home page is the README, so the credit to apxchol, the citations and the
# usage notes have one source. Links to repository files point at GitHub.
const REPO = "https://github.com/eigenergy/ApxChol.jl/blob/main/"
readme = read(joinpath(@__DIR__, "..", "README.md"), String)
readme = replace(readme, r"\]\((LICENSE|CITATION\.cff|CHANGELOG\.md)\)" => s -> "](" * REPO * s[3:end-1] * ")")
write(joinpath(@__DIR__, "src", "index.md"), readme)

DocMeta.setdocmeta!(ApxChol, :DocTestSetup, :(using ApxChol, LinearAlgebra, SparseArrays);
                    recursive=true)

makedocs(;
    sitename="ApxChol.jl",
    modules=[ApxChol],
    authors="Samuel Talkington and the ApxChol.jl contributors",
    repo=Remotes.GitHub("eigenergy", "ApxChol.jl"),
    format=Documenter.HTML(; canonical="https://eigenergy.github.io/ApxChol.jl",
                           edit_link="main"),
    pages=["Home" => "index.md", "Example" => "example.md", "API" => "api.md"],
    checkdocs=:public,
)

deploydocs(; repo="github.com/eigenergy/ApxChol.jl.git", devbranch="main")

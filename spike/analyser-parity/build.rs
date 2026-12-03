// Builds RediSearch's own libstemmer and double_metaphone.c, unchanged, from the
// engine's RediSearch submodule (8.6, FalkorDB fork) with a libc allocator shim.
use std::path::PathBuf;

fn main() {
    let rs = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../deps/RediSearch/deps");
    let sb = rs.join("snowball");
    let mut b = cc::Build::new();
    b.include("csrc").include(sb.join("include")).warnings(false).opt_level(2);
    for dir in ["src_c", "runtime"] {
        for e in std::fs::read_dir(sb.join(dir)).unwrap() {
            let p = e.unwrap().path();
            if p.extension().is_some_and(|x| x == "c") {
                b.file(p);
            }
        }
    }
    b.file(sb.join("libstemmer/libstemmer.c"));
    b.file(rs.join("phonetics/double_metaphone.c"));
    b.compile("rsanalysis");
    println!("cargo:rerun-if-changed=build.rs");
}

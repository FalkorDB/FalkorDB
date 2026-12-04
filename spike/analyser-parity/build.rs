// Builds the reference from the engine's RediSearch submodule (8.6, FalkorDB fork),
// unchanged: its libstemmer, double_metaphone.c, libnu and simple tokenizer, plus
// csrc/reference_shim.c (stand-ins for what tokenize.c links against, and a driver).
use std::path::{Path, PathBuf};

fn add_c_files(build: &mut cc::Build, directory: &Path) {
    for entry in std::fs::read_dir(directory).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|extension| extension == "c") {
            build.file(path);
        }
    }
}

fn main() {
    let redisearch = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../deps/RediSearch");
    let dependencies = redisearch.join("deps");
    let snowball = dependencies.join("snowball");

    // libstemmer and Double Metaphone with a libc allocator shim (csrc/rmalloc.h).
    let mut analysis = cc::Build::new();
    analysis.include("csrc").include(snowball.join("include")).warnings(false).opt_level(2);
    add_c_files(&mut analysis, &snowball.join("src_c"));
    add_c_files(&mut analysis, &snowball.join("runtime"));
    analysis.file(snowball.join("libstemmer/libstemmer.c"));
    analysis.file(dependencies.join("phonetics/double_metaphone.c"));
    analysis.compile("rsanalysis");

    // The tokenizer. Without REDIS_MODULE_TARGET, RediSearch's rmalloc.h maps to libc.
    let source = redisearch.join("src");
    let mut tokenizer = cc::Build::new();
    tokenizer
        .include(&source)
        .include(&dependencies)
        .include(dependencies.join("RedisModulesSDK"))
        .include(source.join("redisearch_rs/headers"))
        // Not deps/libnu itself: its strings.h would shadow the system header on Linux.
        .include(source.join("buffer"))
        .include(source.join("util"))
        .include(dependencies.join("VectorSimilarity/src"))
        .warnings(false)
        .opt_level(2);
    for file in ["tokenize.c", "stemmer.c", "phonetic_manager.c", "language.c"] {
        tokenizer.file(source.join(file));
    }
    add_c_files(&mut tokenizer, &dependencies.join("libnu"));
    tokenizer.file("csrc/reference_shim.c");
    tokenizer.compile("rstokenizer");

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=csrc/reference_shim.c");
}

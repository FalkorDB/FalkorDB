cmake_minimum_required(VERSION 3.13)

get_filename_component(root ${CMAKE_CURRENT_LIST_DIR} ABSOLUTE)

SET(CMAKE_EXPORT_COMPILE_COMMANDS on)

# Set CMake policies
if(POLICY CMP0025)
    cmake_policy(SET CMP0025 NEW)
endif()
if(POLICY CMP0042)
    cmake_policy(SET CMP0042 NEW)
endif()
if(POLICY CMP0054)
    cmake_policy(SET CMP0054 NEW)
endif()

# Unit tests option
if(NOT DEFINED UNIT_TESTS)
    set(UNIT_TESTS OFF)
endif()

project(falkordb)

#-----------------------------------------------------------------------------
# Platform detection
#-----------------------------------------------------------------------------

if(NOT DEFINED OS)
    set(OS $ENV{OS})
endif()

if(NOT DEFINED OSNICK)
    set(OSNICK $ENV{OSNICK})
endif()

if(NOT DEFINED ARCH)
    set(ARCH $ENV{ARCH})
endif()

message("# OS=${OS}")
message("# OSNICK=${OSNICK}")
message("# ARCH=${ARCH}")

#-----------------------------------------------------------------------------
# Helper functions
#-----------------------------------------------------------------------------

function(setup_shared_object_target TARGET OUTPUT_NAME)
    set_target_properties(${TARGET} PROPERTIES PREFIX "")
    set_target_properties(${TARGET} PROPERTIES SUFFIX ".so")

    if(APPLE)
        # macOS uses two-level namespace by default, which prevents symbol interposition
        target_link_options(${TARGET} PRIVATE "-undefined" "dynamic_lookup")
    else()
        target_link_options(${TARGET} PRIVATE "-Wl,--enable-new-dtags" "-Wl,-rpath,\$ORIGIN")
    endif()

    if("${OUTPUT_NAME}" STREQUAL "")
        set(OUTPUT_NAME "${TARGET}")
    endif()
    set_target_properties(${TARGET} PROPERTIES OUTPUT_NAME "${OUTPUT_NAME}")
endfunction()

#-----------------------------------------------------------------------------
# Compiler and linker flags from environment
#-----------------------------------------------------------------------------

# Get compiler flags from environment (as strings)
set(CMAKE_CC_FLAGS "$ENV{CMAKE_CC_FLAGS}")
set(CMAKE_CC_C_FLAGS "$ENV{CMAKE_CC_C_FLAGS}")
set(CMAKE_CC_CXX_FLAGS "$ENV{CMAKE_CC_CXX_FLAGS}")
set(CMAKE_LD_FLAGS "$ENV{CMAKE_LD_FLAGS}")
set(CMAKE_SO_LD_FLAGS "$ENV{CMAKE_SO_LD_FLAGS}")
set(CMAKE_EXE_LD_FLAGS "$ENV{CMAKE_EXE_LD_FLAGS}")

# Get linker flags as lists (convert space-separated env vars to CMake lists)
string(REPLACE " " ";" CMAKE_LD_FLAGS_LIST "$ENV{CMAKE_LD_FLAGS_LIST}")
string(REPLACE " " ";" CMAKE_SO_LD_FLAGS_LIST "$ENV{CMAKE_SO_LD_FLAGS_LIST}")
string(REPLACE " " ";" CMAKE_EXE_LD_FLAGS_LIST "$ENV{CMAKE_EXE_LD_FLAGS_LIST}")
string(REPLACE " " ";" CMAKE_LD_LIBS "$ENV{CMAKE_LD_LIBS}")

if("$ENV{VERBOSE}" STREQUAL "1")
    message("# CC=$ENV{CC}")
    message("# CXX=$ENV{CXX}")
    message("# CMAKE_CC_FLAGS=${CMAKE_CC_FLAGS}")
    message("# CMAKE_CC_C_FLAGS=${CMAKE_CC_C_FLAGS}")
    message("# CMAKE_CC_CXX_FLAGS=${CMAKE_CC_CXX_FLAGS}")
    message("# CMAKE_LD_FLAGS=${CMAKE_LD_FLAGS}")
    message("# CMAKE_EXE_LD_FLAGS=${CMAKE_EXE_LD_FLAGS}")
    message("# CMAKE_SO_LD_FLAGS=${CMAKE_SO_LD_FLAGS}")
    message("# CMAKE_LD_LIBS=${CMAKE_LD_LIBS}")
endif()

if(DEFINED ENV{SAN})
    set(SANITIZER $ENV{SAN})
endif()

# Also accept SAN from CMake command line
if(DEFINED SAN AND NOT DEFINED SANITIZER)
    set(SANITIZER ${SAN})
endif()

# Handle sanitizer compile and link flags
# This ensures all targets (including unit tests) are built with sanitizer support
if(SANITIZER)
    message("# Sanitizer enabled: ${SANITIZER}")
    if(SANITIZER STREQUAL "address")
        add_compile_options(-fsanitize=address -fno-omit-frame-pointer)
        add_link_options(-fsanitize=address)
    elseif(SANITIZER STREQUAL "memory")
        add_compile_options(-fsanitize=memory -fno-omit-frame-pointer)
        add_link_options(-fsanitize=memory)
    elseif(SANITIZER STREQUAL "thread")
        add_compile_options(-fsanitize=thread -fno-omit-frame-pointer)
        add_link_options(-fsanitize=thread)
    elseif(SANITIZER STREQUAL "undefined")
        add_compile_options(-fsanitize=undefined -fno-omit-frame-pointer)
        add_link_options(-fsanitize=undefined)
    endif()
endif()

#-----------------------------------------------------------------------------
# Setup compiler options
#-----------------------------------------------------------------------------

message("# CMAKE_C_COMPILER_ID: ${CMAKE_C_COMPILER_ID}")

# Override RelWithDebInfo to use -O3 instead of -O2 for maximum optimization
# while keeping debug symbols for profiling and crash analysis
set(CMAKE_C_FLAGS_RELWITHDEBINFO "-O3 -g -DNDEBUG" CACHE STRING "" FORCE)
set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "-O3 -g -DNDEBUG" CACHE STRING "" FORCE)

set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${CMAKE_CC_C_FLAGS}")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${CMAKE_CC_CXX_FLAGS}")

# Add compile options from CMAKE_CC_FLAGS
if(CMAKE_CC_FLAGS)
    string(REPLACE " " ";" CMAKE_CC_FLAGS_LIST ${CMAKE_CC_FLAGS})
    add_compile_options(${CMAKE_CC_FLAGS_LIST})
endif()

# Disable strict aliasing optimization - required for RediSearch compatibility.
# RediSearch code contains strict aliasing violations that cause undefined behavior
# when compiled with -O2 or higher. This manifests as fulltext phrase queries
# returning empty results. The original readies build system also uses this flag.
add_compile_options(-fno-strict-aliasing)

set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${CMAKE_LD_FLAGS} ${CMAKE_EXE_LD_FLAGS}")
set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} ${CMAKE_LD_FLAGS} ${CMAKE_SO_LD_FLAGS}")

# -Bsymbolic and -Bsymbolic-functions: Resolve internal references to global symbols locally,
# preventing symbol interposition from the host process (Redis). This is critical because
# RediSearch has its own dict implementation with the same symbol names as Redis's
# internal dict (dictCreate, dictAdd, etc.), but with a different dictType structure.
# Without these flags, RediSearch's code would call Redis's dict functions instead
# of its own, causing crashes due to ABI incompatibility (Redis 8.x dictType has
# more fields than RediSearch's dictType).
# Note: Both flags are used together as in the original readies build system.
if(NOT APPLE)
    set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -Wl,-Bsymbolic,-Bsymbolic-functions")
endif()

# Set C standard
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_EXTENSIONS ON)

# Enable OpenMP if available
find_package(OpenMP)
if(OPENMP_FOUND)
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${OpenMP_EXE_LINKER_FLAGS}")
endif()

# Workaround for RediSearch macro compatibility with newer Clang
# Disable warnings for GNU zero-variadic-macro-arguments completely
# Using -Wno-vla-extension instead of -Wno-vla-cxx-extension for compatibility with Clang < 18
if(CMAKE_C_COMPILER_ID MATCHES "Clang" OR CMAKE_C_COMPILER_ID MATCHES "AppleClang")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Wno-gnu-zero-variadic-macro-arguments")
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR CMAKE_CXX_COMPILER_ID MATCHES "AppleClang")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-gnu-zero-variadic-macro-arguments -Wno-error=vla-extension")
endif()

# Remove NDEBUG to match RediSearch's RS_LOG_ASSERT macro signature (expects 2 args without NDEBUG)
# The RS_LOG_ASSERT macro in RediSearch has different signatures depending on NDEBUG:
#   - With NDEBUG: RS_LOG_ASSERT(ctx, condition, fmt, ...) - 4 arguments
#   - Without NDEBUG: RS_LOG_ASSERT(condition, str) - 2 arguments
# The code uses the 2-argument version, so we must ensure NDEBUG is not defined.
# Using -UNDEBUG explicitly undefines it, overriding any -DNDEBUG from CMake defaults.
add_compile_options(-UNDEBUG)

#-----------------------------------------------------------------------------
# Build RediSearch as subdirectory
#-----------------------------------------------------------------------------

# Enable Position Independent Code for all targets - required for shared library on ARM64 Linux
# This must be set before adding RediSearch subdirectory
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Set RediSearch build options - use static library without coordinator
set(BUILD_STATIC ON CACHE BOOL "Build RediSearch as static library" FORCE)
set(BUILD_COORDINATOR OFF CACHE BOOL "Disable coordinator" FORCE)
set(BUILD_SEARCH_UNIT_TESTS OFF CACHE BOOL "Don't build RediSearch unit tests" FORCE)

# RediSearch expects BINROOT to be set
if(NOT DEFINED BINROOT)
    set(BINROOT ${CMAKE_BINARY_DIR})
endif()

# Add RediSearch subdirectory
add_subdirectory(${root}/deps/RediSearch ${CMAKE_BINARY_DIR}/search-static)

#-----------------------------------------------------------------------------
# Perfect-hash lookup for built-in arithmetic functions (gperf)
#-----------------------------------------------------------------------------

find_program(GPERF_EXECUTABLE gperf)

set(GPERF_INPUT
    ${root}/src/arithmetic/builtin_funcs.gperf)
set(GPERF_OUTPUT
    ${root}/src/arithmetic/builtin_funcs_lookup.inc)

# The generated file is checked into the source tree. gperf is only required
# when the generated file is missing or older than its source.
if(GPERF_EXECUTABLE)
    add_custom_command(
        OUTPUT  ${GPERF_OUTPUT}
        COMMAND ${GPERF_EXECUTABLE}
                --output-file=${GPERF_OUTPUT}
                ${GPERF_INPUT}
        DEPENDS ${GPERF_INPUT}
        COMMENT "Regenerating perfect hash for built-in arithmetic functions"
        VERBATIM)
    add_custom_target(builtin_funcs_lookup DEPENDS ${GPERF_OUTPUT})
else()
    # gperf is absent — only fatal if the committed file is stale or missing
    if(NOT EXISTS "${GPERF_OUTPUT}")
        message(FATAL_ERROR "gperf not found and ${GPERF_OUTPUT} does not exist. Install gperf to generate it.")
    endif()
    file(TIMESTAMP "${GPERF_INPUT}"  _ts_input)
    file(TIMESTAMP "${GPERF_OUTPUT}" _ts_output)
    if("${_ts_input}" STRGREATER "${_ts_output}")
        message(FATAL_ERROR "gperf not found and ${GPERF_OUTPUT} is out of sync with ${GPERF_INPUT}. Install gperf to regenerate it.")
    endif()
    add_custom_target(builtin_funcs_lookup)
endif()

#-----------------------------------------------------------------------------
# Source files and library
#-----------------------------------------------------------------------------


#-----------------------------------------------------------------------------
# zstd, from deps/zstd (submodule, pinned to v1.5.7)
#
# Built here rather than through upstream's CMake so that two things are
# explicit and verifiable: which sources compile, and that the archive exports
# EXACTLY the six entry points we call and nothing else.
#
# WHY ANY OF THIS. GraphBLAS links its own zstd (1.5.5, under
# deps/GraphBLAS/zstd/zstd_subset) and renames most of it to GB_ZSTD_*, but
# leaves ZSTD_isError, FSE_isError, HUF_isError and g_debuglevel unprefixed.
# Linking a second copy that also defines them is a duplicate-symbol error.
#
# The answer is LOCALIZATION, not renaming. Every zstd object is partial-linked
# with src/util/zstd/fdb_zstd_shim.c - which wraps the six entry points under
# FDB_ZSTD_* names - and then everything except those six is made file-local.
# A local symbol cannot collide with anything, so there is no name list to keep
# correct and no symbol a future zstd release can add behind our back. See
# src/util/zstd/localize.sh.
#
# WHY A SECOND COPY AT ALL, when GraphBLAS already links one and exports
# GB_ZSTD_compress / _decompress / _compressBound / _getFrameContentSize, so
# calling theirs is available. THE ALLOCATOR.
# deps/GraphBLAS/Source/zstd_wrapper/GB_zstd.c:18-22 defines zstd's allocation
# hook as GB_Global_malloc_function(s, data_arena), so every working buffer of
# every effects compression would be allocated through GraphBLAS's allocator
# and into its data arena - putting replication traffic inside GraphBLAS's
# memory accounting, permanently. That is the argument rather than the symbol
# collision above, because it survives any fix to the collision: a build
# problem is one flag or one rename away from going quiet, and this is not a
# build problem. Secondary: GBZSTD(x) expands to GB_ or GM_ depending on
# GBMATLAB (GB_zstd.h:22-26), so their names are build-conditional, and their
# copy is a subset pinned to 1.5.5 on the path that carries our wire format.
#-----------------------------------------------------------------------------

# To move versions: 'cd deps/zstd && git checkout vX.Y.Z', then commit the new
# submodule pointer. The weekly Submodule Update workflow already does this
# unprompted, opening a PR when facebook/zstd publishes a release, so the pin
# does not need watching. check_symbols.sh is what catches a version that adds
# an entry point or loses one.
set(ZSTD_DIR ${root}/deps/zstd/lib)
set(ZSTD_SHIM ${root}/src/util/zstd/fdb_zstd_shim.c)
set(ZSTD_LOCALIZE ${root}/src/util/zstd/localize.sh)
set(ZSTD_CHECK ${root}/src/util/zstd/check_symbols.sh)

if(NOT EXISTS ${ZSTD_DIR}/zstd.h)
    message(FATAL_ERROR
        "deps/zstd is empty - run: git submodule update --init deps/zstd")
endif()

# dictBuilder, legacy and deprecated are never called; leaving them out is an
# upstream-supported configuration, not a patch. ZSTD_MULTITHREAD is simply not
# defined, which is upstream's default and leaves the worker pool out.
#
# CONFIGURE_DEPENDS because the submodule pointer moves on its own: the weekly
# Submodule Update workflow opens a PR bumping zstd to the latest release. A
# plain GLOB is evaluated once and would quietly skip a file that release adds.
file(GLOB ZSTD_SOURCES CONFIGURE_DEPENDS
    ${ZSTD_DIR}/common/*.c
    ${ZSTD_DIR}/compress/*.c
    ${ZSTD_DIR}/decompress/*.c)

# zstdmt_compress.c is the worker-pool front end. ZSTD_MULTITHREAD is not
# defined so its bodies are inert, but compiling it in only adds symbols to
# hide; leaving it out keeps the object smaller.
list(REMOVE_ITEM ZSTD_SOURCES ${ZSTD_DIR}/compress/zstdmt_compress.c)

# Objects rather than an archive, because the localization step needs them
# individually to feed one partial link. The shim is compiled HERE, inside the
# same set, so its calls bind to our own zstd before anything is hidden.
add_library(fdb_zstd_objs OBJECT ${ZSTD_SOURCES} ${ZSTD_SHIM})
set_target_properties(fdb_zstd_objs PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(fdb_zstd_objs PRIVATE ${ZSTD_DIR} ${ZSTD_DIR}/common)

# The x86-64 Huffman fast loop lives in huf_decompress_amd64.S, which a *.c
# glob does not pick up; without either that file or this define,
# huf_decompress.c calls a symbol nothing provides - and because the file is
# amd64-only, that links on arm64 and fails only on x86-64.
target_compile_definitions(fdb_zstd_objs PRIVATE ZSTD_DISABLE_ASM)

set(ZSTD_LOCAL_OBJ ${CMAKE_BINARY_DIR}/fdb_zstd_local.o)

# The check runs HERE rather than as a POST_BUILD on the archive, so a failure
# stops before the object is packaged and the message points at the step that
# produced it.
add_custom_command(
    OUTPUT ${ZSTD_LOCAL_OBJ}
    # CMAKE_OBJCOPY rather than whatever objcopy is on PATH: on rhel the
    # toolchain's lives under /opt/rh/gcc-toolset-14, and a cross build needs
    # the prefixed one. Unused on macOS, which has no objcopy and needs none.
    COMMAND ${CMAKE_COMMAND} -E env OBJCOPY=${CMAKE_OBJCOPY}
            ${ZSTD_LOCALIZE} ${ZSTD_LOCAL_OBJ} $<TARGET_OBJECTS:fdb_zstd_objs>
    COMMAND ${ZSTD_CHECK} ${ZSTD_LOCAL_OBJ}
    DEPENDS fdb_zstd_objs $<TARGET_OBJECTS:fdb_zstd_objs> ${ZSTD_LOCALIZE} ${ZSTD_CHECK}
    COMMENT "zstd: localizing everything but the six entry points"
    COMMAND_EXPAND_LISTS
    VERBATIM)

add_custom_target(fdb_zstd_localized DEPENDS ${ZSTD_LOCAL_OBJ})

# a static library holding one already-linked object. LINKER_LANGUAGE because
# there is no source for CMake to infer it from.
set_source_files_properties(${ZSTD_LOCAL_OBJ} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
add_library(fdb_zstd STATIC ${ZSTD_LOCAL_OBJ})
add_dependencies(fdb_zstd fdb_zstd_localized)
set_target_properties(fdb_zstd PROPERTIES LINKER_LANGUAGE C)
target_include_directories(fdb_zstd INTERFACE ${ZSTD_DIR})

file(GLOB_RECURSE SOURCES "src/*.c")

# the zstd shim belongs to fdb_zstd alone. It is compiled into the localized
# object, so compiling it here too would define FDB_ZSTD_* twice in one link.
list(REMOVE_ITEM SOURCES ${ZSTD_SHIM})

add_library(falkordb SHARED ${SOURCES})
add_dependencies(falkordb builtin_funcs_lookup)

include_directories(
    ${root}
    ${root}/src
    ${root}/deps
    ${root}/deps/rax
    ${root}/deps/xxHash
    ${root}/deps/quickjs
    ${root}/deps/utf8proc
    ${root}/deps/oniguruma
    ${root}/deps/RediSearch/src
    ${root}/deps/LAGraph/include
    ${root}/deps/GraphBLAS/Include
    ${root}/deps/libcurl/include/curl
    ${root}/deps/libcypher-parser/lib/src
    $ENV{LIBCYPHER_PARSER_BINDIR}/lib/src
    $ENV{METIS_INCLUDE})

add_compile_definitions(
    _GNU_SOURCE
    REDIS_MODULE_TARGET
    REDISMODULE_EXPERIMENTAL_API
    XXH_STATIC_LINKING_ONLY)

# set RG_DEBUG flag if this is a Debug build
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    add_compile_definitions(RG_DEBUG)
endif()

if(MEMCHECK)
    add_compile_definitions(MEMCHECK)
endif()

setup_shared_object_target(falkordb "")

set_target_properties(falkordb PROPERTIES LINKER_LANGUAGE CXX)

set(FALKORDB_OBJECTS $<TARGET_OBJECTS:falkordb>)

find_package(OpenSSL)

# Find macOS frameworks if needed
if(APPLE)
    find_library(CoreFoundation_Library CoreFoundation)
    find_library(SystemConfiguration_Library SystemConfiguration)
endif()

# Get external library paths from environment
set(GRAPHBLAS $ENV{GRAPHBLAS})
set(LAGRAPH $ENV{LAGRAPH})
set(LAGRAPHX $ENV{LAGRAPHX})
set(QUICKJS $ENV{QUICKJS})
set(LIBXXHASH $ENV{LIBXXHASH})
set(LIBCURL $ENV{LIBCURL})
set(LIBCSV $ENV{LIBCSV})
set(RAX $ENV{RAX})
set(LIBCYPHER_PARSER $ENV{LIBCYPHER_PARSER})
set(UTF8PROC $ENV{UTF8PROC})
set(ONIGURUMA $ENV{ONIGURUMA})
set(METIS $ENV{METIS})
set(GKLIB $ENV{GKLIB})

# Build library list - redisearch-static and VectorSimilarity are CMake targets
# Note: VectorSimilarity must be explicitly linked because redisearch-static (a static library)
# doesn't transitively link its dependencies. Only the shared redisearch library links VectorSimilarity,
# but we can't use that because it would make falkordb.so depend on redisearch.so at runtime.
set(FALKORDB_LIBS
    ${LAGRAPHX}
    ${LAGRAPH}
    ${QUICKJS}
    ${GRAPHBLAS}
    ${LIBXXHASH}
    ${LIBCURL}
    ${LIBCSV}
    ${RAX}
    ${LIBCYPHER_PARSER}
    ${UTF8PROC}
    ${ONIGURUMA}
    ${METIS}
    ${GKLIB}
    redisearch-static
    VectorSimilarity
    OpenSSL::SSL
    ${CMAKE_DL_LIBS}
)

if(APPLE)
    list(APPEND FALKORDB_LIBS ${CoreFoundation_Library} ${SystemConfiguration_Library})
endif()

# Ensure RediSearch is built before falkordb
add_dependencies(falkordb redisearch-static)

target_link_options(falkordb PRIVATE ${CMAKE_LD_FLAGS_LIST} ${CMAKE_SO_LD_FLAGS_LIST})
target_link_libraries(falkordb PRIVATE fdb_zstd ${FALKORDB_LIBS} ${CMAKE_LD_LIBS})

# Extract debug symbols and strip the binary for non-debug Linux builds
# This reduces binary size significantly while preserving debug info in a separate .debug file
if(UNIX AND NOT APPLE AND (CMAKE_BUILD_TYPE STREQUAL "Release" OR CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo"))

    find_program(STRIP_EXECUTABLE strip)
    find_program(OBJCOPY_EXECUTABLE objcopy)

    if(OBJCOPY_EXECUTABLE AND STRIP_EXECUTABLE)

        add_custom_command(TARGET falkordb POST_BUILD
            COMMAND ${OBJCOPY_EXECUTABLE} --only-keep-debug "$<TARGET_FILE:falkordb>" "$<TARGET_FILE:falkordb>.debug"
            COMMAND ${OBJCOPY_EXECUTABLE} --add-gnu-debuglink="$<TARGET_FILE:falkordb>.debug" "$<TARGET_FILE:falkordb>"
            COMMAND ${STRIP_EXECUTABLE} --strip-unneeded "$<TARGET_FILE:falkordb>"
            COMMENT "Splitting debug symbols from falkordb"
        )

    endif()
endif()


if(APPLE)
    add_library(falkordb_static STATIC $<TARGET_OBJECTS:falkordb>)
endif()

if(UNIT_TESTS)
    add_subdirectory(${root}/tests/unit tests/unit)
endif()

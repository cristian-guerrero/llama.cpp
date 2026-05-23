# llama-grpc: Protobuf/gRPC server for llama.cpp inference
#
# Build with: cmake -B build -DLLAMA_BUILD_GRPC=ON -DGGML_VULKAN=ON
#
# Requires: gRPC, Protobuf

if (NOT LLAMA_BUILD_GRPC)
    return()
endif()

# Find system gRPC + Protobuf (required)
find_package(gRPC CONFIG REQUIRED)
find_package(Protobuf REQUIRED)

message(STATUS "llama-grpc: gRPC ${gRPC_VERSION} + Protobuf ${Protobuf_VERSION}")

# Find protoc and gRPC C++ plugin
find_program(PROTOC protoc REQUIRED)
find_program(GRPC_CPP_PLUGIN grpc_cpp_plugin REQUIRED)

# Locate Protobuf well-known proto include directory
get_target_property(PROTOBUF_INCLUDE_DIR protobuf::libprotobuf INTERFACE_INCLUDE_DIRECTORIES)

# Output directory for generated sources
set(PROTO_GEN_DIR ${CMAKE_CURRENT_BINARY_DIR}/llama-grpc-proto)
file(MAKE_DIRECTORY ${PROTO_GEN_DIR})

set(PROTO_SRC ${CMAKE_CURRENT_SOURCE_DIR}/llama.proto)

# Generate C++ protobuf sources
add_custom_command(
    OUTPUT
        ${PROTO_GEN_DIR}/llama.pb.h
        ${PROTO_GEN_DIR}/llama.pb.cc
    COMMAND ${PROTOC}
        ARGS
        --proto_path ${CMAKE_CURRENT_SOURCE_DIR}
        --proto_path ${PROTOBUF_INCLUDE_DIR}
        --cpp_out ${PROTO_GEN_DIR}
        ${PROTO_SRC}
    DEPENDS ${PROTO_SRC}
    COMMENT "Generating protobuf C++ sources"
)

# Generate gRPC service sources
add_custom_command(
    OUTPUT
        ${PROTO_GEN_DIR}/llama.grpc.pb.h
        ${PROTO_GEN_DIR}/llama.grpc.pb.cc
    COMMAND ${PROTOC}
        ARGS
        --proto_path ${CMAKE_CURRENT_SOURCE_DIR}
        --proto_path ${PROTOBUF_INCLUDE_DIR}
        --grpc_out ${PROTO_GEN_DIR}
        --plugin=protoc-gen-grpc=${GRPC_CPP_PLUGIN}
        ${PROTO_SRC}
    DEPENDS ${PROTO_SRC}
    COMMENT "Generating gRPC C++ sources"
)

# Executable
set(TARGET llama-grpc)

add_executable(${TARGET}
    main.cpp
    server-grpc.cpp
    ${PROTO_GEN_DIR}/llama.pb.cc
    ${PROTO_GEN_DIR}/llama.grpc.pb.cc
)

target_include_directories(${TARGET} PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/common
    ${CMAKE_SOURCE_DIR}/tools/server
    ${CMAKE_SOURCE_DIR}/tools/mtmd
    ${CMAKE_SOURCE_DIR}/vendor
    ${PROTO_GEN_DIR}
)

target_link_libraries(${TARGET} PRIVATE
    server-context
    gRPC::grpc++
    protobuf::libprotobuf
    ${CMAKE_THREAD_LIBS_INIT}
)

target_compile_features(${TARGET} PRIVATE cxx_std_17)

if (MINGW)
    target_link_libraries(${TARGET} PRIVATE ws2_32)
endif()

if (WIN32)
    set_target_properties(${TARGET} PROPERTIES
        COMPILE_FLAGS "/bigobj /EHsc"
    )
endif()

install(TARGETS ${TARGET} RUNTIME)

message(STATUS "llama-grpc: target '${TARGET}' created")
